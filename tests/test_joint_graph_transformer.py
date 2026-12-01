"""Joint graph math, history-only isolation, and complete forecast execution."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from test_dist_query_fusion import archive as dist_archive
from test_exen_processed import archive as processed_archive
from test_tpatch_records import make_data

from models import JointGraphTransformer
from models.STRGCN.JointGraphTransformer import prefix_mean
from models.STRGCN.STRGCNDirect import joint_sparse_plan, time_features

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(31)
    return JointGraphTransformer(
        num_vars=3, hid_dim=8, node_dim=4, num_heads=2, dropout=0.0, **kwargs
    )


def batch():
    # Deliberately unsorted, duplicated time, future X, and padding.
    return {
        "batch_value": torch.tensor([[2.0, 1.0, 3.0, 4.0, 100.0, 200.0, 300.0, 999.0]]),
        "batch_timestamp": torch.tensor([[2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 999.0]]),
        "batch_var_idx": torch.tensor([[0, 1, 2, 1, 1, 2, 1, 0]]),
        "batch_node_type": torch.tensor([[0, 1, 0, 1, 3, 2, 3, 0]]),
        "batch_pred_mask": torch.tensor([[0, 0, 0, 0, 1, 0, 1, 0]]),
        "batch_pad_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]]),
    }


def test_joint_layer_equals_independent_content_time_variable_formula():
    m = model().eval()
    layer = m.layers[0]
    h = torch.randn(1, 4, 8)
    ids = torch.tensor([[0, 1, 2, 1]])
    tt = torch.tensor([[2.0, 0.0, 1.0, 2.0]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    roles = torch.tensor([[0, 1, 0, 1]])
    normalized = layer.norm_attention(h)
    p = time_features(layer.time_embedding, tt, valid)
    q = layer._heads(layer.q_proj[0](normalized))
    k = layer._heads(layer.k_proj[0](normalized))
    v = layer._heads(layer.v_proj[0](normalized))
    scores = q @ k.transpose(-1, -2) / math.sqrt(layer.head_dim)
    scores += (
        layer.time_strength[0][None, :, None, None] * (p @ p.transpose(-1, -2))[:, None]
    )
    u = layer.adj_U(ids).reshape(1, 4, 2, -1).transpose(1, 2)
    w = layer.adj_V(ids).reshape(1, 4, 2, -1).transpose(1, 2)
    scores += layer.variable_strength[None, :, None, None] * (u @ w.transpose(-1, -2))
    mask = tt[:, None, :] <= tt[:, :, None]
    weights = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
    expected = h + layer.out_proj[0]((weights @ v).transpose(1, 2).reshape_as(h))
    expected += layer.ffn(layer.norm_ffn(expected))
    plan = joint_sparse_plan(tt, valid, ~valid)
    actual = layer(h, None, ids, None, valid, tt, roles, 2, sparse_plan=plan)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    assert not torch.equal(actual[:, 0], h[:, 0])  # X receivers update too.


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("chunk", [1, 64])
@pytest.mark.parametrize("embedding", ["rbf", "rope", "transformer"])
def test_sdpa_reference_and_checkpoint_gradients(layers, chunk, embedding):
    a = model(n_layer=layers, receiver_chunk_size=chunk, time_embedding_type=embedding)
    b = model(
        n_layer=layers,
        attention_backend="reference",
        checkpoint_attention=False,
        time_embedding_type=embedding,
    )
    b.load_state_dict(a.state_dict())
    inputs = batch()
    x, y = a(**inputs), b(**inputs)
    torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
    x.square().sum().backward()
    y.square().sum().backward()
    for (name, p), (other, q) in zip(a.named_parameters(), b.named_parameters()):
        assert name == other
        # The shared TimeEmbedding retains unused legacy frequency parameters.
        if p.grad is None:
            assert q.grad is None, name
            continue
        assert q.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        torch.testing.assert_close(p.grad, q.grad, atol=3e-5, rtol=3e-4, msg=name)


@pytest.mark.parametrize("layers", [1, 3])
def test_future_x_and_y_never_enter_encoder_or_affect_prediction(layers):
    m = model(n_layer=layers).eval()
    inputs = batch()
    counts = []
    hook = m.encoder.register_forward_pre_hook(
        lambda _, args: counts.append(args[0].shape[1])
    )
    expected = m(**inputs)
    assert counts == [4]  # actual historical observations only
    assert not hasattr(m, "pred_token")
    for value in (torch.nan, torch.inf, -1e9):
        altered = {k: v.clone() for k, v in inputs.items()}
        altered["batch_value"][:, 4:] = value
        altered["batch_timestamp"][:, [5, 7]] = value  # ignored future X/padding
        torch.testing.assert_close(m(**altered), expected)
    hook.remove()
    values = inputs["batch_value"].clone().requires_grad_()
    m(**dict(inputs, batch_value=values)).square().sum().backward()
    assert (values.grad[:, 4:] == 0).all()
    assert (values.grad[:, :4].abs().sum(0) > 0).all()
    # Removing ignored X/padding rows leaves the Y forecasts identical.
    keep = torch.tensor([0, 1, 2, 3, 4, 6])
    smaller = {k: v[:, keep] for k, v in inputs.items()}
    torch.testing.assert_close(m(**smaller)[:, [4, 5]], expected[:, [4, 6]])


def test_forecast_rows_cannot_change_historical_states_and_causality():
    m = model(n_layer=2).eval()
    inputs = batch()
    encoded = []
    hook = m.layers[-1].register_forward_hook(
        lambda _, args, out: encoded.append(out.detach().clone())
    )
    m(**inputs)
    inputs["batch_timestamp"][:, [4, 6]] = torch.tensor([20.0, 30.0])
    m(**inputs)
    torch.testing.assert_close(encoded[0], encoded[1])
    hook.remove()
    value, tt, ids = (
        inputs[k][:, :4] for k in ("batch_value", "batch_timestamp", "batch_var_idx")
    )
    roles = inputs["batch_node_type"][:, :4]
    before = m.encode_observations(value, tt, ids, roles)
    value = value.clone()
    value[tt == 2.0] += 100.0
    after = m.encode_observations(value, tt, ids, roles)
    torch.testing.assert_close(before[tt < 2.0], after[tt < 2.0])


def test_permutation_padding_batching_and_empty_history():
    m = model().eval()
    inputs = batch()
    expected = m(**inputs)
    order = torch.tensor([6, 3, 0, 7, 1, 5, 4, 2])
    permuted = {k: v[:, order] for k, v in inputs.items()}
    torch.testing.assert_close(m(**permuted), expected[:, order])
    duplicated = {k: v.repeat(2, 1) for k, v in inputs.items()}
    torch.testing.assert_close(m(**duplicated), expected.repeat(2, 1, 1))
    # No own-variable history, then no history of any variable.
    for missing in ([1, 3], [0, 1, 2, 3]):
        empty = {k: v.clone() for k, v in inputs.items()}
        empty["batch_pad_mask"][:, missing] = 0
        assert torch.isfinite(m(**empty)).all()


def test_prefix_mean_time_boundaries_duplicates_and_gradient():
    features = torch.tensor([[1.0, 3.0], [3.0, 5.0], [8.0, 10.0]], requires_grad=True)
    times = torch.tensor([1.0, 1.0, 3.0])
    targets = torch.tensor([0.0, 1.0, 2.0, 3.0])
    actual, available = prefix_mean(features, times, targets)
    torch.testing.assert_close(
        actual, torch.tensor([[0.0, 0.0], [2.0, 4.0], [2.0, 4.0], [4.0, 6.0]])
    )
    assert available.tolist() == [False, True, True, True]
    actual.sum().backward()
    assert (features.grad > 0).all()
    empty, available = prefix_mean(features[:0], times[:0], targets)
    assert (empty == 0).all() and not available.any()


def test_all_configs_use_one_joint_layer_and_no_future_x():
    paths = list((ROOT / "config/JointGraphTransformer").glob("*/*.yaml"))
    assert len(paths) == 17
    for path in paths:
        c = yaml.safe_load(path.read_text())
        assert (
            c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] == []
        )
        p = c["model_config"]["model_params"]
        assert c["model_config"]["model_name"] == "JointGraphTransformer"
        assert p["n_layer"] == 1
        assert "n_cross_layer" not in p and "rolling_window_size" not in p


@pytest.mark.parametrize("selection,count", [("all", 5), ("records", 4)])
def test_launcher_selects_datasets_depth_device_and_batch(tmp_path, selection, count):
    out = tmp_path / "plan"
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        RUN_DIR=str(out),
        DRY_RUN="1",
        LAYERS="2",
        BATCH_SIZE="32",
        NO_EXOGENOUS="1",
    )
    run = subprocess.run(
        [
            "bash",
            "scripts/run_joint_graph_transformer.sh",
            selection,
            "--device",
            "cuda:1",
        ],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    configs = list(out.glob("*/config.yaml"))
    assert len(configs) == count
    for path in configs:
        c = yaml.safe_load(path.read_text())
        assert c["model_config"]["model_params"]["n_layer"] == 2
        assert c["train_config"]["batch_size"] == 32
        assert not c["data_config"]["dataset_params"]["use_exogenous"]
        assert (
            c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] == []
        )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["arguments"]["device"] == "cuda:1"
    assert manifest["future_exogenous"] is False


def test_all_five_datasets_train_and_export_history_only_protocol(tmp_path):
    for dataset in ("activity", "mimic", "physionet", "ushcn"):
        make_data(tmp_path, dataset)
    path = tmp_path / "DIST.npz"
    dist_archive(path)
    out = tmp_path / "runs"
    run = subprocess.run(
        [
            sys.executable,
            "scripts/run_joint_graph_transformer.py",
            "--output",
            str(out),
            "--data-root",
            str(tmp_path),
            "--dist-data",
            str(path),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--small-model",
            "--max-samples-per-split",
            "1",
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    logs = "\n".join(p.read_text()[-4000:] for p in out.glob("*/run.log"))
    assert run.returncode == 0, run.stdout + run.stderr + logs
    rows = json.loads((out / "summary.json").read_text())
    assert len(rows) == 5
    for row in rows:
        assert (
            row["exit_code"] == 0
            and np.isfinite(row["mse"])
            and np.isfinite(row["mae"])
        )
        assert row["parameters"] > 0 and row["epochs"] == 1
        results = out / row["dataset"] / "results"
        protocol = json.loads((results / "evaluation_protocol.json").read_text())
        assert protocol["known_future_exogenous_var_ids"] == []
        assert protocol["forecast_inputs"] == "Y_history_and_X_history"
        assert protocol["graph_operator"]["forecast_queries_in_encoder"] is False
        assert protocol["graph_operator"]["total_layers"] == 1
        mask = np.load(results / "test_y_mask.npy").astype(bool)
        ids = np.load(results / "test_var_idx.npy")[mask]
        assert set(ids.tolist()) <= set(protocol["target_ids"])


@pytest.mark.parametrize("no_exogenous", [False, True])
def test_processed_dag_cli_forces_history_only_even_with_copied_config(
    tmp_path, no_exogenous
):
    path, _, _ = processed_archive(tmp_path)
    c = yaml.safe_load(
        (ROOT / "config/JointGraphTransformer/processed/BE.yaml").read_text()
    )
    c["global_config"]["exen_data_path"] = str(path)
    c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] = "all"
    c["data_config"]["data_processor_params"].update(
        history_len=7, forecast_len=3, target_names=["Y"]
    )
    c["model_config"]["model_params"].update(hid_dim=8, node_dim=4, num_heads=2)
    c["train_config"]["trainer_params"]["max_epoch_num"] = 1
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(c))
    run = subprocess.run(
        [
            sys.executable,
            "main.py",
            "--config_path",
            str(config),
            "--device",
            "cpu",
            "--model_save_dir_path",
            str(tmp_path / "model"),
            "--result_save_dir_path",
            str(tmp_path / "result"),
        ]
        + (["--no-exogenous"] if no_exogenous else []),
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    p = json.loads((tmp_path / "result/evaluation_protocol.json").read_text())
    assert p["known_future_exogenous_var_ids"] == []
    assert p["forecast_inputs"] == (
        "Y_history_only" if no_exogenous else "Y_history_and_X_history"
    )
    assert p["graph_operator"]["total_layers"] == 1
    metrics = json.loads((tmp_path / "result/metrics.json").read_text())
    assert np.isfinite(metrics["test"]["mse_norm"])

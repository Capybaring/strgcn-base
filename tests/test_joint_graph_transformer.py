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
from models.STRGCN.STRGCNDirect import joint_sparse_plan, time_features

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(31)
    kwargs.setdefault("selection_top_k", None)
    kwargs.setdefault("include_future_x", False)
    kwargs.setdefault("use_time_bias", True)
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
@pytest.mark.parametrize("memory", ["variable", "observation"])
def test_sdpa_reference_and_checkpoint_gradients(layers, chunk, embedding, memory):
    a = model(n_layer=layers, receiver_chunk_size=chunk, time_embedding_type=embedding, memory_level=memory)
    b = model(
        n_layer=layers,
        attention_backend="reference",
        checkpoint_attention=False,
        time_embedding_type=embedding,
        memory_level=memory,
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
@pytest.mark.parametrize("revin", [False, True])
@pytest.mark.parametrize("memory", ["variable", "observation"])
def test_future_x_and_y_never_enter_encoder_or_affect_prediction(layers, revin, memory):
    m = model(n_layer=layers, use_revin=revin, memory_level=memory).eval()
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


@pytest.mark.parametrize("revin", [False, True])
@pytest.mark.parametrize("memory", ["variable", "observation"])
def test_permutation_padding_batching_and_empty_history(revin, memory):
    m = model(use_revin=revin, memory_level=memory).eval()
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


@pytest.mark.parametrize("chunk", [1, 64])
def test_query_decoder_equals_dense_cross_attention_and_two_residuals(chunk):
    decoder = model().query_decoder.eval()
    queries = torch.randn(1, 4, 8)
    history = torch.randn(1, 4, 8)
    times = torch.tensor([[2.0, 0.0, 1.0, 2.0]])
    targets = torch.tensor([[0.0, 1.0, 2.0, -1.0]])
    nq, nh = decoder.norm_attention(queries), decoder.norm_history(history)
    q = decoder._heads(decoder.q_proj[0](nq))
    k = decoder._heads(decoder.k_proj[0](nh))
    v = decoder._heads(decoder.v_proj[0](nh))
    logits = (q @ k.transpose(-1, -2)) / math.sqrt(decoder.head_dim)
    mask = times[:, None, None, :] <= targets[:, None, :, None]
    logits = logits.masked_fill(~mask, -torch.inf)
    logits = torch.where(mask.any(-1, keepdim=True), logits, 0.0)
    weights = torch.where(mask, logits.softmax(-1), 0.0)
    message = (weights @ v).transpose(1, 2).reshape_as(queries)
    # Exercise explicit output-bias suppression for empty causal prefixes.
    decoder.out_proj[0].bias.data.fill_(5.0)
    message = decoder.out_proj[0](message)
    message = torch.where(mask[:, 0].any(-1)[..., None], message, 0.0)
    expected = queries + message
    expected = expected + decoder.ffn(decoder.norm_ffn(expected))
    actual = decoder(queries, history, times, targets, chunk)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    empty = decoder(queries, history[:, :0], times[:, :0], targets, chunk)
    torch.testing.assert_close(empty, queries + decoder.ffn(decoder.norm_ffn(queries)))


@pytest.mark.parametrize("memory", ["variable", "observation"])
def test_decoder_reads_final_history_and_metadata_queries_without_global_mix(memory):
    m = model(memory_level=memory).eval()
    inputs = batch()
    captured = []
    hook = m.query_decoder.register_forward_pre_hook(
        lambda _, args: captured.append(args)
    )
    m(**inputs)
    hook.remove()
    assert not hasattr(m, "skip_mix")
    assert m.readout[0].in_features == m.hid_dim
    assert m.protocol()["mean_pooling"] is False
    assert m.protocol()["global_skip_mix"] is False
    source = torch.tensor([0, 1, 2, 3])
    target = torch.tensor([4, 6])
    values, times, ids, roles = (
        inputs[key][:, source]
        for key in (
            "batch_value",
            "batch_timestamp",
            "batch_var_idx",
            "batch_node_type",
        )
    )
    expected_history = m.encode_observations(values, times, ids, roles)
    if memory == "variable":
        expected_history, chosen = m.history_encoder(
            expected_history[0], ids[0], m.variable(ids[0])
        )
        expected_history = expected_history[None]
        assert chosen.tolist() == [0, 1, 2]
        torch.testing.assert_close(captured[0][2], torch.full((1, 3), 2.0))
    else:
        assert captured[0][1].shape[1] == 4
    torch.testing.assert_close(captured[0][1], expected_history)
    target_times = inputs["batch_timestamp"][:, target]
    target_ids = inputs["batch_var_idx"][:, target]
    expected_queries = time_features(
        m.query_time_embedding,
        target_times,
        torch.ones_like(target_times, dtype=torch.bool),
    ) + m.variable(target_ids)
    torch.testing.assert_close(captured[0][0], expected_queries)
    assert m.query_time_embedding is not m.time_embedding


def test_target_queries_are_independent_and_decoder_masks_later_history():
    decoder = model().query_decoder.eval()
    queries = torch.randn(1, 3, 8, requires_grad=True)
    history = torch.randn(1, 4, 8)
    times = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    targets = torch.tensor([[1.0, 3.0, 4.0]])
    before = decoder(queries, history, times, targets, 2)
    before[:, 0].square().sum().backward()
    assert queries.grad[:, 0].abs().sum() > 0
    assert (queries.grad[:, 1:] == 0).all()
    later = history.clone()
    later[:, 2:] += torch.randn_like(later[:, 2:]) * 100.0
    torch.testing.assert_close(
        decoder(queries, later, times, targets, 2)[:, 0], before[:, 0]
    )
    # Adding/removing forecast requests never changes the other outputs.
    chosen = torch.tensor([2, 0])
    actual = decoder(queries[:, chosen], history, times, targets[:, chosen], 1)
    torch.testing.assert_close(actual, before[:, chosen], atol=2e-6, rtol=2e-5)


def test_all_configs_use_selected_graph_and_known_future_x():
    paths = list((ROOT / "config/JointGraphTransformer").glob("*/*.yaml"))
    assert len(paths) == 17
    for path in paths:
        c = yaml.safe_load(path.read_text())
        assert (
            c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] == "all"
        )
        p = c["model_config"]["model_params"]
        assert c["model_config"]["model_name"] == "JointGraphTransformer"
        assert p["n_layer"] == 1
        assert p["memory_level"] == "variable"
        assert p["selection_top_k"] == 2 and p["include_future_x"] is True
        assert p["use_time_bias"] is False
        assert p["use_revin"] is False and p["revin_eps"] == 1e-5
        assert "n_cross_layer" not in p and "rolling_window_size" not in p


@pytest.mark.parametrize("selection,count", [("all", 5), ("records", 4)])
@pytest.mark.parametrize("revin", [False, True])
@pytest.mark.parametrize("memory", ["variable", "observation"])
def test_launcher_selects_datasets_depth_device_and_batch(tmp_path, selection, count, revin, memory):
    out = tmp_path / "plan"
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        RUN_DIR=str(out),
        DRY_RUN="1",
        LAYERS="2",
        BATCH_SIZE="32",
        NO_EXOGENOUS="1",
        USE_REVIN=str(int(revin)),
        REVIN_EPS="0.0002",
        MEMORY_LEVEL=memory,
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
        assert c["model_config"]["model_params"]["use_revin"] is revin
        assert c["model_config"]["model_params"]["memory_level"] == memory
        assert c["model_config"]["model_params"]["revin_eps"] == 0.0002
        assert c["train_config"]["batch_size"] == 32
        assert not c["data_config"]["dataset_params"]["use_exogenous"]
        assert (
            c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] == []
        )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["arguments"]["device"] == "cuda:1"
    assert manifest["future_exogenous"] is False
    assert manifest["revin"] is revin
    assert manifest["memory_level"] == memory


@pytest.mark.parametrize("revin", [False, True])
@pytest.mark.parametrize("memory", ["variable", "observation"])
def test_all_five_datasets_train_and_export_known_future_protocol(tmp_path, revin, memory):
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
            "--memory-level",
            memory,
        ] + (["--revin"] if revin else []),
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
        assert row["revin"] is revin
        assert row["memory_level"] == memory
        results = out / row["dataset"] / "results"
        protocol = json.loads((results / "evaluation_protocol.json").read_text())
        assert protocol["known_future_exogenous_var_ids"]
        assert protocol["forecast_inputs"] == "Y_history_X_history_and_known_future"
        assert protocol["graph_operator"]["forecast_queries_in_encoder"] is False
        graph = protocol["graph_operator"]
        assert graph["encoder_layers"] == 1 and graph["decoder_layers"] == 1
        assert (
            graph["total_layers"] == 2 and graph["forecast_queries_in_decoder"] is True
        )
        assert graph["mean_pooling"] is True and graph["global_skip_mix"] is False
        assert graph["selection_top_k"] == 2 and graph["use_time_bias"] is False
        assert graph["revin"]["enabled"] is revin
        assert graph["memory_level"] == memory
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
    c["model_config"]["model_params"].update(hid_dim=8, node_dim=4, num_heads=2, use_revin=True,
        selection_top_k=None, include_future_x=False, use_time_bias=True)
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
    assert p["graph_operator"]["encoder_layers"] == 1
    assert p["graph_operator"]["decoder_layers"] == 1
    assert p["graph_operator"]["revin"]["enabled"] is True
    metrics = json.loads((tmp_path / "result/metrics.json").read_text())
    assert np.isfinite(metrics["test"]["mse_norm"])


def test_revin_wraps_complete_network_and_inverse_precedes_loss():
    plain = model().eval()
    normalized = model(use_revin=True).eval()
    normalized.load_state_dict(plain.state_dict(), strict=True)
    inputs = batch()
    observed = inputs['batch_pad_mask'].bool() & (inputs['batch_node_type'] < 2)
    ids = inputs['batch_var_idx'].long()
    clean, stats = normalized.revin.normalize(inputs['batch_value'], ids, observed)
    expected = plain(**dict(inputs, batch_value=clean)).squeeze(-1)
    expected = normalized.revin.denormalize(expected, ids, stats)
    expected = torch.where(inputs['batch_pred_mask'].bool(), expected, 0)
    torch.testing.assert_close(normalized(**inputs).squeeze(-1), expected)
    # A normalized zero forecast must restore the historical target-variable mean.
    with torch.no_grad():
        normalized.readout[-1].weight.zero_()
        normalized.readout[-1].bias.zero_()
    output = normalized(**inputs).squeeze(-1)
    torch.testing.assert_close(output[:, [4, 6]], torch.full((1, 2), 2.5))
    assert (output[:, [0, 1, 2, 3, 5, 7]] == 0).all()


def test_revin_keeps_samples_independent_and_rejects_prefix_leakage():
    m = model(use_revin=True).eval()
    inputs = batch()
    combined = {k: v.repeat(2, 1) for k, v in inputs.items()}
    combined['batch_value'][1, :4] *= 20
    expected = torch.cat([m(**inputs), m(**{k: v[1:] for k, v in combined.items()})])
    torch.testing.assert_close(m(**combined), expected)
    inputs['batch_timestamp'][:, 4] = 1.0
    with pytest.raises(ValueError, match='prefix statistics'):
        m(**inputs)


def test_revin_disabled_is_checkpoint_and_prediction_compatible():
    old = model().eval()
    explicit = model(use_revin=False).eval()
    assert old.state_dict().keys() == explicit.state_dict().keys()
    explicit.load_state_dict(old.state_dict(), strict=True)
    torch.testing.assert_close(old(**batch()), explicit(**batch()), rtol=0, atol=0)


def test_variable_memory_requires_forecast_after_history_and_targets_stay_independent():
    m = model().eval()
    inputs = batch()
    expected = m(**inputs)
    inputs['batch_timestamp'][:, 4] = 1.0
    with pytest.raises(ValueError, match='prefix pooling'):
        m(**inputs)
    # The v2 option still accepts prefix queries without whole-window pooling.
    assert torch.isfinite(model(memory_level='observation')(**inputs)).all()
    inputs = batch()
    keep = torch.tensor([0, 1, 2, 3, 4, 5, 7])
    torch.testing.assert_close(m(**{k: v[:, keep] for k, v in inputs.items()})[:, 4], expected[:, 4])
    assert m.protocol()['memory_level'] == 'variable'
    old = model(memory_level='observation')
    assert old.history_encoder is None
    assert not any(k.startswith('history_encoder.') for k in old.state_dict())
    with pytest.raises(ValueError, match='memory_level'):
        model(memory_level='invalid')

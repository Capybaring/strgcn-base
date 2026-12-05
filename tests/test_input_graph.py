"""Input graph formula, native input preservation and runnable experiments."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from models.exogenous.fusion import Observations
from models.exogenous.input_graph import InputGraphAdapter

ROOT = Path(__file__).resolve().parents[1]


def example():
    x = Observations(
        torch.tensor([[1.0, -2.0, 4.0, 3.0]], dtype=torch.double),
        torch.tensor([[0.0, 1.0, 1.0, 4.0]], dtype=torch.double),
        torch.tensor([[1, 1, 2, 2]]),
        torch.ones(1, 4, dtype=torch.bool),
    )
    y = Observations(
        torch.tensor([[2.0, 0.0, -1.0]], dtype=torch.double),
        torch.tensor([[-1.0, 1.0, 3.0]], dtype=torch.double),
        torch.zeros(1, 3, dtype=torch.long),
        torch.ones(1, 3, dtype=torch.bool),
    )
    return x, y


def test_independent_attention_formula_causality_and_duplicate_times():
    torch.manual_seed(42)
    m = InputGraphAdapter(3, hidden=8, heads=2, chunk_size=2).double().eval()
    x, y = example()
    with torch.no_grad():
        m.gate.fill_(0.4)
    history = Observations(
        *(
            torch.cat([getattr(x, name), getattr(y, name)], 1)
            for name in ("values", "times", "variables", "valid")
        )
    )
    p0 = m.time(history.times, history.valid)
    p = m.bias_time(history.times, history.valid)
    h = m.value(history.values[..., None]) + m.variable(history.variables) + p0
    normalized = m.norm(h)
    head = lambda a: a.reshape(1, -1, 2, 4).transpose(1, 2)
    variable_head = lambda a: a.reshape(1, -1, 2, m.node_dim).transpose(1, 2)
    score = head(m.q(normalized[:, 4:])) @ head(m.k(normalized)).transpose(-1, -2) / 2
    score = (
        score
        + m.time_strength[None, :, None, None]
        * (p[:, 4:] @ p.transpose(-1, -2))[:, None]
    )
    score = score + m.variable_strength[None, :, None, None] * (
        variable_head(m.u(y.variables))
        @ variable_head(m.w(history.variables)).transpose(-1, -2)
    )
    legal = history.times[:, None] <= y.times[:, :, None]
    score = score.masked_fill(~legal[:, None], -torch.inf)
    weight = torch.where(legal.any(-1)[:, None, :, None], score.softmax(-1), 0)
    message = (weight @ head(m.v(normalized))).transpose(1, 2).reshape(1, 3, 8)
    expected = y.values + m.gate * m.out(message).squeeze(-1)
    torch.testing.assert_close(m(x, y), expected)
    assert legal[0, 0].sum() == 1 and legal[0, 0, 4]  # earliest Y reads itself
    changed = copy.deepcopy(x)
    changed.values[0, -1] = 1e6  # later X is excluded
    torch.testing.assert_close(m(changed, y), expected)
    changed = copy.deepcopy(x)
    changed.values[0, 2] += 100  # same-time distinct source retained
    assert not torch.allclose(m(changed, y)[:, 1:], expected[:, 1:])


def test_zero_gate_gradient_chunking_padding_permutation_and_reload():
    torch.manual_seed(3)
    m = InputGraphAdapter(3, hidden=8, heads=2, chunk_size=1).double().train()
    x, y = example()
    torch.testing.assert_close(m(x, y), y.values, atol=0, rtol=0)
    m(x, y).square().sum().backward()
    assert m.gate.grad.abs() > 0
    m.zero_grad()
    with torch.no_grad():
        m.gate.fill_(0.3)
    x.values.requires_grad_()
    before = m(x, y)
    params = (x.values, *m.parameters())
    grads = torch.autograd.grad(before.square().sum(), params, allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    assert grads[0].abs().sum() > 0
    assert grads[1 + list(dict(m.named_parameters())).index("q.weight")].abs().sum() > 0
    m.chunk_size = 100
    after = m(x, y)
    other = torch.autograd.grad(after.square().sum(), params, allow_unused=True)
    torch.testing.assert_close(before, after)
    for a, b in zip(grads, other):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b)
    order = torch.tensor([2, 0, 3, 1])
    permuted = Observations(
        *(getattr(x, k)[:, order] for k in ("values", "times", "variables", "valid"))
    )
    torch.testing.assert_close(before, m(permuted, y))
    padded = Observations(
        torch.cat([x.values, torch.tensor([[float("nan")]])], 1),
        torch.cat([x.times, torch.tensor([[float("nan")]])], 1),
        torch.cat([x.variables, torch.tensor([[999]])], 1),
        torch.tensor([[True, True, True, True, False]]),
    )
    torch.testing.assert_close(before, m(padded, y))
    fresh = InputGraphAdapter(3, hidden=8, heads=2).double()
    fresh.load_state_dict(m.state_dict())
    torch.testing.assert_close(before, fresh(x, y))
    padded.valid[:] = False
    only_y = Observations(
        *(getattr(x, name)[:, :0] for name in ("values", "times", "variables", "valid"))
    )
    torch.testing.assert_close(m(padded, y), m(only_y, y))


@pytest.mark.parametrize("embedding", ["rbf", "rope", "transformer"])
@pytest.mark.parametrize("biases", [True, False])
def test_common_encoding_scores_and_y_messages_match_full_model(embedding, biases):
    from models import JointGraphTransformer
    from models.STRGCN.STRGCNDirect import time_features

    m = (
        InputGraphAdapter(
            3,
            hidden=8,
            heads=2,
            time_embedding_type=embedding,
            use_time_bias=biases,
            use_variable_bias=biases,
        )
        .double()
        .eval()
    )
    full = (
        JointGraphTransformer(
            selection_top_k=None, include_future_x=False,
            num_vars=3,
            hid_dim=8,
            num_heads=2,
            node_dim=16,
            dropout=0.0,
            time_embedding_type=embedding,
            use_time_bias=biases,
            use_variable_bias=biases,
        )
        .double()
        .eval()
    )
    layer = full.layers[0]
    for a, b in [
        (full.encoder, m.value),
        (full.variable, m.variable),
        (full.time_embedding, m.time),
        (layer.norm_attention, m.norm),
        (layer.q_proj[0], m.q),
        (layer.k_proj[0], m.k),
        (layer.v_proj[0], m.v),
    ]:
        a.load_state_dict(b.state_dict())
    if biases:
        layer.time_embedding.load_state_dict(m.bias_time.state_dict())
        layer.adj_U.load_state_dict(m.u.state_dict())
        layer.adj_V.load_state_dict(m.w.state_dict())
        with torch.no_grad():
            layer.time_strength[0].copy_(m.time_strength)
            layer.variable_strength.copy_(m.variable_strength)
    x, y = example()
    history = Observations(
        *(
            torch.cat([getattr(x, name), getattr(y, name)], 1)
            for name in ("values", "times", "variables", "valid")
        )
    )
    hp, _, _, _ = m._encode(history)
    hf = full.encoder(history.values[..., None]) + full.variable(history.variables)
    hf = hf + time_features(full.time_embedding, history.times, history.valid)
    torch.testing.assert_close(hp, hf)
    plugin_messages, full_messages = [], []
    hp_hook = m.out.register_forward_pre_hook(
        lambda _, args: plugin_messages.append(args[0])
    )
    hf_hook = layer.out_proj[0].register_forward_pre_hook(
        lambda _, args: full_messages.append(args[0])
    )
    m(x, y)
    full.encode_observations(
        history.values,
        history.times,
        history.variables,
        torch.tensor([[0, 0, 0, 0, 1, 1, 1]]),
    )
    hp_hook.remove()
    hf_hook.remove()
    torch.testing.assert_close(
        plugin_messages[0], full_messages[0][:, 4:], atol=1e-10, rtol=1e-9
    )
    assert not hasattr(m, "ffn")
    if biases:
        assert m.time is not m.bias_time


def prepared_model(tmp_path, backbone, dataset):
    from test_mtan_query_fusion import prepared as mtan_prepared
    from test_query_fusion import prepared
    from test_tpatch_records import make_data

    from models.exogenous.adapter import HiPatchQueryFusion, TPatchQueryFusion
    from models.exogenous.mtan_adapter import MTANQueryFusion

    torch.manual_seed(42)
    make_data(tmp_path, dataset)
    g, ds = (mtan_prepared if backbone == "mtand" else prepared)(tmp_path, dataset)
    cls = {
        "tpatchgnn": TPatchQueryFusion,
        "hipatch": HiPatchQueryFusion,
        "mtand": MTANQueryFusion,
    }[backbone]
    params = {
        "hid_dim": 8,
        "n_heads": 1,
        "fusion_mode": "input_graph",
        "plugin_hidden": 8,
        "plugin_heads": 2,
    }
    if backbone == "mtand":
        params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
    else:
        params["n_layer"] = 1
    return cls(g, **params).eval(), ds


@pytest.mark.parametrize("backbone", ["tpatchgnn", "hipatch", "mtand"])
@pytest.mark.parametrize("dataset", ["activity", "mimic", "physionet", "ushcn"])
def test_native_inputs_label_future_x_isolation_and_backward(
    tmp_path, backbone, dataset
):
    m, ds = prepared_model(tmp_path, backbone, dataset)
    batch = ds.collate_fn([ds[0], ds[1]])
    snapshot = {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}
    prefix = "batch_backbone_mtan_" if backbone == "mtand" else "batch_backbone_"
    # Initial state exactly matches the same backbone without the plugin.
    plain = copy.deepcopy(m)
    plain.mode = "none"
    torch.testing.assert_close(m(**batch), plain(**batch), atol=0, rtol=0)
    with torch.no_grad():
        m.fusion.gate.fill_(0.4)
    enhanced = m.fusion.enhance_inputs(batch, m.backbone_ids, len(m.target_ids))
    values, mask = batch[prefix + "values"], batch[prefix + "mask"].bool()
    assert not torch.allclose(enhanced[prefix + "values"], values)
    torch.testing.assert_close(enhanced[prefix + "values"][~mask], values[~mask])
    assert enhanced[prefix + "times"] is batch[prefix + "times"]
    assert enhanced[prefix + "mask"] is batch[prefix + "mask"]
    # Confirm the enhanced values really enter the native encoder.
    captured = []
    if backbone == "mtand":
        hook = m.core.encoder.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach())
        )
    else:
        hook = m.core.register_forward_pre_hook(lambda module, args: None)
        original = m.core.encode_queries

        def encode(*args):
            captured.append(args[1].detach())
            return original(*args)

        m.core.encode_queries = encode
    prediction = m(**batch)
    hook.remove()
    received = (
        captured[-1][..., : len(m.backbone_ids)]
        if backbone == "mtand"
        else captured[-1]
    )
    torch.testing.assert_close(received, enhanced[prefix + "values"])
    changed = copy.deepcopy(batch)
    excluded = batch["batch_pad_mask"].bool() & (
        (batch["batch_node_type"] == 2) | (batch["batch_node_type"] == 3)
    )
    changed["batch_value"][excluded] = float("nan")
    torch.testing.assert_close(prediction, m(**changed))
    for key, value in snapshot.items():
        torch.testing.assert_close(batch[key], value)
    prediction.square().mean().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )
    assert m.fusion.out.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in m.core.parameters()
    )


@pytest.mark.parametrize("backbone", ["tpatchgnn", "hipatch", "mtand"])
def test_no_exogenous_and_duplicate_native_observations(tmp_path, backbone):
    m, ds = prepared_model(tmp_path, backbone, "activity")
    sample, origin = ds[0]
    extra = sample[(sample[:, 3] == 0) & (sample[:, 2] == m.target_ids[0])][:1].clone()
    assert len(extra)
    extra[:, 1] = 0
    batch = ds.collate_fn([(torch.cat([sample, extra]), origin)])
    with torch.no_grad():
        m.fusion.gate.fill_(0.5)
    assert torch.isfinite(m(**batch)).all()
    no_x = copy.deepcopy(batch)
    no_x["batch_pad_mask"][batch["batch_node_type"] == 0] = False
    enhanced = m.fusion.enhance_inputs(no_x, m.backbone_ids, len(m.target_ids))
    key = (
        "batch_backbone_mtan_values" if backbone == "mtand" else "batch_backbone_values"
    )
    assert torch.isfinite(enhanced[key]).all()
    # No external observations still leaves causal Y-to-Y/self neighborhoods.
    assert not torch.allclose(enhanced[key], no_x[key])


@pytest.mark.parametrize(
    "backbone", ["TPatchQueryFusion", "HiPatchQueryFusion", "MTANQueryFusion"]
)
def test_dist_forward_backward(tmp_path, backbone):
    from test_dist_query_fusion import test_dist_methods_backward_and_label_isolation

    test_dist_methods_backward_and_label_isolation(tmp_path, backbone, "input_graph")


def test_launcher_matrix_protocol_and_batch_size(tmp_path):
    for dataset in ["activity", "mimic", "physionet", "ushcn"]:
        (tmp_path / dataset / "processed").mkdir(parents=True)
    archive = tmp_path / "dist.npz"
    archive.touch()
    out = tmp_path / "runs"
    run = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/run_input_graph_query_fusion.sh"),
            "all",
            "all",
            "--device",
            "cpu",
        ],
        env={
            **os.environ,
            "PYTHON": sys.executable,
            "TPATCH_DATA_ROOT": str(tmp_path),
            "DIST_DATA_PATH": str(archive),
            "RUN_DIR": str(out),
            "COMPARE": "1",
            "DRY_RUN": "1",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    configs = list(out.glob("*/*/*/*/config.yaml"))
    assert len(configs) == 30
    assert {path.parent.name for path in configs} == {"original", "input_graph"}
    for path in configs:
        c = yaml.safe_load(path.read_text())
        p = c["model_config"]["model_params"]
        assert p["fusion_mode"] == (
            "input_graph" if path.parent.name == "input_graph" else "none"
        )
        if path.parent.name == "input_graph":
            assert p["plugin_hidden"] == 32 and p["plugin_heads"] == 4
        else:
            assert c["data_config"]["dataset_name"] in (
                "AllVariablePatchDataset",
                "AllVariableMTANDataset",
            )
        assert c["train_config"]["batch_size"] == 32
        assert (
            c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] == []
        )


@pytest.mark.parametrize(
    "backbone", ["TPatchQueryFusion", "HiPatchQueryFusion", "MTANQueryFusion"]
)
def test_one_epoch_real_training_entry(tmp_path, backbone):
    from test_tpatch_records import make_data

    make_data(tmp_path, "activity")
    out = tmp_path / "runs"
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_query_fusion.py"),
            "--output",
            str(out),
            "--data-root",
            str(tmp_path),
            "--datasets",
            "activity",
            "--backbones",
            backbone,
            "--variants",
            "original",
            "input_graph",
            "--input-mode",
            "HistExo",
            "--small-model",
            "--max-samples-per-split",
            "1",
            "--batch-size",
            "1",
            "--epochs",
            "1",
            "--device",
            "cpu",
        ],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    rows = json.loads((out / "summary.json").read_text())
    assert len(rows) == 2 and all(row["exit_code"] == 0 for row in rows)
    assert rows[1]["parameters"] > rows[0]["parameters"]
    metrics = json.loads(
        next(out.glob("*/activity/3407/input_graph/results/metrics.json")).read_text()
    )
    protocol = metrics["protocol"]["fusion"]
    assert (
        protocol["architecture"] == "aligned joint-history input graph transformer v2"
    )
    assert protocol["pre_attention_layer_norm"] is True
    assert protocol["independent_input_and_bias_time_encoding"] is True
    assert protocol["relation_node_dim"] == 16
    assert protocol["allow_future_x"] is False and protocol["graph_layers"] == 1

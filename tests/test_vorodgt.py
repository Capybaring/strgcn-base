"""Simplified absolute-density contract and end-to-end experiment entry points."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from test_voronoi_star import example

from models.exogenous.fusion import DynamicLagFusion, Observations
from models.exogenous.vorodgt import VoroDGT, absolute_density
from models.exogenous.voronoi_star import voronoi_star

ROOT = Path(__file__).resolve().parents[1]


def core(chunk_size=100):
    return VoroDGT(8, 3, heads=2, layers=2, chunk_size=chunk_size).double()


def test_phi_gets_ordered_raw_density_and_eta_reuses_only_existing_embedding():
    x = example()
    m = core().eval()
    seen = {}

    def record_phi(module, args):
        seen["rho"] = args[0].detach().clone()

    def record_eta(module, args):
        seen["eta"] = args[0].detach().clone()

    hooks = [
        m.phi.register_forward_pre_hook(record_phi),
        m.layers[0].eta.register_forward_pre_hook(record_eta),
    ]
    m(x)
    for hook in hooks:
        hook.remove()
    torch.testing.assert_close(seen["rho"][0, 1], x.times.new_tensor([0.2, 0.4, 0.5]))
    assert m.phi[0].in_features == 3
    assert not any(
        "reference" in k or "context" in k or "edge_kind" in k for k in m.state_dict()
    )
    star = voronoi_star(x.times, x.variables, x.valid, 3)
    idx = star.neighbors
    d = m.phi(seen["rho"])
    expected_d = d[:, :, None].expand(-1, -1, idx.shape[-1], -1)
    expected_e = m.variable(x.variables[torch.arange(1)[:, None, None], idx])
    torch.testing.assert_close(seen["eta"], torch.cat([expected_d, expected_e], -1))
    # All B sources of the same receiver have identical modulation input.
    cols = torch.where(star.edge_valid[0, 1] & (x.variables[0, idx[0, 1]] == 1))[0]
    assert len(cols) == 2
    torch.testing.assert_close(
        seen["eta"][0, 1, cols[0]], seen["eta"][0, 1, cols[1]], atol=0, rtol=0
    )
    # Absolute time dilation changes phi's input (no relative normalization).
    scaled = voronoi_star(2 * x.times + 17, x.variables, x.valid, 3)
    torch.testing.assert_close(absolute_density(scaled, torch.double), seen["rho"] / 2)


def test_unknown_slots_single_variable_and_no_reference_pass():
    t = torch.tensor([[0.0, 1.0, 4.0, 6.0]], dtype=torch.double)
    x = Observations(
        torch.ones_like(t),
        t,
        torch.zeros_like(t, dtype=torch.long),
        torch.ones_like(t, dtype=torch.bool),
    )
    star = voronoi_star(t, x.variables, x.valid, 3)
    rho = absolute_density(star, torch.double)
    torch.testing.assert_close(rho[0, :, 0], t.new_tensor([1.0, 0.5, 0.4, 0.5]))
    assert not rho[:, :, 1:].any()
    assert torch.isfinite(core()(x)).all()
    single = VoroDGT(8, 1, heads=2).double()
    assert torch.isfinite(single(x)).all()
    protocol = DynamicLagFusion(
        6, 3, hidden=8, heads=2, x_encoder="vorodgt", allow_future_x=True
    ).protocol()
    assert not protocol["reference_calibration_required"]
    assert protocol["architecture"] == "VoroDGT absolute-density simplified v1"


def test_matched_ablation_zero_gate_then_gradient_flow_and_chunk_equivalence():
    torch.manual_seed(91)
    x = example()
    x.values.requires_grad_()
    m = core(2).train()
    plain = copy.deepcopy(m)
    plain.use_density_encoding = False
    assert sum(p.numel() for p in m.parameters()) == sum(
        p.numel() for p in plain.parameters()
    )
    torch.testing.assert_close(m(x), plain(x), atol=0, rtol=0)
    m(x).square().sum().backward()
    assert m.layers[0].density_gate.grad.abs().sum() > 0
    m.zero_grad()
    x.values.grad = None
    with torch.no_grad():
        for layer in m.layers:
            layer.density_gate.fill_(0.2)
    out = m(x)
    params = [x.values] + list(m.parameters())
    grads = torch.autograd.grad(out.square().sum(), params, allow_unused=True)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    names = list(dict(m.named_parameters()))
    for name in ["phi.0.weight", "layers.0.eta.0.weight", "variable.weight"]:
        assert grads[1 + names.index(name)].abs().sum() > 0
    for layer in m.layers:
        layer.chunk_size = 100
    other = m(x)
    g2 = torch.autograd.grad(other.square().sum(), params, allow_unused=True)
    torch.testing.assert_close(out, other)
    for a, b in zip(grads, g2):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-7)
    before = plain(x)
    with torch.no_grad():
        plain.phi[0].weight.fill_(999.0)
        plain.layers[0].eta[-1].weight.fill_(999.0)
        plain.layers[0].density_gate.fill_(999.0)
    torch.testing.assert_close(before, plain(x), atol=0, rtol=0)


def test_observation_order_padding_and_checkpoint_reload():
    m = core().eval()
    x = example()
    with torch.no_grad():
        for layer in m.layers:
            layer.density_gate.fill_(0.3)
    order = torch.tensor([5, 2, 9, 1, 8, 0, 4, 7, 3, 6, 10])
    permuted = Observations(
        *(getattr(x, k)[:, order] for k in ["values", "times", "variables", "valid"])
    )
    torch.testing.assert_close(m(permuted), m(x)[:, order])
    pad = Observations(
        torch.cat([x.values, torch.tensor([[float("nan")]])], 1),
        torch.cat([x.times, torch.tensor([[float("nan")]])], 1),
        torch.cat([x.variables, torch.tensor([[999]])], 1),
        torch.cat([x.valid, torch.tensor([[False]])], 1),
    )
    torch.testing.assert_close(m(pad)[:, :11], m(x))
    assert not m(pad)[:, 11].any()
    fresh = core().eval()
    fresh.load_state_dict(m.state_dict())
    torch.testing.assert_close(fresh(x), m(x))


@pytest.mark.parametrize("backbone", ["tpatchgnn", "hipatch", "mtand"])
@pytest.mark.parametrize("dataset", ["activity", "mimic", "physionet", "ushcn"])
def test_adapter_labels_and_backbone_backward(tmp_path, backbone, dataset):
    from test_mtan_query_fusion import prepared as mtan_prepared
    from test_query_fusion import prepared
    from test_tpatch_records import make_data

    from models.exogenous.adapter import HiPatchQueryFusion, TPatchQueryFusion
    from models.exogenous.mtan_adapter import MTANQueryFusion

    make_data(tmp_path, dataset)
    g, ds = (mtan_prepared if backbone == "mtand" else prepared)(tmp_path, dataset)
    sample, origin = ds[0]
    batch = ds.collate_fn([(sample, origin)])
    params = {
        "hid_dim": 8,
        "n_heads": 1,
        "plugin_hidden": 8,
        "plugin_heads": 2,
        "x_layers": 2,
        "x_encoder": "vorodgt",
        "allow_future_x": True,
    }
    if backbone == "mtand":
        params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
        cls = MTANQueryFusion
    else:
        params["n_layer"] = 1
        cls = TPatchQueryFusion if backbone == "tpatchgnn" else HiPatchQueryFusion
    m = cls(g, **params).eval()
    before = m(**batch)
    changed = sample.clone()
    changed[batch["batch_pred_mask"][0].bool(), 1] = float("nan")
    torch.testing.assert_close(before, m(**ds.collate_fn([(changed, origin)])))
    before.square().sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in m.core.parameters()
    )


@pytest.mark.parametrize(
    "backbone", ["TPatchQueryFusion", "HiPatchQueryFusion", "MTANQueryFusion"]
)
@pytest.mark.parametrize("variant", ["vorodgt", "vorodgt_no_density"])
def test_dist_adapter(tmp_path, backbone, variant):
    from test_dist_query_fusion import test_dist_methods_backward_and_label_isolation

    test_dist_methods_backward_and_label_isolation(tmp_path, backbone, variant)


def test_launcher_all_creates_thirty_configs_with_batch32(tmp_path):
    for dataset in ["activity", "mimic", "physionet", "ushcn"]:
        (tmp_path / dataset / "processed").mkdir(parents=True)
    archive = tmp_path / "dist.npz"
    archive.touch()
    out = tmp_path / "run"
    run = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/run_vorodgt_query_fusion.sh"),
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
            "BATCH_SIZE": "32",
            "DRY_RUN": "1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    configs = list(out.glob("*/*/*/*/config.yaml"))
    assert len(configs) == 30
    for path in configs:
        c = yaml.safe_load(path.read_text())
        p = c["model_config"]["model_params"]
        assert p["x_encoder"] == "vorodgt" and p["x_layers"] == 2
        assert p.get("use_density_encoding", True) == (
            "no_density" not in path.parent.name
        )
        assert c["train_config"]["batch_size"] == 32


@pytest.mark.parametrize(
    "backbone", ["TPatchQueryFusion", "HiPatchQueryFusion", "MTANQueryFusion"]
)
def test_one_epoch_cli_has_no_calibration(tmp_path, backbone):
    from test_tpatch_records import make_data

    make_data(tmp_path, "activity")
    out = tmp_path / "run"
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
            "vorodgt_no_density",
            "vorodgt",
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
    assert len(rows) == 2 and all(r["exit_code"] == 0 for r in rows)
    assert rows[0]["parameters"] == rows[1]["parameters"]
    for f in out.glob("*/*/*/*/results/metrics.json"):
        d = json.loads(f.read_text())
        fusion = d["protocol"]["fusion"]
        assert fusion["architecture"] == "VoroDGT absolute-density simplified v1"
        assert fusion["reference_calibration_required"] is False
        assert "density_reference_fitted_pairs" not in fusion
        assert len(d["training_history"]) == 1

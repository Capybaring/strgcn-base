"""Native backbone parity, identical task information and Y-only supervision."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_tpatch_records import make_data
from torch.utils.data import DataLoader

from data_processors import TPatchRecordProcessor
from datasets import AllVariableMTANDataset, AllVariablePatchDataset, QueryFusionDataset
from models.exogenous.adapter import HiPatchQueryFusion, TPatchQueryFusion
from models.exogenous.mtan_adapter import MTANQueryFusion
from trainers.TPatchForecastTrainer import TPatchForecastTrainer
from utils.scaler import TPatchInputScaler
from utils.tpatch_evaluation import variable_macro_loss

ROOT = Path(__file__).resolve().parents[1]


def setup(root, dataset, backbone):
    make_data(root, dataset)
    g = {"device": "cpu"}
    data = TPatchRecordProcessor(
        g, dataset, data_root=root, max_samples_per_split=2
    ).process()
    scaler = TPatchInputScaler()
    scaler.fit(data["seen_data"])
    packet = scaler.transform(data["train_data"])
    cls = AllVariableMTANDataset if backbone == "mtand" else AllVariablePatchDataset
    ds = cls(
        packet,
        type="train",
        global_args=g,
        patch_size={"activity": 300, "mimic": 4, "physionet": 8, "ushcn": 2}[dataset],
    )
    params = {"hid_dim": 8, "n_heads": 1, "fusion_mode": "none"}
    if backbone == "mtand":
        cls = MTANQueryFusion
        params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
    else:
        cls = TPatchQueryFusion if backbone == "tpatchgnn" else HiPatchQueryFusion
        params["n_layer"] = 1
    model = cls(g, **params).eval()
    return g, data, packet, scaler, ds, model


@pytest.mark.parametrize("dataset", ["activity", "mimic", "physionet", "ushcn"])
@pytest.mark.parametrize("backbone", ["tpatchgnn", "hipatch", "mtand"])
def test_native_parity_and_identical_task_information(tmp_path, dataset, backbone):
    from datasets import MTANQueryDataset

    torch.manual_seed(7)
    _g, data, packet, _scaler, ds, model = setup(tmp_path, dataset, backbone)
    dim = len(packet["names"])
    assert packet["target_ids"] == data["train_data"]["target_ids"]
    assert ds.packet["target_ids"] == packet["target_ids"]
    assert ds.packet["evaluation_target_ids"] == packet["target_ids"]
    assert ds.packet["training_target_ids"] == packet["target_ids"]
    assert ds.packet["windows"] is packet["windows"]
    b = ds.collate_fn([ds[0], ds[1]])
    # This is the plugin dataset with the sole difference that native X history
    # is visible. The raw observations, Y labels and packing must be identical.
    cls = MTANQueryDataset if backbone == "mtand" else QueryFusionDataset
    reference = cls(
        packet,
        type="train",
        global_args={"device": "cpu"},
        patch_size={"activity": 300, "mimic": 4, "physionet": 8, "ushcn": 2}[dataset],
        backbone_history="yx",
        known_future_exogenous_var_ids=[],
    )
    ref = reference.collate_fn([reference[0], reference[1]])
    for key, value in ref.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(b[key], value)
    assert ds.backbone_ids == packet["target_ids"] + sorted(packet["exogenous_ids"])
    key = "batch_backbone_mtan_mask" if backbone == "mtand" else "batch_backbone_mask"
    assert b[key][..., len(packet["target_ids"]) :].any()
    mask = b["batch_pred_mask"].bool() & b["batch_pad_mask"].bool()
    assert not torch.isin(
        b["batch_var_idx"][mask], torch.tensor(packet["exogenous_ids"])
    ).any()
    assert "batch_train_mask" not in b  # Shared trainer/plugin code is unchanged.
    assert not ((b["batch_node_type"] == 2) & b["batch_pad_mask"].bool()).any()
    if dataset == "mimic":
        assert 52 in packet["target_ids"] and 76 in packet["exogenous_ids"]
        assert len(ds.backbone_ids) == 96
        assert set(packet["target_ids"]) | set(packet["exogenous_ids"]) == set(range(96))
    features = model.encode_queries(b)
    if backbone == "mtand":
        native = model.core(
            b["batch_backbone_mtan_values"],
            b["batch_backbone_mtan_times"],
            b["batch_backbone_mtan_mask"],
            b["batch_backbone_queries"],
            sample=False,
        )
    else:
        native = model.core.forecasting(
            b["batch_backbone_queries"],
            b["batch_backbone_values"],
            b["batch_backbone_times"],
            b["batch_backbone_mask"],
        )[0]
    torch.testing.assert_close(
        model.decode(features), native[..., : len(packet["target_ids"])]
    )
    assert not hasattr(model, "fusion")
    before = model(**b)
    altered = copy.deepcopy(b)
    altered["batch_value"][mask] = float("nan")
    torch.testing.assert_close(before, model(**altered))
    pred = before.squeeze(-1)
    pred.retain_grad()
    loss = variable_macro_loss(pred, b["batch_value"], mask, b["batch_var_idx"], dim)
    direct = []
    for var in packet["target_ids"]:
        take = mask & (b["batch_var_idx"] == var)
        if take.any():
            direct.append((pred[take] - b["batch_value"][take]).square().mean())
    torch.testing.assert_close(loss, torch.stack(direct).mean())
    loss.backward()
    assert pred.grad[mask].abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.core.parameters()
    )


def test_original_training_epoch_supervises_only_y(tmp_path, monkeypatch):
    import importlib

    g, _, packet, scaler, ds, model = setup(tmp_path, "activity", "tpatchgnn")
    loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn, shuffle=False)
    trainer = TPatchForecastTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=0.001),
        None,
        scaler,
        str(tmp_path / "states"),
        str(tmp_path / "results"),
        max_epoch_num=1,
        do_inverse_scaling=False,
        global_args=g,
    )
    seen = []

    def recording_loss(prediction, truth, mask, ids, num_vars):
        seen.append(set(ids[mask].tolist()))
        return variable_macro_loss(prediction, truth, mask, ids, num_vars)

    module = importlib.import_module("trainers.TPatchForecastTrainer")
    monkeypatch.setattr(module, "variable_macro_loss", recording_loss)
    assert np.isfinite(trainer.train_one_epoch(loader))
    assert seen and all(ids <= set(packet["target_ids"]) for ids in seen)
    trainer.evaluate(loader, ["mse", "mae"], test_flag=True)
    assert set(trainer.last_eval_var_idx[trainer.last_eval_mask].tolist()) <= set(
        packet["target_ids"]
    )
    assert (
        g["original_baseline_protocol"]["training_target_ids"] == packet["target_ids"]
    )


@pytest.mark.parametrize("backbone", ["tpatchgnn", "hipatch", "mtand"])
def test_original_and_plugin_share_native_capacity_and_initialization(
    tmp_path, backbone
):
    g, _, _, _, _, model = setup(tmp_path, "mimic", backbone)
    params = {"hid_dim": 8, "n_heads": 1}
    if backbone == "mtand":
        params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
    else:
        params["n_layer"] = 1
    torch.manual_seed(3407)
    original = type(model)(g, fusion_mode="none", **params)
    torch.manual_seed(3407)
    plugin = type(model)(
        g, fusion_mode="input_graph", plugin_hidden=8, plugin_heads=2, **params
    )
    assert original.backbone_ids == plugin.backbone_ids
    assert original.target_ids == plugin.target_ids
    assert original.core.state_dict().keys() == plugin.core.state_dict().keys()
    for name, value in original.core.state_dict().items():
        torch.testing.assert_close(
            value, plugin.core.state_dict()[name], atol=0, rtol=0
        )


def test_original_five_dataset_launcher_with_batch_override(tmp_path):
    import yaml

    for name in ("activity", "mimic", "physionet", "ushcn"):
        (tmp_path / name / "processed").mkdir(parents=True)
    archive = tmp_path / "dist.npz"
    archive.touch()
    output = tmp_path / "runs"
    run = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/run_original_backbones.sh"),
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
            "RUN_DIR": str(output),
            "DRY_RUN": "1",
            "BATCH_SIZE": "32",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    configs = list(output.glob("*/*/*/*/config.yaml"))
    assert len(configs) == 15
    for path in configs:
        config = yaml.safe_load(path.read_text())
        assert path.parent.name == "original"
        assert config["train_config"]["batch_size"] == 32
        assert config["model_config"]["model_params"]["fusion_mode"] == "none"


def test_original_batch_plans_all_twelve_without_plugins(tmp_path):
    import yaml

    data, output = tmp_path / "data", tmp_path / "runs"
    for dataset in ("activity", "mimic", "physionet", "ushcn"):
        (data / dataset / "processed").mkdir(parents=True)
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        TPATCH_DATA_ROOT=str(data),
        RUN_DIR=str(output),
        DRY_RUN="1",
    )
    command = ["bash", str(ROOT / "scripts/run_original_backbones.sh")]
    run = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=20, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr
    configs = list(output.glob("*/*/3407/original/config.yaml"))
    assert len(configs) == 12
    for path in configs:
        c = yaml.safe_load(path.read_text())
        assert c["model_config"]["model_params"]["fusion_mode"] == "none"
        assert c["data_config"]["dataset_params"]["backbone_history"] == "yx"
        assert (
            c["data_config"]["dataset_params"]["known_future_exogenous_var_ids"] == []
        )
        assert c["train_config"]["trainer_params"]["evaluation_scope"] == "endogenous"
    again = subprocess.run(
        command, env=env, capture_output=True, text=True, timeout=20, check=False
    )
    assert again.returncode != 0 and "FileExistsError" in again.stderr


def test_original_cli_one_epoch_all_models_and_datasets(tmp_path):
    data, output = tmp_path / "data", tmp_path / "runs"
    for dataset in ("activity", "mimic", "physionet", "ushcn"):
        make_data(data, dataset)
    run = subprocess.run(
        [
            sys.executable,
            "scripts/run_query_fusion.py",
            "--output",
            str(output),
            "--data-root",
            str(data),
            "--variants",
            "original",
            "--seeds",
            "3407",
            "--backbones",
            "TPatchQueryFusion",
            "HiPatchQueryFusion",
            "MTANQueryFusion",
            "--epochs",
            "1",
            "--max-samples-per-split",
            "2",
            "--small-model",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    rows = json.loads((output / "summary.json").read_text())
    assert len(rows) == 12 and all(row["exit_code"] == 0 for row in rows)
    for path in output.glob("*/*/3407/original/results"):
        m = json.loads((path / "metrics.json").read_text())
        p = m["protocol"]
        assert p["training_target_ids"] == p["target_ids"]
        assert (
            p["original_baseline"]["protocol_version"]
            == "original_endogenous_supervision_v2"
        )
        assert (
            p["fusion"]["mode"] == "none"
            and p["forecast_inputs"] == "Y_history_and_X_history"
        )
        mask = np.load(path / "test_y_mask.npy")
        ids = np.load(path / "test_var_idx.npy")
        assert set(ids[mask].tolist()) <= set(p["target_ids"])
        assert not np.isin(ids[mask], p["exogenous_var_ids"]).any()

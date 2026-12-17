"""All six baseline contracts on the same 12h -> 36h MIMIC task."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import datasets
from data_processors import TPatchRecordProcessor
from utils.scaler import TPatchInputScaler
from test_mimic_12h36h_exogenous import make_mimic

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('mimic_six', ROOT/'scripts/run_mimic_12h36h_six_baselines.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_plans_match_baseline_contracts_with_new_window_and_patch_span(tmp_path):
    new, old = tmp_path/'new', tmp_path/'old'
    env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(new), DRY_RUN='1',
        INPUT_MODE='NoExo', BATCH_SIZE='1', SEED='3407', FUSION_AGGREGATION='attention')
    env.pop('EPOCHS', None)
    result = subprocess.run(['bash', 'scripts/run_mimic_12h36h_six_baselines.sh', '--device', 'cuda:2', '--seeds', '2025', '2026', '2027'],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    result = subprocess.run([sys.executable, 'scripts/run_six_baselines_multiseed.py',
        '--output', str(old), '--datasets', 'mimic', '--device', 'cuda:2', '--plan-only'],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    manifest = json.loads((new/'manifest.json').read_text())
    assert manifest['seeds'] == [2025, 2026, 2027]
    assert manifest['total_runs'] == 18 and manifest['input_modes'] == ['FullExo']
    assert manifest['original_model_code_unchanged'] and not manifest['diagnostic']
    assert len(list(new.glob('seed_*/*/*/config.yaml'))) == 18
    for seed in (2025, 2026, 2027):
        for model in runner.MODELS:
            c = yaml.safe_load((new/f'seed_{seed}'/'FullExo'/model/'config.yaml').read_text())
            family = 'regular' if model in runner.REGULAR else 'irregular'
            previous = old/f'seed_{seed}'/family/'mimic'/model
            if family == 'irregular':
                previous = previous/'mimic'/str(seed)/'dag_mlp_linear'
            ref = yaml.safe_load((previous/'config.yaml').read_text())
            assert c['model_config'] == ref['model_config']
            ref['train_config']['device'] = 'cuda:2'
            assert c['train_config'] == ref['train_config']
            a, b = c['data_config'], ref['data_config']
            assert a['data_processor_params']['history_hours'] == 12
            assert a['data_processor_params']['forecast_hours'] == 36
            assert a['data_processor_params']['split_seed'] == 42
            assert a['dataset_name'] == b['dataset_name']
            expected = dict(b['dataset_params'])
            assert a['dataset_params'] == expected
            assert c['train_config']['batch_size'] == 32
            assert c['train_config']['trainer_params']['max_epoch_num'] == 30


@pytest.mark.parametrize('model', runner.MODELS)
@pytest.mark.parametrize('mode', ['FullExo', 'NoExo'])
def test_adapters_use_twelve_hours_only_and_identical_irregular_targets(tmp_path, model, mode):
    make_mimic(tmp_path)
    args = SimpleNamespace(data_root=tmp_path, device='cpu', max_samples_per_split=1,
        small_model=False, seq_len=12, epochs=None)
    config = runner.build_config(model, 2025, mode, args)
    d, g = config['data_config'], {}
    data = TPatchRecordProcessor(g, **d['data_processor_params']).process()
    scaler = TPatchInputScaler()
    scaler.fit(data['seen_data'])
    ds = getattr(datasets, d['dataset_name'])(scaler.transform(data['train_data']),
        type='train', global_args=g, **d['dataset_params'])
    batch = ds.collate_fn([ds[0]])
    mask = batch['batch_pad_mask'].bool()
    query = batch['batch_pred_mask'].bool()
    assert query.sum() == 5*53
    assert batch['batch_timestamp'][query].min() == .25
    assert batch['batch_timestamp'][query].max() == 1.
    assert len(set(batch['batch_var_idx'][query].tolist())) == 53
    assert (batch['batch_var_idx'][query] == 52).any()
    assert not (batch['batch_var_idx'][query] == 76).any()
    assert ((batch['batch_var_idx'][mask] == 76).any().item()) == (mode == 'FullExo')
    if mode == 'NoExo':
        assert set(batch['batch_node_type'][mask].tolist()) == {1, 3}
    else:
        assert ((batch['batch_node_type'] == 2) & mask).any()
    if model in runner.REGULAR:
        assert g['regular_grid']['seq_len'] == 12
        assert g['regular_grid']['pred_len'] == 37
        assert g['regular_grid']['step_native'] == 1.
        assert g['regular_grid']['history_native'] == 12
    else:
        source = yaml.safe_load((ROOT/f'config/{model}/tpatch/mimic.yaml').read_text())
        assert ds.npatch == math.ceil(12/source['data_config']['dataset_params']['patch_size'])
        prefix = 'batch_backbone_mtan_' if model == 'MTANQueryFusion' else 'batch_backbone_'
        times, observed = batch[prefix+'times'], batch[prefix+'mask'].bool()
        if model == 'MTANQueryFusion':
            times = times[..., None].expand_as(observed)
        assert (times[observed] < .25).all()


@pytest.mark.parametrize('mode', ['FullExo', 'NoExo'])
def test_all_six_models_train_and_export_12h36h_protocol(tmp_path, mode):
    make_mimic(tmp_path/'data')
    out = tmp_path/'run'
    result = subprocess.run([sys.executable, 'scripts/run_mimic_12h36h_six_baselines.py',
        '--output', str(out), '--data-root', str(tmp_path/'data'), '--device', 'cpu',
        '--input-mode', mode, '--seeds', '2025', '--epochs', '1', '--small-model',
        '--max-samples-per-split', '1'], cwd=ROOT, capture_output=True, text=True, timeout=240)
    logs = '\n'.join(f'{p}: {p.read_text()[-2000:]}' for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode == 0, result.stdout+result.stderr+logs
    rows = json.loads((out/'summary_mean_std.json').read_text())
    assert len(rows) == 6 and all(r['complete'] and r['completed_seeds'] == [2025] for r in rows)
    assert all(np.isfinite(r['mse_mean']) and r['mse_std'] is None for r in rows)
    for path in out.glob('seed_*/*/*/results/metrics.json'):
        metrics = json.loads(path.read_text())
        p = metrics['protocol']
        assert p['tpatch']['history'] == 12 and p['tpatch']['forecast'] == 36
        assert p['use_exogenous'] == (mode == 'FullExo')
        assert len(p['target_ids']) == 53
        if path.parents[1].name in runner.REGULAR:
            assert p['regular_grid']['history_native'] == 12
            assert p['regular_grid']['pred_len'] == 25  # Small 8-point history grid.
        else:
            assert p['fusion']['future_alignment'] == 'linear'
            assert not p['fusion']['backbone_future_x']


def test_both_mode_plans_and_partial_seed_summary(tmp_path):
    result = subprocess.run([sys.executable, 'scripts/run_mimic_12h36h_six_baselines.py',
        '--output', str(tmp_path/'plan'), '--compare-exogenous', '--plan-only'],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    assert len(list((tmp_path/'plan').glob('seed_*/*/*/config.yaml'))) == 60
    assert json.loads((tmp_path/'plan'/'manifest.json').read_text())['seeds'] == [2024, 2025, 2026, 2027, 2028]
    rows = [dict(model='DAG', input_mode='FullExo', seed=s, exit_code=0, mse=v, mae=v/2)
        for s, v in [(2025, 1.), (2026, 3.)]]
    rows.append(dict(model='DAG', input_mode='NoExo', seed=2025, exit_code=1, mse=None, mae=None))
    a, b = runner.write_summary(tmp_path, rows, [2025, 2026, 2027], ['DAG'], ['FullExo', 'NoExo'])
    assert not a['complete'] and a['completed_seeds'] == [2025, 2026]
    assert a['mse_mean'] == 2 and a['mse_std'] == pytest.approx(2**.5)
    assert not b['complete'] and b['mse_mean'] is None

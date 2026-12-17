"""MIMIC window boundaries, paired input ablation and unchanged mean-model runs."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from data_processors import TPatchRecordProcessor
from datasets import TPatchRecordDataset
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


def make_mimic(root):
    make_data(root, 'mimic', n=5)
    times = torch.tensor([0., 11., 12., 23., 24., 36., 48., 49.])
    records = []
    for i in range(5):
        values = torch.arange(len(times)*96).reshape(len(times), 96).float()+i
        records.append((f'r{i}', times, values, torch.ones_like(values)))
    torch.save(records, root/'mimic/processed/mimic.pt')


def test_exact_12h_boundary_same_targets_and_no_exogenous_inputs(tmp_path):
    make_mimic(tmp_path)
    g = {}
    data = TPatchRecordProcessor(g, 'mimic', data_root=tmp_path,
        history_hours=12, forecast_hours=36).process()
    old = TPatchRecordProcessor({}, 'mimic', data_root=tmp_path, history_hours=24, forecast_hours=24).process()
    p = data['train_data']
    assert (p['history_native'], p['forecast_native'], p['time_scale']) == (12, 36, 48)
    assert g['tpatch_protocol']['history'] == 12 and g['tpatch_protocol']['forecast'] == 36
    assert len(p['target_ids']) == 53 and len(p['exogenous_ids']) == 43
    assert p['baseline_ids'] == [] and 52 in p['target_ids'] and 76 in p['exogenous_ids']
    assert (old['train_data']['history_native'], old['train_data']['forecast_native']) == (24, 24)
    for split in ('train', 'valid', 'test'):
        assert [r[0] for r in data[f'{split}_data']['records']] == [r[0] for r in old[f'{split}_data']['records']]
    assert p['windows'][0][1:4] == (0, 2, 7)  # Include t=12 in forecast, t=48; exclude t=49.
    full = TPatchRecordDataset(p, type='train', global_args={}, use_exogenous=True,
        known_future_exogenous_var_ids='all')
    noexo = TPatchRecordDataset(p, type='train', global_args={}, use_exogenous=False,
        known_future_exogenous_var_ids=[])
    a, b = full[0], noexo[0]
    for sample in (a, b):
        hours = sample[:, 0]*48
        assert hours.max() == 48
        assert (hours[sample[:, 3] == 0] < 12).all()
        assert (hours[sample[:, 3] == 1] >= 12).all()
        assert (sample[:, 2] == 52.).any()
    x = torch.isin(a[:, 2], torch.tensor(p['exogenous_ids']).float())
    assert ((a[:, 0] == .25) & x & a[:, 3].bool()).any()
    assert not torch.isin(b[:, 2], torch.tensor(p['exogenous_ids']).float()).any()
    torch.testing.assert_close(a[~x], b)
    ab, bb = full.collate_fn([a]), noexo.collate_fn([b])
    for batch in (ab, bb):
        query = batch['batch_pred_mask'].bool()
        assert set(batch['batch_var_idx'][query].tolist()) == set(p['target_ids'])
        assert (batch['batch_timestamp'][query] >= .25).all()
    assert set(bb['batch_node_type'].flatten().tolist()) == {1, 3}


@pytest.mark.parametrize('dataset,history,forecast', [
    ('mimic', 12, None), ('mimic', 0, 48), ('mimic', True, 47),
    ('mimic', float('nan'), 36), ('mimic', 12, 48), ('physionet', 12, 36),
])
def test_invalid_or_unrelated_overrides_are_rejected(dataset, history, forecast):
    with pytest.raises(ValueError):
        TPatchRecordProcessor({}, dataset, history_hours=history, forecast_hours=forecast)


def test_dedicated_shell_plans_six_mean_runs_despite_old_environment(tmp_path):
    out = tmp_path/'plan'
    role = ROOT/'config/tpatch/roles/mimic.indices.json'
    original = role.read_bytes()
    env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(out), DRY_RUN='1',
        FUSION_AGGREGATION='attention', INPUT_MODE='HistExo', SEED='3407',
        BATCH_SIZE='192', LAYERS='4', LAG_DCF='1', TIME_DECAY='1', EPOCHS='50')
    result = subprocess.run(['bash', 'scripts/run_mimic_12h36h_exogenous.sh', '--device', 'cuda:2'],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['seeds'] == [2025, 2026, 2027]
    assert manifest['input_modes'] == ['FullExo', 'NoExo']
    assert manifest['history_hours'] == 12 and manifest['forecast_hours'] == 36
    assert manifest['fusion_aggregation'] == 'mean' and not manifest['diagnostic']
    paths = list(out.glob('seed_*/*/mimic/config.yaml'))
    assert len(paths) == 6 and role.read_bytes() == original
    template = yaml.safe_load((ROOT/'config/TemporalTripleMPGNN/tpatch/mimic.yaml').read_text())
    for path in paths:
        c = yaml.safe_load(path.read_text())
        full = path.parents[1].name == 'FullExo'
        d = c['data_config']
        assert d['data_processor_params']['history_hours'] == 12
        assert d['data_processor_params']['forecast_hours'] == 36
        assert d['data_processor_params']['split_seed'] == 42
        assert d['dataset_params']['use_exogenous'] == full
        assert d['dataset_params']['known_future_exogenous_var_ids'] == ('all' if full else [])
        expected = dict(template['model_config']['model_params'], include_future_x=full)
        assert 'fusion_aggregation' not in c['model_config']['model_params']
        assert c['model_config']['model_name'] == 'TemporalTripleMPGNN'
        assert c['model_config']['model_params'] == expected
        assert c['train_config']['batch_size'] == 32
        assert c['train_config']['random_seed'] == int(path.parents[2].name.split('_')[1])
        assert c['train_config']['device'] == 'cuda:2'
        assert c['train_config']['trainer_params']['max_epoch_num'] == 50
        assert c['train_config']['trainer_params']['early_stop_patience'] == 5


def test_both_modes_three_seeds_train_and_export_the_actual_task(tmp_path):
    make_mimic(tmp_path/'data')
    out = tmp_path/'train'
    result = subprocess.run([sys.executable, 'scripts/run_mimic_12h36h_exogenous.py',
        '--output', str(out), '--data-root', str(tmp_path/'data'), '--device', 'cpu',
        '--epochs', '1', '--small-model', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    logs = '\n'.join(f'{p}: {p.read_text()[-1800:]}' for p in out.glob('seed_*/*/mimic/run.log'))
    assert result.returncode == 0, result.stdout+result.stderr+logs
    summary = json.loads((out/'summary_mean_std.json').read_text())
    assert len(summary) == 2
    assert {r['input_mode'] for r in summary} == {'FullExo', 'NoExo'}
    assert all(r['complete'] and r['completed_seeds'] == [2025, 2026, 2027] for r in summary)
    assert all(np.isfinite(r['mse_mean']) and r['mse_std'] is not None for r in summary)
    paths = list(out.glob('seed_*/*/mimic/results/metrics.json'))
    assert len(paths) == 6
    for path in paths:
        protocol = json.loads(path.read_text())['protocol']
        assert protocol['tpatch']['history'] == 12 and protocol['tpatch']['forecast'] == 36
        assert 'prefix mean' in protocol['graph_operator']['fusion']
        assert protocol['graph_operator']['mpgnn_operator_count'] == 3
        assert protocol['use_exogenous'] == (path.parents[2].name == 'FullExo')
        assert len(protocol['target_ids']) == 53
    for seed in (2025, 2026, 2027):
        paths = [out/f'seed_{seed}'/mode/'mimic/checkpoints/record_splits.npz' for mode in ('FullExo', 'NoExo')]
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])


def test_partial_summary_preserves_both_modes_and_sample_std(tmp_path):
    spec = importlib.util.spec_from_file_location('mimic_compare', ROOT/'scripts/run_mimic_12h36h_exogenous.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [dict(input_mode='FullExo', seed=s, exit_code=0, mse=m, mae=m/2)
        for s, m in [(2025, 1.), (2026, 3.)]]
    rows.append(dict(input_mode='NoExo', seed=2025, exit_code=1, mse=None, mae=None))
    a, b = module.write_summary(tmp_path, rows, [2025, 2026, 2027])
    assert not a['complete'] and a['completed_seeds'] == [2025, 2026]
    assert a['mse_mean'] == 2 and a['mse_std'] == pytest.approx(2**.5)
    assert not b['complete'] and b['completed_seeds'] == [] and b['mse_mean'] is None

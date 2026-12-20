"""The new task boundary and paired runner, including real micro training."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml

from data_processors import TPatchRecordProcessor
from datasets import TPatchRecordDataset
from test_mimic_12h36h_exogenous import make_mimic

ROOT = Path(__file__).resolve().parents[1]


def test_shell_defaults_to_ten_own_model_runs_and_explicit_24h_task(tmp_path):
    out = tmp_path/'plan'
    result = subprocess.run(['bash','scripts/run_mimic_24h24h_hierarchical_mean.sh',
        '--device','cuda:0','--batch-size','16'], cwd=ROOT, capture_output=True, text=True,
        env={**os.environ,'PYTHON':sys.executable,'RUN_DIR':str(out),'DRY_RUN':'1'}, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['seeds'] == [2024,2025,2026,2027,2028]
    assert manifest['total_runs'] == 10 and manifest['input_modes'] == ['FullExo','NoExo']
    assert manifest['history_interval'] == '[0,24)' and manifest['forecast_interval'] == '[24,48]'
    paths = list(out.glob('seed_*/*/mimic/config.yaml'))
    assert len(paths) == 10
    for path in paths:
        c = yaml.safe_load(path.read_text())
        assert c['model_config']['model_name'] == 'TemporalTripleMPGNN'
        p = c['data_config']['data_processor_params']
        assert p['history_hours'] == p['forecast_hours'] == 24 and p['split_seed'] == 42
        params = c['model_config']['model_params']
        assert params['within_aggregation'] == params['fusion_aggregation'] == 'hierarchical_mean'
        full = path.parts[-3] == 'FullExo'
        assert params['include_future_x'] == full
        assert c['data_config']['dataset_params']['use_exogenous'] == full
        assert c['train_config']['batch_size'] == 16


def test_exact_24h_boundary_original_labels_and_noexo_pair(tmp_path):
    make_mimic(tmp_path)
    payload = TPatchRecordProcessor({},'mimic',data_root=tmp_path,
        history_hours=24,forecast_hours=24).process()['train_data']
    assert payload['time_scale'] == 48
    full = TPatchRecordDataset(payload,type='train',global_args={},use_exogenous=True,
        known_future_exogenous_var_ids='all')
    no = TPatchRecordDataset(payload,type='train',global_args={},use_exogenous=False,
        known_future_exogenous_var_ids=[])
    a,b = full[0],no[0]
    hours = a[:,0]*48
    assert (hours[a[:,3] == 0] < 24).all()
    assert (hours[a[:,3] == 1] >= 24).all() and hours.max() == 48
    is_x = torch.isin(a[:,2],torch.tensor(payload['exogenous_ids']).float())
    torch.testing.assert_close(a[~is_x],b)
    query = full.collate_fn([a])['batch_pred_mask'].bool()
    batch = full.collate_fn([a])
    assert (batch['batch_timestamp'][query] >= .5).all()
    assert (batch['batch_timestamp'][query] == .5).any()


def test_micro_training_reports_new_task_for_both_modes(tmp_path):
    make_mimic(tmp_path/'data')
    out = tmp_path/'train'
    result = subprocess.run([sys.executable,'scripts/run_mimic_24h24h_hierarchical_mean.py',
        '--data-root',str(tmp_path/'data'),'--output',str(out),'--device','cpu',
        '--seeds','2024','--epochs','1','--small-model','--max-samples-per-split','1',
        '--chunk-size','16','--score-budget','8192'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs = '\n'.join(p.read_text()[-2000:] for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode == 0,result.stdout+result.stderr+logs
    summaries = json.loads((out/'summary_mean_std.json').read_text())
    assert len(summaries) == 2
    for summary in summaries:
        assert summary['history_hours'] == summary['forecast_hours'] == 24
        assert summary['complete'] and summary['completed_seeds'] == [2024]
        assert np.isfinite(summary['mse_mean']) and np.isfinite(summary['mae_mean'])
    base = out/'seed_2024'
    results = [json.loads((base/mode/'mimic/results/metrics.json').read_text()) for mode in ['FullExo','NoExo']]
    for r in results:
        p = r['protocol']
        assert p['tpatch']['history'] == p['tpatch']['forecast'] == 24
        assert p['graph_operator']['hierarchical_mean_mpgnn_count'] == 3
    assert results[0]['test']['observed_count_by_target'] == results[1]['test']['observed_count_by_target']
    assert results[0]['protocol']['use_exogenous'] and not results[1]['protocol']['use_exogenous']

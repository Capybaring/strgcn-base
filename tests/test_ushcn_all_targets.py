"""Five-variable history-only task, seven models, original role files untouched."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from data_processors import TPatchRecordProcessor
from datasets import TPatchRecordDataset, RegularGridDataset, QueryFusionDataset
from utils.scaler import TPatchInputScaler
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['DAG', 'CrossLinear', 'XLinears', 'TPatchQueryFusion', 'HiPatchQueryFusion',
          'MTANQueryFusion', 'TemporalTripleMPGNN']


def prepare(tmp_path, all_targets=True):
    make_data(tmp_path, 'ushcn', n=5)
    g = {'device': 'cpu'}
    p = TPatchRecordProcessor(g, 'ushcn', data_root=tmp_path,
        max_samples_per_split=1, all_variables_as_targets=all_targets).process()
    scaler = TPatchInputScaler()
    scaler.fit(p['seen_data'])
    train = scaler.transform({'train_data': p['train_data']})
    return g, p, train


def test_task_override_keeps_original_roles_and_source_splits(tmp_path):
    role_file = ROOT/'config/tpatch/roles/ushcn.indices.json'
    original = role_file.read_bytes()
    g, p, train = prepare(tmp_path)
    assert role_file.read_bytes() == original
    assert p['train_data']['target_ids'] == list(range(5))
    assert p['train_data']['exogenous_ids'] == []
    ds = TPatchRecordDataset(train, type='train', global_args=g, use_exogenous=False,
                             known_future_exogenous_var_ids=[])
    b = ds.collate_fn([ds[0]])
    assert set(b['batch_var_idx'][b['batch_pred_mask'].bool()].tolist()) == set(range(5))
    assert set(b['batch_node_type'].flatten().tolist()) == {1, 3}
    assert g['tpatch_protocol']['effective_target_ids'] == list(range(5))
    old = TPatchRecordProcessor({}, 'ushcn', data_root=tmp_path, max_samples_per_split=1).process()
    assert old['train_data']['target_ids'] == [3, 4] and old['train_data']['exogenous_ids'] == [0, 1, 2]
    for split in ('train', 'valid', 'test'):
        assert [r[0] for r in old[f'{split}_data']['records']] == [r[0] for r in p[f'{split}_data']['records']]
    with pytest.raises(ValueError, match='isolated USHCN'):
        TPatchRecordProcessor({}, 'mimic', all_variables_as_targets=True)


@pytest.mark.parametrize('kind', ['regular', 'irregular', 'proposed'])
def test_all_future_values_are_labels_only(tmp_path, kind):
    import models
    g, p, train = prepare(tmp_path)
    kwargs = dict(type='train', global_args=g, known_future_exogenous_var_ids=[], use_exogenous=False)
    if kind == 'regular':
        ds = RegularGridDataset(train, seq_len=8, interpolation='linear', **kwargs)
        cls, params = models.DAG, dict(d_model=8, d_ff=16, n_heads=2, e_layers=1, patch_len=4, dropout=0.)
    elif kind == 'irregular':
        ds = QueryFusionDataset(train, patch_size=2, backbone_history='y', **kwargs)
        cls, params = models.TPatchQueryFusion, dict(hid_dim=8, n_layer=1, n_heads=1, fusion_mode='none')
    else:
        ds = TPatchRecordDataset(train, **kwargs)
        cls, params = models.TemporalTripleMPGNN, dict(hid_dim=8, num_heads=2, dropout=0., include_future_x=False)
    m = cls(global_args=g, **params).eval()
    b = ds.collate_fn([ds[0]])
    torch.manual_seed(47)
    before = m(**b)
    changed = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in b.items()}
    changed['batch_value'][changed['batch_pred_mask'].bool()] = float('nan')
    torch.manual_seed(47)
    torch.testing.assert_close(before, m(**changed))
    # Perturb future raw values, then regenerate ALL dataset inputs as well.
    packet = ds.packet
    rid, a, h, end, start = packet['windows'][0]
    packet['records'][rid][2][h:end] += 1000
    rebuilt = ds.collate_fn([ds[0]])
    torch.manual_seed(47)
    torch.testing.assert_close(before, m(**rebuilt))
    before.square().sum().backward()
    assert any(v.grad is not None and v.grad.abs().sum() > 0 for v in m.parameters())
    if kind == 'proposed':
        assert m.protocol()['active_mpgnn_message_branches'] == ['Y-Y']


def test_default_plan_has_all_21_runs_and_preserves_hyperparameters(tmp_path):
    out = tmp_path/'plan'
    p = subprocess.run([sys.executable, 'scripts/run_ushcn_all_targets.py',
        '--output', str(out), '--device', 'cuda:2', '--plan-only'],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout+p.stderr
    configs = list(out.glob('seed_*/*/config.yaml'))
    assert len(configs) == 21
    for path in configs:
        c = yaml.safe_load(path.read_text())
        name = c['model_config']['model_name']
        assert c['data_config']['data_processor_params']['all_variables_as_targets']
        assert not c['data_config']['dataset_params']['use_exogenous']
        assert c['data_config']['dataset_params']['known_future_exogenous_var_ids'] == []
        assert c['train_config']['batch_size'] == 192
        assert c['train_config']['random_seed'] == int(path.parent.parent.name.split('_')[1])
        assert c['train_config']['trainer_params']['max_epoch_num'] == (50 if name == 'TemporalTripleMPGNN' else 30)
        if name in MODELS[3:6]:
            assert c['model_config']['model_params']['fusion_mode'] == 'none'


def test_seven_model_training_and_five_target_metrics(tmp_path):
    make_data(tmp_path/'data', 'ushcn', n=5)
    out = tmp_path/'run'
    p = subprocess.run([sys.executable, 'scripts/run_ushcn_all_targets.py',
        '--data-root', str(tmp_path/'data'), '--output', str(out), '--seeds', '2025',
        '--device', 'cpu', '--epochs', '1', '--small-model', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=240)
    logs = '\n'.join(f'{x}:\n{x.read_text()[-2000:]}' for x in out.glob('seed_*/*/run.log'))
    assert p.returncode == 0, p.stdout+p.stderr+logs
    summary = json.loads((out/'summary_mean_std.json').read_text())
    assert len(summary) == 7 and all(r['complete'] for r in summary)
    for name in MODELS:
        d = json.loads((out/f'seed_2025/{name}/results/metrics.json').read_text())
        assert d['test']['target_ids'] == list(range(5))
        assert len(d['test']['observed_count_by_target']) == 5
        assert d['protocol']['known_future_exogenous_var_ids'] == []
        assert d['protocol']['exogenous_var_ids'] == []
        assert d['protocol']['tpatch']['all_variables_as_targets']

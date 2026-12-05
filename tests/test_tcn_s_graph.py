"""Time-sorted per-variable TCN, S-only graph and grouped exogenous comparisons."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from models.STRGCN.VariableTCN import VariableTCN
from test_selected_joint_graph import batch, model
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


def test_packed_tcn_matches_individual_sequences_and_cannot_mix_variables_or_padding():
    torch.manual_seed(12)
    tcn = VariableTCN(8, layers=3).double()
    h = torch.randn(11, 8, dtype=torch.double, requires_grad=True)
    ids = torch.tensor([0, 2, 0, 1, 2, 0, 2, 2, 0, 2, 0])
    times = torch.tensor([2., 1., 0., 4., 3., 1., 0., 2., 4., 5., 3.])
    identity = torch.randn(4, 8, dtype=torch.double, requires_grad=True)
    actual, present = tcn(h, ids, times, identity)
    expected = []
    for variable in range(4):
        take = torch.where(ids == variable)[0]
        if not len(take):
            expected.append(identity[variable]); continue
        take = take[times[take].argsort(stable=True)]
        value = tcn.norm(h[take]).T[None]
        mask = torch.ones(1, 1, len(take), dtype=torch.bool)
        for block in tcn.blocks:
            value = block(value, mask)
        expected.append(value[0, :, -1])
    torch.testing.assert_close(actual, torch.stack(expected), atol=1e-11, rtol=1e-9)
    assert present.tolist() == [True, True, True, False]
    actual[0].square().sum().backward()
    assert h.grad[ids == 0].abs().sum() > 0
    assert (h.grad[ids != 0] == 0).all()
    assert tcn.receptive_field == 29
    empty, present = tcn(h[:0], ids[:0], times[:0], identity)
    torch.testing.assert_close(empty, identity)
    assert not present.any()


def test_tcn_temporal_causality_inside_each_sequence():
    tcn = VariableTCN(8, 2)
    x = torch.randn(1, 8, 9)
    mask = torch.ones(1, 1, 9, dtype=torch.bool)
    def forward(value):
        for block in tcn.blocks:
            value = block(value, mask)
        return value
    original = forward(x)
    x[:, :, 5:] += 100
    torch.testing.assert_close(forward(x)[:, :, :5], original[:, :, :5])


@pytest.mark.parametrize('optimized', [False, True])
@pytest.mark.parametrize('backend', ['sdpa', 'reference'])
def test_s_only_graph_gradient_and_future_y_isolation(optimized, backend):
    m = model(memory_level='observation', decoder_association=False, use_variable_bias=False,
              association_encoder='tcn', tcn_layers=3, optimize_observation=optimized,
              attention_backend=backend).double()
    assert not any('adj_' in n or 'variable_strength' in n for n, _ in m.named_parameters())
    x = batch()
    x['batch_timestamp'] = x['batch_timestamp'].double()
    values = x['batch_value'].double().requires_grad_()
    p = m(**dict(x, batch_value=values))
    p.square().sum().backward()
    assert torch.isfinite(p).all()
    assert values.grad[:, 5:8].abs().sum() > 0
    assert (values.grad[:, 8:] == 0).all()
    assert m.association.feature.blocks[0].conv1.weight.grad.abs().sum() > 0
    assert m.layers[0].association_strength.grad.abs().sum() > 0
    x['batch_value'][:, 8:] = float('nan')
    torch.testing.assert_close(m(**dict(x, batch_value=x['batch_value'].double())), p)
    protocol = m.protocol()
    assert protocol['association_encoder'] == 'tcn'
    assert protocol['use_variable_bias'] is False
    assert protocol['mean_pooling'] is False and protocol['variable_pooling_stages'] == 0


def test_tcn_fast_and_reference_execution_agree():
    args = dict(memory_level='observation', decoder_association=False, use_variable_bias=False,
                association_encoder='tcn', tcn_layers=3)
    a = model(**args, optimize_observation=False).double()
    b = model(**args, optimize_observation=True).double()
    b.load_state_dict(a.state_dict())
    x = batch()
    x = {k: v.double() if k in ('batch_value', 'batch_timestamp') else v for k, v in x.items()}
    p, q = a(**x), b(**x)
    torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-8)
    p.square().sum().backward(); q.square().sum().backward()
    for (name, u), (_, v) in zip(a.named_parameters(), b.named_parameters()):
        if u.grad is None:
            assert v.grad is None, name
        else:
            torch.testing.assert_close(u.grad, v.grad, atol=1e-9, rtol=1e-7, msg=name)


def test_compare_launcher_plans_full_group_before_noexo_group(tmp_path):
    subprocess.run(['bash', 'scripts/run_tcn_s_graph.sh', 'records', '--device', 'cuda:2'], cwd=ROOT,
        env=dict(os.environ, PYTHON=sys.executable, DRY_RUN='1', RUN_DIR=str(tmp_path/'plan')),
        capture_output=True, text=True, check=True)
    out = tmp_path/'plan'
    manifest = json.loads((out/'manifest.json').read_text())
    expected = [(mode, ds) for mode in ('FullExo', 'NoExo')
                for ds in ('activity', 'mimic', 'physionet', 'ushcn')]
    assert [(r['input_mode'], r['dataset']) for r in manifest['run_order']] == expected
    for mode, dataset in expected:
        config = yaml.safe_load((out/mode/dataset/'config.yaml').read_text())
        p = config['model_config']['model_params']
        assert p['association_encoder'] == 'tcn' and p['use_variable_bias'] is False
        assert p['decoder_association'] is False and p['optimize_observation'] is True
        assert p['memory_level'] == 'observation' and p['selection_top_k'] == 2
        assert p['include_future_x'] is (mode == 'FullExo')
        assert config['data_config']['dataset_params']['use_exogenous'] is (mode == 'FullExo')
        assert config['data_config']['dataset_params']['known_future_exogenous_var_ids'] == ('all' if mode=='FullExo' else [])
        assert config['train_config']['batch_size'] == 32


def test_eight_synthetic_runs_train_in_requested_order(tmp_path):
    for ds in ('activity', 'mimic', 'physionet', 'ushcn'):
        make_data(tmp_path, ds)
    out = tmp_path/'run'
    run = subprocess.run([sys.executable, 'scripts/run_joint_graph_transformer.py', '--output', str(out),
        '--data-root', str(tmp_path), '--datasets', 'activity', 'mimic', 'physionet', 'ushcn',
        '--association-encoder', 'tcn', '--no-variable-bias', '--decoder-mode', 'observation',
        '--compare-exogenous', '--epochs', '1', '--batch-size', '1', '--small-model',
        '--max-samples-per-split', '1'], cwd=ROOT, capture_output=True, text=True, timeout=240)
    logs='\n'.join(p.read_text()[-2000:] for p in out.glob('*/*/run.log'))
    assert run.returncode == 0, run.stdout+run.stderr+logs
    rows=json.loads((out/'summary.json').read_text())
    assert [r['input_mode'] for r in rows] == ['FullExo']*4+['NoExo']*4
    for r in rows:
        assert r['exit_code']==0 and np.isfinite(r['mse']) and np.isfinite(r['mae'])
        p=json.loads((out/r['input_mode']/r['dataset']/'results/evaluation_protocol.json').read_text())
        assert p['graph_operator']['association_encoder']=='tcn'
        assert p['graph_operator']['use_variable_bias'] is False
        assert p['graph_operator']['optimized_observation'] is True
        assert p['graph_operator']['tcn_receptive_field_observations']==1021
        assert bool(p['known_future_exogenous_var_ids']) is (r['input_mode']=='FullExo')

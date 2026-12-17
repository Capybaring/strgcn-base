"""Three independent attention MPGNNs, dense reference, causality and MIMIC runs."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F
import yaml

from models import TemporalTripleMPGNN
from models.STRGCN.LateVariableAttentionMPGNN import LateVariableAttentionMPGNN
from test_decay_mpgnn import batch
from test_mimic_12h36h_exogenous import make_mimic
import test_triple_mpgnn as baseline

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4, exogenous_var_indices=[0, 2, 3],
        hid_dim=8, num_heads=2, dropout=0., within_aggregation='attention',
        fusion_aggregation='attention', **kwargs)


def test_three_independent_operators_initial_uniform_parity_and_rng():
    torch.manual_seed(47)
    mean = TemporalTripleMPGNN(num_vars=4, exogenous_var_indices=[0, 2, 3],
        hid_dim=8, num_heads=2, dropout=0.).eval()
    state = torch.random.get_rng_state().clone()
    attention = model().eval()
    torch.testing.assert_close(state, torch.random.get_rng_state(), rtol=0, atol=0)
    assert sum(isinstance(op, LateVariableAttentionMPGNN) for op in attention.modules()) == 3
    old = dict(mean.named_parameters())
    for name, p in attention.named_parameters():
        if name in old:
            torch.testing.assert_close(p, old[name], rtol=0, atol=0, msg=name)
    branches = [attention.within_x, attention.within_y, attention.fusion]
    for i, a in enumerate(branches):
        assert not a.q.weight.any()
        for b in branches[i+1:]:
            assert not {id(p) for p in a.parameters()} & {id(p) for p in b.parameters()}
            assert not torch.equal(a.k.weight, b.k.weight)
    assert sum(p.numel() for p in attention.parameters())-sum(p.numel() for p in mean.parameters()) == 3*4*8**2
    torch.testing.assert_close(attention(**batch()), mean(**batch()))
    protocol = attention.protocol()
    assert protocol['attention_mpgnn_count'] == 3
    assert protocol['within_role_aggregation'] == protocol['fusion_aggregation'] == 'attention'


@pytest.mark.parametrize('backend', ['sdpa', 'reference'])
def test_learned_three_stage_pipeline_matches_dense_values_and_gradients(backend):
    actual = model(attention_backend=backend).double()
    for op in (actual.within_x, actual.within_y, actual.fusion):
        torch.nn.init.normal_(op.q.weight)
    reference = copy.deepcopy(actual)
    x = torch.randn(1, 4, 8, dtype=torch.double, requires_grad=True)
    y = torch.randn(1, 3, 8, dtype=torch.double, requires_grad=True)
    rx, ry = x.detach().clone().requires_grad_(), y.detach().clone().requires_grad_()
    xt = torch.tensor([[0., .2, .4, .9]], dtype=torch.double)
    yt = torch.tensor([[.1, .3, .5]], dtype=torch.double)
    historical_x = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    yvalid = torch.ones(1, 3, dtype=torch.bool)
    xi, yi = torch.tensor([[0, 2, 0, 2]]), torch.ones(1, 3, dtype=torch.long)
    tx, ty = torch.randn_like(x), torch.randn_like(y)
    out, memory = actual.fuse_features(y, x, yt, xt, yvalid, historical_x,
        ty, tx, None, yi, xi)

    def dense(op, receiver, source, rt, st, valid, sources, types_r, types_s):
        r = op.receiver_norm(receiver+F.pad(types_r, (0, 8)))
        s = op.source_norm(source+F.pad(types_s, (0, 8)))
        legal = sources[:, None, :] & (st[:, None, :] <= rt[:, :, None])
        active = legal.any(-1)
        score = op.q(r) @ op.k(s).transpose(-1, -2)/8**.5
        score = torch.where(active[..., None], score.masked_fill(~legal, -torch.inf), 0.)
        weights = torch.where(legal, score.softmax(-1), 0.)
        summary = weights @ op.message(s)
        base = op.residual(receiver)
        delta = op.update(torch.cat((r, summary), -1))
        return torch.where((valid & active)[..., None], base+delta, base)

    ex, ey = reference.variable(xi), reference.variable(yi)
    cx, cy = torch.cat((rx, ex), -1), torch.cat((ry, ey), -1)
    xv = torch.ones_like(historical_x)
    nx = dense(reference.within_x, cx, cx, xt, xt, xv, xv, tx, tx)
    ny = dense(reference.within_y, cy, cy, yt, yt, yvalid, yvalid, ty, ty)
    cx, cy = torch.cat((nx, ex), -1), torch.cat((ny, ey), -1)
    expected = dense(reference.fusion, cy, cx, yt, xt, yvalid, historical_x, ty, tx)
    expected_memory = reference.x_memory(cx)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(memory, expected_memory)
    (out.square().sum()+memory.square().sum()).backward()
    (expected.square().sum()+expected_memory.square().sum()).backward()
    torch.testing.assert_close(x.grad, rx.grad)
    torch.testing.assert_close(y.grad, ry.grad)
    for (name, p), (_, q) in zip(actual.named_parameters(), reference.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, msg=name)
    for op in (actual.within_x, actual.within_y, actual.fusion):
        assert op.q.weight.grad.abs().sum() > 0
        assert op.k.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('mode', ['FullExo', 'HistExo', 'NoExo'])
def test_three_attention_modes_static_padding_labels_and_permutation(monkeypatch, mode):
    monkeypatch.setattr(baseline, 'model', model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_future_x_cannot_enter_history_through_any_attention_branch():
    m = model().eval()
    for op in (m.within_x, m.within_y, m.fusion):
        torch.nn.init.normal_(op.q.weight)
    captures = []
    hook = m.fusion.register_forward_hook(lambda mod, args, out: captures.append(out.detach().clone()))
    before = m(**batch())
    changed = batch()
    changed['batch_value'][0, 10] += 100
    after = m(**changed)
    hook.remove()
    torch.testing.assert_close(captures[0], captures[1])
    torch.testing.assert_close(before[:, 9], after[:, 9])
    assert not torch.allclose(before[:, 11], after[:, 11])


def test_shell_plans_only_one_model_three_seeds_on_mimic_12h36h(tmp_path):
    out = tmp_path/'plan'
    env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(out), DRY_RUN='1', EPOCHS='50',
        INPUT_MODE='NoExo', FUSION_AGGREGATION='mean', BATCH_SIZE='192', DATASET='physionet')
    result = subprocess.run(['bash', 'scripts/run_mimic_12h36h_three_attention.sh', '--device', 'cuda:2'],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    paths = list(out.glob('seed_*/*/*/config.yaml'))
    assert len(paths) == 3
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['seeds'] == [2025, 2026, 2027] and manifest['total_runs'] == 3
    assert manifest['attention_mpgnn_count'] == 3 and manifest['input_mode'] == 'FullExo'
    assert manifest['checkpoint_aggregation'] and not manifest['diagnostic']
    source = yaml.safe_load((ROOT/'config/TemporalTripleMPGNN/tpatch/mimic.yaml').read_text())
    for path in paths:
        c = yaml.safe_load(path.read_text())
        assert c['model_config']['model_name'] == 'TemporalTripleMPGNN'
        params = c['model_config']['model_params']
        assert params['within_aggregation'] == params['fusion_aggregation'] == 'attention'
        assert params['checkpoint_aggregation']
        assert all(params[k] == v for k, v in source['model_config']['model_params'].items())
        d = c['data_config']
        assert d['data_processor_params']['history_hours'] == 12
        assert d['data_processor_params']['forecast_hours'] == 36
        assert d['dataset_params']['use_exogenous']
        assert d['dataset_params']['known_future_exogenous_var_ids'] == 'all'
        assert c['train_config']['batch_size'] == 32
        assert c['train_config']['random_seed'] == int(path.parents[2].name.split('_')[1])
        assert c['train_config']['trainer_params']['max_epoch_num'] == 50


def test_three_seeds_train_and_record_three_attention_protocol(tmp_path):
    make_mimic(tmp_path/'data')
    out = tmp_path/'train'
    result = subprocess.run([sys.executable, 'scripts/run_mimic_12h36h_three_attention.py',
        '--data-root', str(tmp_path/'data'), '--output', str(out), '--device', 'cpu',
        '--epochs', '1', '--small-model', '--max-samples-per-split', '1',
        '--chunk-size', '16', '--score-budget', '256'],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    logs = '\n'.join(f'{p}: {p.read_text()[-1800:]}' for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode == 0, result.stdout+result.stderr+logs
    summary = json.loads((out/'summary_mean_std.json').read_text())
    assert len(summary) == 1 and summary[0]['complete']
    assert summary[0]['completed_seeds'] == [2025, 2026, 2027]
    assert np.isfinite(summary[0]['mse_mean']) and summary[0]['mse_std'] is not None
    paths = list(out.glob('seed_*/*/*/results/metrics.json'))
    assert len(paths) == 3
    for path in paths:
        p = json.loads(path.read_text())['protocol']
        assert p['relation_scope'] == 'variable_temporal_attention_then_triple_attention_mpgnn'
        assert p['graph_operator']['attention_mpgnn_count'] == 3
        assert p['graph_operator']['within_role_aggregation'] == p['graph_operator']['fusion_aggregation'] == 'attention'
        assert p['tpatch']['history'] == 12 and p['tpatch']['forecast'] == 36
        assert p['use_exogenous'] and len(p['target_ids']) == 53


def test_attention_summary_does_not_hide_missing_seeds(tmp_path):
    spec = importlib.util.spec_from_file_location('three_attention_runner', ROOT/'scripts/run_mimic_12h36h_three_attention.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [dict(seed=s, exit_code=0, mse=v, mae=v/2) for s, v in [(2025, 1.), (2026, 3.)]]
    rows.append(dict(seed=2027, exit_code=1, mse=None, mae=None))
    result = module.write_summary(tmp_path, rows, [2025, 2026, 2027])
    assert not result['complete'] and result['completed_seeds'] == [2025, 2026]
    assert result['mse_mean'] == 2 and result['mse_std'] == pytest.approx(2**.5)

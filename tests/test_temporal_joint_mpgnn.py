"""Joint mean graph: dense reference, role-free edges, causal paths and CLI."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from models import TemporalJointMPGNN
from models.STRGCN.TemporalAttentionMPGNN import LateVariablePrefixMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
import test_triple_mpgnn as baseline

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return TemporalJointMPGNN(num_vars=4, exogenous_var_indices=[0, 2, 3],
                             hid_dim=8, num_heads=2, dropout=0., **kwargs)


def test_single_joint_graph_matches_dense_values_and_gradients():
    a = model().double()
    b = copy.deepcopy(a)
    assert sum(isinstance(m, LateVariablePrefixMPGNN) for m in a.modules()) == 1
    x = torch.randn(2, 4, 8, dtype=torch.double, requires_grad=True)
    y = torch.randn(2, 3, 8, dtype=torch.double, requires_grad=True)
    xx = x.detach().clone().requires_grad_()
    yy = y.detach().clone().requires_grad_()
    xt = torch.tensor([[.1, .6, 1., float('inf')], [.2, .4, float('inf'), float('inf')]], dtype=torch.double)
    yt = torch.tensor([[.2, .6, .8], [.1, .3, 0.]], dtype=torch.double)
    xv = torch.isfinite(xt)
    yv = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    xi = torch.tensor([[0, 2, 0, 0], [2, 0, 0, 0]])
    yi = torch.ones(2, 3, dtype=torch.long)
    tx, ty = torch.randn_like(x), torch.randn_like(y)
    actual = a.fuse_features(y, x, yt, xt, yv, xv, ty, tx, None, yi, xi)
    h = torch.cat((xx, yy), 1)
    valid = torch.cat((xv, yv), 1)
    t = torch.cat((xt, yt), 1)
    identity = b.variable(torch.cat((xi, yi), 1))
    nodes = torch.cat((h, identity), -1)
    op = b.fusion
    msg = op.message(op.source_norm(nodes))
    legal = valid[:, None, :] & (t[:, None, :] <= t[:, :, None])
    mean = legal.double() @ msg / legal.sum(-1).clamp_min(1)[..., None]
    out = op.residual(nodes) + op.update(torch.cat((op.receiver_norm(nodes), mean), -1))
    out = torch.where(valid[..., None], out, h)
    expected = (out[:, 4:], b.x_memory(torch.cat((out[:, :4], identity[:, :4]), -1)))
    for u, v in zip(actual, expected):
        torch.testing.assert_close(u, v)
    sum(z.square().sum() for z in actual).backward()
    sum(z.square().sum() for z in expected).backward()
    torch.testing.assert_close(x.grad, xx.grad)
    torch.testing.assert_close(y.grad, yy.grad)
    for (name, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, msg=name)
    # Type embeddings do not affect this graph at all.
    changed = a.fuse_features(y, x, yt, xt, yv, xv, ty+100, tx-100, None, yi, xi)
    for u, v in zip(actual, changed):
        torch.testing.assert_close(u, v)


def test_y_to_x_and_x_to_y_edges_and_causal_future_isolation():
    m = model().eval()
    captures = []
    handle = m.fusion.register_forward_hook(lambda mod, args, out: captures.append(out.detach().clone()))
    original = batch()
    before = m(**original)
    changed = batch()
    changed['batch_value'][0, 3] += 30  # Y at .3 -> X at .4, but not X at .2
    m(**changed)
    torch.testing.assert_close(captures[0][:, :2], captures[1][:, :2])
    assert not torch.allclose(captures[0][:, 2], captures[1][:, 2])
    changed = batch()
    changed['batch_value'][0, 4] += 30  # X at .4 -> Y at .5, but not Y at .3
    m(**changed)
    nx = 6
    torch.testing.assert_close(captures[0][:, nx:nx+2], captures[2][:, nx:nx+2])
    assert not torch.allclose(captures[0][:, nx+2], captures[2][:, nx+2])
    changed = batch()
    changed['batch_value'][0, 10] += 100  # known X at 1.0
    after = m(**changed)
    torch.testing.assert_close(captures[0][:, nx:], captures[3][:, nx:])
    torch.testing.assert_close(before[:, 9], after[:, 9])
    assert not torch.allclose(before[:, 11], after[:, 11])
    handle.remove()
    p = m.protocol()
    assert p['mpgnn_operator_count'] == 1 and not p['mpgnn_role_embeddings']


@pytest.mark.parametrize('mode', ['FullExo', 'HistExo', 'NoExo'])
def test_modes_padding_static_permutation_and_batch_independence(monkeypatch, mode):
    monkeypatch.setattr(baseline, 'model', model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_multiseed_shell_plans_all_datasets(tmp_path):
    out = tmp_path/'plan'
    env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(out), DRY_RUN='1', JOBS='1')
    p = subprocess.run(['bash', 'scripts/run_temporal_joint_mpgnn_multiseed.sh', 'records', '--device', 'cuda:2'],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout+p.stderr
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['mpgnn_operator_count'] == 1 and not manifest['role_aware_mpgnn']
    assert manifest['jobs'] == 1 and manifest['device'] == 'cuda:2'
    configs = list(out.glob('seed_*/FullExo/*/config.yaml'))
    assert len(configs) == 12
    for path in configs:
        c = yaml.safe_load(path.read_text())
        assert c['model_config']['model_name'] == 'TemporalJointMPGNN'
        assert c['train_config']['batch_size'] == (192 if path.parent.name == 'ushcn' else 32)
        assert c['train_config']['random_seed'] == int(path.parents[2].name.split('_')[1])


def test_three_seeds_four_datasets_training(tmp_path):
    for dataset in ['activity', 'mimic', 'physionet', 'ushcn']:
        make_data(tmp_path/'data', dataset, n=5)
    out = tmp_path/'train'
    p = subprocess.run([sys.executable, 'scripts/run_temporal_joint_mpgnn_multiseed.py',
        '--output', str(out), '--data-root', str(tmp_path/'data'), '--device', 'cpu',
        '--epochs', '1', '--small-model', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=240)
    logs = '\n'.join(x.read_text()[-2000:] for x in out.glob('seed_*.log'))
    assert p.returncode == 0, p.stdout+p.stderr+logs
    assert all(r['complete'] for r in json.loads((out/'summary_mean_std.json').read_text()))
    metrics = list(out.glob('seed_*/FullExo/*/results/metrics.json'))
    assert len(metrics) == 12
    for path in metrics:
        protocol = json.loads(path.read_text())['protocol']
        assert protocol['graph_operator']['mpgnn_operator_count'] == 1
        assert protocol['graph_operator']['role_aware_mpgnn'] is False
        assert protocol['relation_scope'] == 'variable_temporal_attention_then_joint_all_variable_mean_mpgnn'
        assert (path.parent/'test_y_mask.npy').exists()

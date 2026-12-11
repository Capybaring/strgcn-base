"""Fusion-only attention ablation: dense math, initial parity and causal integration."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml
from models.STRGCN.AttentionAggregateMPGNN import AttentionAggregateMPGNN
from models.STRGCN.CausalGraphMPGNN import DirectedPrefixMPGNN
from models import TripleMPGNN
from test_decay_mpgnn import batch
import test_triple_mpgnn as baseline
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('backend', ['sdpa', 'reference'])
@pytest.mark.parametrize('recompute', [False, True])
def test_dense_nonuniform_attention_outputs_and_gradients(backend, recompute):
    torch.manual_seed(17)
    op = AttentionAggregateMPGNN(DirectedPrefixMPGNN(8, 0.), 8, backend, recompute).double()
    op.chunk_size = 2
    torch.nn.init.normal_(op.q.weight)
    dense = copy.deepcopy(op)
    y = torch.randn(2, 4, 8, dtype=torch.double, requires_grad=True)
    x = torch.randn(2, 5, 8, dtype=torch.double, requires_grad=True)
    yy, xx = y.detach().clone().requires_grad_(), x.detach().clone().requires_grad_()
    yt = torch.tensor([[0., .4, .6, .9], [0., .1, .5, 1.]], dtype=torch.double)
    xt = torch.tensor([[.2, .3, .6, .8, 1.], [.2, .3, .4, .7, .8]], dtype=torch.double)
    valid = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    history = torch.tensor([[1, 1, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    ty, tx = torch.randn_like(y), torch.randn_like(x)
    out = op(y, x, yt, xt, valid, history, ty, tx)
    source, receiver = dense.source_norm(xx+tx), dense.receiver_norm(yy+ty)
    messages = dense.message(source)
    legal = history[:, None] & (xt[:, None] <= yt[:, :, None])
    scores = dense.q(receiver) @ dense.k(source).transpose(-1, -2) / math.sqrt(8)
    # Explicit row loop avoids null slots and all-masked softmax in the oracle.
    summary = torch.stack([torch.stack([
        scores[b,i,legal[b,i]].softmax(-1) @ messages[b,legal[b,i]]
        if legal[b,i].any() else messages[b].sum(0)*0
        for i in range(4)]) for b in range(2)])
    expected = torch.where((valid & legal.any(-1))[..., None],
        yy+dense.update(torch.cat((receiver, summary), -1)), yy)
    torch.testing.assert_close(out, expected, atol=1e-11, rtol=1e-9)
    out.square().sum().backward(); expected.square().sum().backward()
    torch.testing.assert_close(y.grad, yy.grad, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(x.grad, xx.grad, atol=1e-10, rtol=1e-8)
    for (name,p), (other,q) in zip(op.named_parameters(), dense.named_parameters()):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-8, msg=name)


def attention_model(**kwargs):
    return baseline.model(fusion_aggregation='attention', **kwargs)


def test_initial_uniform_matches_mean_and_attention_can_learn():
    mean = baseline.model().double()
    attention = attention_model().double()
    for name, value in mean.state_dict().items():
        torch.testing.assert_close(value, attention.state_dict()[name], atol=0, rtol=0)
    data = {k: v.double() if v.is_floating_point() else v for k,v in batch().items()}
    torch.testing.assert_close(mean(**data), attention(**data), atol=1e-11, rtol=1e-9)
    optimizer = torch.optim.SGD(attention.parameters(), lr=.1)
    attention(**data)[:, 11].sum().backward()
    assert attention.fusion.q.weight.grad.abs().sum() > 0
    optimizer.step(); optimizer.zero_grad()
    attention(**data)[:, 11].sum().backward()
    assert attention.fusion.k.weight.grad.abs().sum() > 0
    assert attention.protocol()['fusion_aggregation'] == 'attention'
    with pytest.raises(ValueError, match='DCF'):
        attention_model(use_dcf_lag=True)


@pytest.mark.parametrize('depth', [1, 3])
def test_causal_directions(monkeypatch, depth):
    monkeypatch.setattr(baseline, 'model', attention_model_factory)
    baseline.test_feature_and_fusion_causality_future_x_visibility_and_role_isolation(depth)


def attention_model_factory(**kwargs):
    torch.manual_seed(47)
    return TripleMPGNN(num_vars=4, exogenous_var_indices=[0,2,3], hid_dim=8,
                      num_heads=2, dropout=0., fusion_aggregation='attention', **kwargs)


@pytest.mark.parametrize('mode', ['FullExo', 'HistExo', 'NoExo'])
def test_modes_and_gradient_isolation(monkeypatch, mode):
    monkeypatch.setattr(baseline, 'model', attention_model_factory)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


@pytest.mark.parametrize('dataset', ['activity', 'mimic', 'physionet', 'ushcn'])
def test_record_training(tmp_path, dataset):
    make_data(tmp_path/'data', dataset, n=5)
    out = tmp_path/'run'
    command = [sys.executable, 'scripts/run_triple_mpgnn.py', '--output', str(out),
        '--fusion-aggregation', 'attention', '--datasets', dataset, '--data-root', str(tmp_path/'data'),
        '--epochs', '1', '--small-model', '--batch-size', '1', '--max-samples-per-split', '1']
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    protocol = json.loads((out/'FullExo'/dataset/'results/metrics.json').read_text())['protocol']['graph_operator']
    assert protocol['fusion_aggregation'] == 'attention'
    assert not protocol['dcf_lag'] and not protocol['time_decay'] and not protocol['feature_attention']


def test_launcher_defaults(tmp_path):
    env = {k:v for k,v in os.environ.items() if k not in
           ('INPUT_MODE', 'LAG_DCF', 'TIME_DECAY', 'BATCH_SIZE', 'EPOCHS')}
    env.update(FUSION_AGGREGATION='attention', DRY_RUN='1', PYTHON=sys.executable, RUN_DIR=str(tmp_path/'plan'))
    result = subprocess.run(['bash','scripts/run_triple_mpgnn.sh','records','--device','cpu'],
                            env=env,cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    manifest = json.loads((tmp_path/'plan/manifest.json').read_text())
    assert manifest['fusion_aggregation'] == 'attention' and manifest['strict_prefix_causal']
    paths = list((tmp_path/'plan').glob('FullExo/*/config.yaml'))
    assert len(paths) == 4
    for path in paths:
        config = yaml.safe_load(path.read_text())
        assert config['model_config']['model_params']['fusion_aggregation'] == 'attention'
        assert config['train_config']['batch_size'] == (192 if path.parent.name=='ushcn' else 32)
        assert config['train_config']['trainer_params']['max_epoch_num'] == 50

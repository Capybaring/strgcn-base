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

from test_selected_joint_graph import model, batch
from test_tpatch_records import make_data
from models.STRGCN.TimeGapGraph import TimeGapGraphLayer

ROOT = Path(__file__).resolve().parents[1]


def staged(**kwargs):
    return model(staged_time_gap=True, n_layer=2, use_association=False,
        selection_top_k=None, use_variable_bias=False, memory_level='observation',
        decoder_association=False, **kwargs)


@pytest.mark.parametrize('stage', ['within', 'cross'])
def test_chunked_pair_mlp_matches_literal_concatenation_and_gradients(stage):
    torch.manual_seed(12)
    layer = TimeGapGraphLayer(8, 2, 0., 2, stage, chunk_size=2, edge_dim=3).double()
    h = torch.randn(6, 8, dtype=torch.double, requires_grad=True)
    times = torch.tensor([3., 0., 1., 3., 4., 0.], dtype=torch.double)
    roles = torch.tensor([0, 1, 2, 1, 0, 1])
    a = layer.norm_attention(h)
    messages = torch.zeros_like(h)
    active = torch.zeros(len(h), dtype=torch.bool)
    for src, dst in layer.groups(roles):
        for i in dst:
            js = src[times[src] <= times[i]]
            if not len(js):
                continue
            pairs = torch.cat((a[i].expand(len(js), -1), a[js],
                               (times[i]-times[js])[:, None]), -1)
            w = torch.cat((layer.edge_receiver.weight, layer.edge_source.weight,
                           layer.edge_gap.weight), -1)
            hidden = F.silu(F.linear(pairs, w, layer.edge_receiver.bias)).reshape(len(js), 2, 3)
            score = (hidden * layer.edge_score).sum(-1)
            weights = score.softmax(0)
            v = layer.value(a[js]).reshape(len(js), 2, 4)
            messages[i] = (weights[..., None] * v).sum(0).flatten()
            active[i] = True
    u = h + layer.out_proj(messages)
    expected = u + layer.ffn(layer.norm_ffn(u))
    expected = torch.where(active[:, None], expected, h)
    actual = layer(h, times, roles)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)
    ga, = torch.autograd.grad(actual.square().sum(), h, retain_graph=True)
    ge, = torch.autograd.grad(expected.square().sum(), h)
    torch.testing.assert_close(ga, ge, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize('mode', ['pair_mlp', 'dot_linear'])
def test_graph_role_direction_and_time_causality(mode):
    m = staged(edge_score_mode=mode).double().eval()
    ids = torch.tensor([[0, 1, 0, 3, 4, 3]])
    times = torch.tensor([[0., 1., 4., 0., 1., 3.]], dtype=torch.double)
    roles = torch.tensor([[0, 0, 2, 1, 1, 1]])
    values = torch.randn(1, 6, dtype=torch.double, requires_grad=True)
    out = m.encode_observations(values, times, ids, roles)
    gx, = torch.autograd.grad(out[0, 1].square().sum(), values, retain_graph=True)
    assert (gx[0, 3:] == 0).all()  # No Y -> X at either stage.
    assert gx[0, 2] == 0 and gx[0, 0].abs() > 0
    gy, = torch.autograd.grad(out[0, 4].square().sum(), values)
    assert gy[0, 2] == 0 and gy[0, 5] == 0
    assert gy[0, 0].abs() > 0 and gy[0, 3].abs() > 0
    assert m.association is None and not any('adj_U' in n for n, _ in m.named_parameters())


@pytest.mark.parametrize('revin', [False, True])
@pytest.mark.parametrize('mode', ['pair_mlp', 'dot_linear'])
def test_full_forecast_label_isolation_empty_and_no_x_identity(revin, mode):
    m = staged(use_revin=revin, edge_score_mode=mode).eval()
    x = batch()
    values = x['batch_value'].clone().requires_grad_()
    p = m(**dict(x, batch_value=values)); p.square().sum().backward()
    assert torch.isfinite(p).all() and (values.grad[:, 8:] == 0).all()
    assert (values.grad[:, 5:8].abs() > 0).all()
    y = {k: v.clone() for k, v in x.items()}; y['batch_value'][:, 8:] = float('nan')
    torch.testing.assert_close(p, m(**y))
    for omitted in ([0, 1, 2, 5, 6, 7], list(range(8))):
        y = {k: v.clone() for k, v in x.items()}; y['batch_pad_mask'][:, omitted] = 0
        assert m(**y).isfinite().all()
    layer = m.layers[1]
    h = torch.randn(3, 8)
    torch.testing.assert_close(layer(h, torch.arange(3.), torch.ones(3).long()), h, atol=0, rtol=0)


def test_launcher_and_eight_smoke_runs(tmp_path):
    for ds in ('activity', 'mimic', 'physionet', 'ushcn'):
        make_data(tmp_path, ds)
    output = tmp_path / 'run'
    run = subprocess.run([sys.executable, 'scripts/run_joint_graph_transformer.py',
        '--staged-time-gap', '--edge-score-mode', 'dot_linear', '--output', str(output), '--data-root', str(tmp_path),
        '--datasets', 'activity', 'mimic', 'physionet', 'ushcn', '--compare-exogenous',
        '--epochs', '1', '--batch-size', '1', '--small-model', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    logs='\n'.join(p.read_text()[-1500:] for p in output.glob('*/*/run.log'))
    assert run.returncode == 0, run.stdout+run.stderr+logs
    rows = json.loads((output/'summary.json').read_text())
    assert len(rows)==8
    for r in rows:
        assert r['exit_code']==0 and np.isfinite(r['mse']) and np.isfinite(r['mae'])
        assert r['staged_time_gap'] and r['layers']==2 and not r['use_variable_bias']
        assert r['edge_score_mode']=='dot_linear'
        p=json.loads((output/r['input_mode']/r['dataset']/'results/evaluation_protocol.json').read_text())
        assert not p['graph_operator']['encoder_x_reads_y']
        assert p['graph_operator']['encoder_layers']==2
    plan = tmp_path/'launcher'
    r = subprocess.run(['bash', 'scripts/run_time_gap_graph.sh', 'records', '--device', 'cuda:2'],
        cwd=ROOT, env=dict(os.environ, PYTHON=sys.executable, DRY_RUN='1', INPUT_MODE='FullExo',
                           RUN_DIR=str(plan), USE_REVIN='0', EDGE_SCORE_MODE='dot_linear'), capture_output=True, text=True)
    assert r.returncode==0, r.stdout+r.stderr
    for path in plan.glob('*/config.yaml'):
        p=yaml.safe_load(path.read_text())['model_config']['model_params']
        assert p['staged_time_gap'] and p['n_layer']==2 and p['include_future_x']
        assert not p['use_variable_bias'] and p['selection_top_k'] is None
        assert p['edge_score_mode']=='dot_linear'


@pytest.mark.parametrize('stage', ['within', 'cross'])
@pytest.mark.parametrize('slope', [0., .7])
def test_dot_linear_scores_match_dense_qkv_and_gap_gradients(stage, slope):
    torch.manual_seed(21)
    layer = TimeGapGraphLayer(8, 2, 0., 2, stage, chunk_size=2,
                             score_mode='dot_linear').double()
    assert layer.gap_bias.bias is None
    torch.testing.assert_close(layer.gap_bias.weight, torch.zeros_like(layer.gap_bias.weight))
    with torch.no_grad():
        layer.gap_bias.weight.copy_(torch.tensor([[slope], [-slope]]))
    h = torch.randn(5, 8, dtype=torch.double, requires_grad=True)
    t = torch.tensor([0., 1., 3., 2., 3.], dtype=torch.double)
    roles = torch.tensor([0, 0, 2, 1, 1])
    a=layer.norm_attention(h)
    q=layer.query(a).reshape(5, 2, 4)
    k=layer.key(a).reshape(5, 2, 4)
    v=layer.value(a).reshape(5, 2, 4)
    gap=t[:,None]-t[None,:]
    scores=torch.einsum('ihd,jhd->hij', q, k)/2
    scores=scores+layer.gap_bias(gap[...,None]).permute(2,0,1)
    x=(roles==0)|(roles==2)
    role_allowed=(x[:,None]==x[None,:]) if stage=='within' else (~x[:,None]&x[None,:])
    allowed=role_allowed & (gap>=0)
    active=allowed.any(-1)
    score=scores.masked_fill(~allowed[None],-torch.inf)
    score=torch.where(active[None,:,None],score,0)
    weights=torch.where(allowed[None],score.softmax(-1),0)
    message=torch.einsum('hij,jhd->ihd',weights,v).reshape(5,8)
    u=h+layer.out_proj(message)
    expected=torch.where(active[:,None],u+layer.ffn(layer.norm_ffn(u)),h)
    actual=layer(h,t,roles)
    torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-8)
    params=(h,layer.gap_bias.weight,layer.query.weight,layer.key.weight,layer.value.weight)
    ga=torch.autograd.grad(actual.square().sum(),params,retain_graph=True)
    ge=torch.autograd.grad(expected.square().sum(),params)
    for g,e in zip(ga,ge):
        torch.testing.assert_close(g,e,atol=1e-9,rtol=1e-7)
    assert ga[1].abs().sum()>0

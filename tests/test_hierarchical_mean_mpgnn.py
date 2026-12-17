"""Variable-first gates and exact two arithmetic means, not gate-normalized attention."""
import copy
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
from models.STRGCN.TemporalAttentionMPGNN import LateVariablePrefixMPGNN
from models.STRGCN.LateVariableHierarchicalMeanMPGNN import LateVariableHierarchicalMeanMPGNN
from models.STRGCN.TimeGapGraph import FixedSineTime
from test_mimic_12h36h_exogenous import make_mimic
from test_decay_mpgnn import batch
import test_triple_mpgnn as baseline

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    torch.manual_seed(13)
    xi = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 1, 2, 3]])
    yi = torch.tensor([[1, 2, 1, 0], [1, 2, 2, 0]])
    e = torch.randn(4, 8, dtype=torch.double)
    x = torch.cat((torch.randn(2, 5, 8, dtype=torch.double), e[xi]), -1).requires_grad_()
    y = torch.cat((torch.randn(2, 4, 8, dtype=torch.double), e[yi]), -1).requires_grad_()
    xt = torch.tensor([[.2,.2,.6,.8,float('inf')], [.1,.3,.5,.8,float('inf')]], dtype=torch.double)
    yt = torch.tensor([[.1,.2,.9,0.], [.1,.4,.9,0.]], dtype=torch.double)
    yv = torch.tensor([[1,1,1,0],[1,1,1,0]], dtype=torch.bool)
    xv = torch.tensor([[1,1,1,1,0],[0,0,0,0,0]], dtype=torch.bool)
    return y,x,yt,xt,yv,xv,torch.randn(2,4,8,dtype=torch.double),torch.randn(2,5,8,dtype=torch.double),yi,xi


@pytest.mark.parametrize('recompute', [False, True])
def test_dense_variable_then_node_formula_and_all_gradients(recompute):
    torch.manual_seed(7)
    op = LateVariableHierarchicalMeanMPGNN(LateVariablePrefixMPGNN(8, 0.), 8, 4,
        chunk_size=2, score_budget=28, checkpoint_aggregation=recompute).double()
    for p in (op.node_q.weight, op.variable_q.weight, op.gap_weight):
        torch.nn.init.normal_(p, std=.3)
    ref = copy.deepcopy(op)
    a = inputs()
    b = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in a)
    actual = op(*a)
    y,x,yt,xt,yv,xv,ty,tx,yi,xi = b
    r, s = ref.receiver_norm(y+F.pad(ty,(0,8))), ref.source_norm(x+F.pad(tx,(0,8)))
    messages = ref.message(s)
    legal = xv[:,None,:] & (xt[:,None,:] <= yt[:,:,None])
    gap = yt[:,:,None]-torch.where(xv,xt,0.)[:,None,:]
    phi = FixedSineTime(8).double()
    node = torch.sigmoid(ref.node_q(r) @ ref.node_k(s).transpose(-1,-2)/8**.5
        + (phi(gap)*ref.gap_weight).sum(-1)+ref.node_bias)
    total = y.new_zeros(2,4,8)
    variables = y.new_zeros(2,4,1)
    for v in range(4):
        selected = legal & (xi[:,None,:] == v)
        n = selected.sum(-1,keepdim=True)
        # One shared key per source variable, independently of its observation count.
        copies = ((xi == v) & xv).to(x.dtype)
        key = (ref.variable_k(x[...,8:])*copies[...,None]).sum(1)/copies.sum(1).clamp_min(1)[...,None]
        gate = torch.sigmoid((ref.variable_q(y[...,8:])*key[:,None,:]).sum(-1)/8**.5+ref.variable_bias)
        z = (node*selected) @ messages / n.clamp_min(1)
        total = total+gate[...,None]*z
        variables = variables+(n>0)
    summary = total/variables.clamp_min(1)
    base = ref.residual(y)
    expected = torch.where((yv & legal.any(-1))[...,None],
        base+ref.update(torch.cat((r,summary),-1)),base)
    torch.testing.assert_close(actual,expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(a[0].grad,b[0].grad)
    torch.testing.assert_close(a[1].grad,b[1].grad)
    for (name,p),(_,q) in zip(op.named_parameters(),ref.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,msg=name)


def test_variable_balance_duplicate_invariance_and_gates_can_suppress_all_sources():
    op = LateVariableHierarchicalMeanMPGNN(LateVariablePrefixMPGNN(8,0.),8,4).double()
    def aggregate(values, ids):
        n = len(values)
        q = torch.zeros(1,1,8,dtype=torch.double)
        k = torch.zeros(1,n,8,dtype=torch.double)
        messages = torch.tensor(values,dtype=torch.double)[None,:,None].expand(1,n,8)
        vk = torch.zeros(1,4,8,dtype=torch.double)
        return op._aggregate(q,k,messages,q,vk,torch.ones(1,1,dtype=torch.double),
            torch.zeros(1,n,dtype=torch.double),torch.ones(1,n,dtype=torch.bool),torch.tensor([ids]))
    actual = aggregate([2.,2.,2.,10.],[0,0,0,1])
    torch.testing.assert_close(actual,torch.full_like(actual,1.5))  # .5*.5 * mean(2,10)
    torch.testing.assert_close(actual,aggregate([2.,10.],[0,1]))
    torch.testing.assert_close(actual,aggregate([2.,10.,10.,10.],[0,1,1,1]))
    with torch.no_grad():
        op.variable_bias.fill_(-80)
    assert aggregate([2.,10.],[0,1]).abs().max() < 1e-30
    with torch.no_grad():
        op.variable_bias.zero_()
        op.node_bias.fill_(-80)
    assert aggregate([2.,10.],[0,1]).abs().max() < 1e-30


def test_node_extraction_responds_to_receiver_state_and_elapsed_time():
    op = LateVariableHierarchicalMeanMPGNN(LateVariablePrefixMPGNN(8,0.),8,2).double()
    k = torch.ones(1,2,8,dtype=torch.double)
    m = k.clone()
    zeros = torch.zeros_like(k)
    qt = torch.ones(1,1,dtype=torch.double)
    st = torch.tensor([[0.,.2]],dtype=torch.double)
    valid, ids = torch.ones(1,2,dtype=torch.bool),torch.tensor([[0,1]])
    q = torch.zeros(1,1,8,dtype=torch.double)
    a = op._aggregate(q,k,m,q,zeros,qt,st,valid,ids)
    b = op._aggregate(q+1,k,m,q,zeros,qt,st,valid,ids)
    assert not torch.allclose(a,b)
    with torch.no_grad():
        op.gap_weight[0] = 2.
    c = op._aggregate(q,k,m,q,zeros,qt,st,valid,ids)
    d = op._aggregate(q,k,m,q,zeros,qt+1.,st,valid,ids)
    assert not torch.allclose(c,d)
    fixed = torch.ones_like(valid)
    a = op._aggregate(q,k,m,q,zeros,qt,st,valid,ids,fixed)
    b = op._aggregate(q,k,m,q,zeros,qt+1.,st,valid,ids,fixed)
    torch.testing.assert_close(a,b)  # Static conditions have no source-age score.


def test_checkpoint_does_not_save_pairwise_gates_or_counts():
    op = LateVariableHierarchicalMeanMPGNN(LateVariablePrefixMPGNN(8,0.),8,4,
        chunk_size=2,score_budget=28).double().train()
    shapes = []
    def save(t):
        shapes.append(tuple(t.shape))
        return t
    with torch.autograd.graph.saved_tensors_hooks(save,lambda t:t):
        out = op(*inputs())
    assert (2,2,4) not in shapes and (2,2,3) not in shapes
    out.square().sum().backward()


def model(**kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,
        num_heads=2,dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean',**kwargs)


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_three_branch_static_padding_permutation_and_future_label_isolation(monkeypatch,mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_future_x_does_not_enter_historical_fusion():
    m = model().eval()
    assert sum(isinstance(op,LateVariableHierarchicalMeanMPGNN) for op in m.modules()) == 3
    capture = []
    hook = m.fusion.register_forward_hook(lambda mod,args,out:capture.append(out.detach().clone()))
    before = m(**batch())
    changed = batch()
    changed['batch_value'][0,10] += 100
    after = m(**changed)
    hook.remove()
    torch.testing.assert_close(capture[0],capture[1])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])


def test_shell_three_configs_and_three_seed_micro_training(tmp_path):
    plan = tmp_path/'plan'
    env = dict(os.environ,PYTHON=sys.executable,RUN_DIR=str(plan),DRY_RUN='1',EPOCHS='50',
        FUSION_AGGREGATION='attention',INPUT_MODE='NoExo')
    result = subprocess.run(['bash','scripts/run_mimic_12h36h_hierarchical_mean.sh','--device','cuda:2'],
        cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode == 0,result.stdout+result.stderr
    paths = list(plan.glob('seed_*/*/*/config.yaml'))
    assert len(paths) == 3
    manifest = json.loads((plan/'manifest.json').read_text())
    assert manifest['hierarchical_mean_mpgnn_count'] == 3 and manifest['attention_mpgnn_count'] == 0
    for path in paths:
        c = yaml.safe_load(path.read_text())
        p = c['model_config']['model_params']
        assert p['within_aggregation'] == p['fusion_aggregation'] == 'hierarchical_mean'
        assert c['data_config']['dataset_params']['use_exogenous']
        assert c['train_config']['batch_size'] == 32
    make_mimic(tmp_path/'data')
    out = tmp_path/'train'
    result = subprocess.run([sys.executable,'scripts/run_mimic_12h36h_hierarchical_mean.py',
        '--data-root',str(tmp_path/'data'),'--output',str(out),'--device','cpu',
        '--epochs','1','--small-model','--max-samples-per-split','1',
        '--chunk-size','16','--score-budget','8192'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs = '\n'.join(p.read_text()[-1800:] for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode == 0,result.stdout+result.stderr+logs
    summary = json.loads((out/'summary_mean_std.json').read_text())[0]
    assert summary['complete'] and summary['completed_seeds'] == [2025,2026,2027]
    assert summary['fusion_aggregation'] == 'hierarchical_mean'
    for path in out.glob('seed_*/*/*/results/metrics.json'):
        p = json.loads(path.read_text())['protocol']
        assert p['tpatch']['history'] == 12 and p['tpatch']['forecast'] == 36
        assert p['graph_operator']['hierarchical_mean_mpgnn_count'] == 3
        assert p['graph_operator']['attention_mpgnn_count'] == 0
        assert p['relation_scope'] == 'variable_temporal_attention_then_triple_hierarchical_gated_mean_mpgnn'


def test_full_and_noexo_six_runs_have_paired_targets_and_separate_summaries(tmp_path):
    make_mimic(tmp_path/'data')
    out = tmp_path/'compare'
    result = subprocess.run([sys.executable,'scripts/run_mimic_12h36h_hierarchical_mean.py',
        '--data-root',str(tmp_path/'data'),'--output',str(out),'--device','cpu',
        '--compare-exogenous','--epochs','1','--small-model','--max-samples-per-split','1',
        '--chunk-size','16','--score-budget','8192'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs = '\n'.join(p.read_text()[-1800:] for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode == 0,result.stdout+result.stderr+logs
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['total_runs'] == 6 and manifest['input_modes'] == ['FullExo','NoExo']
    summaries = json.loads((out/'summary_mean_std.json').read_text())
    assert len(summaries) == 2
    assert {r['input_mode'] for r in summaries} == {'FullExo','NoExo'}
    assert all(r['complete'] and r['completed_seeds'] == [2025,2026,2027] for r in summaries)
    assert all(r['mse_std'] is not None and np.isfinite(r['mse_mean']) for r in summaries)
    for seed in (2025,2026,2027):
        base = out/f'seed_{seed}'
        full = json.loads((base/'FullExo/mimic/results/metrics.json').read_text())
        noexo = json.loads((base/'NoExo/mimic/results/metrics.json').read_text())
        assert full['protocol']['use_exogenous'] and not noexo['protocol']['use_exogenous']
        assert noexo['protocol']['known_future_exogenous_var_ids'] == []
        assert full['protocol']['target_ids'] == noexo['protocol']['target_ids']
        assert full['test']['observed_count_by_target'] == noexo['test']['observed_count_by_target']
        with np.load(base/'FullExo/mimic/checkpoints/record_splits.npz') as a, np.load(base/'NoExo/mimic/checkpoints/record_splits.npz') as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key])

"""Compare optimized operators with their original mathematical execution."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import pytest
import yaml
from torch.nn import functional as F
from models.STRGCN.DecayMPGNN import (
    DecayMemory, DecayMessagePassing, NeuralRelationMatrix, PairFeatureTable,
)


def memory_reference(m, h, times, ids, static, types):
    result = h.clone()
    for variable in torch.unique(ids[~static]):
        nodes = torch.where((ids == variable) & ~static)[0]
        nodes = nodes[times[nodes].argsort(stable=True)]
        state, last = h.new_zeros(h.shape[-1]), times[nodes[0]]
        for time in torch.unique_consecutive(times[nodes]):
            same = nodes[times[nodes] == time]
            state = m.cell((h[same] + types[same]).mean(0),
                           state * torch.exp(-F.softplus(m.rate) * (time-last)))
            result = result.index_copy(0, same, h[same] + state)
            last = time
    return result


def message_reference(m, h, times, ids, roles, static, types):
    a, out = m.norm(h+types), h.clone()
    exo = (roles == 0) | (roles == 2)
    for role in (False, True):
        src = torch.where(exo == role)[0]
        dst = torch.where((exo == role) & ~static)[0]
        if not len(src):
            continue
        for nodes in dst.split(m.chunk_size):
            gap = times[nodes, None]-times[src][None]
            relation = (ids[nodes, None] != ids[src][None]).long()
            legal = gap >= 0
            decay = torch.exp(-F.softplus(m.rate[relation])*gap.clamp_min(0)[...,None])
            decay = torch.where(static[src][None,:,None],1.,decay)
            content = F.silu(m.source(a[src])[None]+m.receiver(a[nodes])[:,None]+m.relation(relation))
            message = (content*decay*legal[...,None]).sum(1)/legal.sum(1).clamp_min(1)[:,None]
            updated = m.update(message,h[nodes])
            out = out.index_copy(0,nodes,h[nodes]+m.dropout(updated-h[nodes]))
    return out


def relation_reference(m, values, times, ids, roles, static, identity):
    xs = torch.where((roles == 0)&~static)[0]
    ys = torch.where((roles == 1)&~static)[0]
    tables = {}
    for a in torch.unique(ids[xs]):
        xi = xs[ids[xs] == a]
        for b in torch.unique(ids[ys]):
            yi = ys[ids[ys] == b]
            yi = yi[times[yi].argsort(stable=True)]
            gap = times[yi,None]-times[xi][None]
            shape = gap.shape
            pair = torch.cat((values[xi][None,:,None].expand(*shape,1),
                values[yi][:,None,None].expand(*shape,1),m.delta_time(gap.clamp_min(0)),
                identity[a].expand(*shape,-1),identity[b].expand(*shape,-1)),-1)
            sums = (m.pair_encoder(pair)*(gap>=0)[...,None]).sum(1)
            tables[(int(a),int(b))] = PairFeatureTable(times[yi],sums.cumsum(0),(gap>=0).sum(1).cumsum(0))
    return tables


def assert_gradients(a, b):
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name == other
        assert (p.grad is None) == (q.grad is None),name
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=1e-9,rtol=1e-7,msg=name)


@pytest.mark.parametrize('kind',['memory','message'])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_operator_outputs_and_gradients_with_ragged_ties_static_and_permutation(kind,checkpoint):
    torch.manual_seed(4)
    cls = DecayMemory(8) if kind == 'memory' else DecayMessagePassing(8,0.,2,checkpoint)
    a = cls.double(); b = copy.deepcopy(a)
    # Unsorted input; duplicates, unequal sequence lengths, static X, late X.
    ids = torch.tensor([0,1,2,0,1,0,3,1,2,0,3])
    times = torch.tensor([.7,.2,0.,.1,.2,.7,.9,.8,0.,.4,.3],dtype=torch.float64)
    roles = torch.where((ids==0)|(ids==2),0,1)
    static = ids==2
    types = torch.randn(11,8,dtype=torch.float64,requires_grad=True)
    tt = types.detach().clone().requires_grad_()
    h = torch.randn(11,8,dtype=torch.float64,requires_grad=True)
    hh = h.detach().clone().requires_grad_()
    if kind == 'memory':
        actual = a(h,times,ids,static,types)
        expected = memory_reference(b,hh,times,ids,static,tt)
    else:
        actual = a(h,times,ids,roles,static,types)
        expected = message_reference(b,hh,times,ids,roles,static,tt)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    weight = torch.randn_like(actual)
    (actual*weight).sum().backward(); (expected*weight).sum().backward()
    torch.testing.assert_close(h.grad,hh.grad,atol=1e-10,rtol=1e-8)
    torch.testing.assert_close(types.grad,tt.grad,atol=1e-10,rtol=1e-8)
    assert_gradients(a,b)


def test_shell_performance_controls_reach_generated_configuration(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path/'plan'
    env = dict(os.environ, PYTHON=sys.executable, DRY_RUN='1', RUN_DIR=str(out),
               PROFILE_STEPS='5', CHECKPOINT_MESSAGES='0')
    result = subprocess.run(['bash','scripts/run_decay_mpgnn.sh','activity','--device','cuda:2'],
                            cwd=root,env=env,capture_output=True,text=True)
    assert result.returncode == 0,result.stdout+result.stderr
    cfg = yaml.safe_load((out/'FullExo/activity/config.yaml').read_text())
    assert cfg['train_config']['trainer_params']['profile_steps'] == 5
    assert cfg['model_config']['model_params']['checkpoint_messages'] is False
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['execution_version'] == 'batched_memory_blocked_relations_v1'


@pytest.mark.parametrize('checkpoint',[False,True])
def test_blocked_relation_and_vectorized_lookup_match_original_gradients(checkpoint):
    torch.manual_seed(8)
    a = NeuralRelationMatrix(8,2,2,checkpoint).double()
    b = copy.deepcopy(a)
    ids = torch.tensor([0,1,2,3,0,1,2,3,4,1])
    roles = torch.tensor([0,1,0,1,0,1,0,1,0,1])
    static = ids == 4
    times = torch.tensor([.8,.1,.2,.3,.1,.5,.7,.3,0.,.9],dtype=torch.float64,requires_grad=True)
    values = torch.randn(10,dtype=torch.float64,requires_grad=True)
    identity = torch.randn(5,8,dtype=torch.float64,requires_grad=True)
    t,v,e = [x.detach().clone().requires_grad_() for x in (times,values,identity)]
    tables = a.build(values,times,ids,roles,static,identity)
    reference = relation_reference(b,v,t,ids,roles,static,e)
    cutoffs = times.new_tensor([-.1,.15,.3,.6,1.])
    xx,yy = torch.tensor([0,2,4]),torch.tensor([1,3,5])
    actual,support = a.log_matrix(tables,cutoffs,xx,yy)
    rows=[]
    for y in yy.tolist():
        cols=[]
        for x in xx.tolist():
            table = reference.get((x,y))
            score = b.evaluate(table,cutoffs)[0].T if table is not None else actual.new_zeros(len(cutoffs),2)
            cols.append(score)
        rows.append(torch.stack(cols,-1))
    expected = torch.stack(rows,-2)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    assert not support[:,:,2].any()
    actual.square().sum().backward(); expected.square().sum().backward()
    for x,y in ((times,t),(values,v),(identity,e)):
        torch.testing.assert_close(x.grad,y.grad,atol=1e-10,rtol=1e-8)
    assert_gradients(a,b)

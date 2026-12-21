"""Restored attention, fusion-only relation prior, exact initialization and CLI."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
import yaml

from models import TemporalTripleMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention
from test_decay_mpgnn import batch
from test_mimic_12h36h_exogenous import make_mimic
import test_triple_mpgnn as baseline

ROOT=Path(__file__).resolve().parents[1]


def example():
    q=torch.randn(2,3,8,dtype=torch.double,requires_grad=True)
    memory=torch.randn(2,4,8,dtype=torch.double,requires_grad=True)
    qt=torch.tensor([[.1,.8,.9],[.2,.9,1.]],dtype=torch.double)
    mt=torch.tensor([[0.,.3,.7,0.],[.4,.5,.8,0.]],dtype=torch.double)
    qv=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    mv=torch.tensor([[1,1,1,0],[1,1,1,0]],dtype=torch.bool)
    ty,tx=torch.randn_like(q),torch.randn_like(memory)
    static=torch.tensor([[0,0,0,0],[0,1,0,0]],dtype=torch.bool)
    yids=torch.tensor([[1,4,1],[4,1,4]])
    xids=torch.tensor([[0,0,2,0],[2,3,2,0]])
    return q,memory,qt,mt,qv,mv,ty,tx,static,yids,xids


@pytest.mark.parametrize('backend',['reference','sdpa'])
@pytest.mark.parametrize('recompute',[False,True])
def test_dense_original_softmax_with_shared_relation_prior_and_all_gradients(backend,recompute):
    torch.manual_seed(14)
    op=CausalGraphAttention(8,2,0.,1,64,backend=backend,checkpoint_attention=recompute).double()
    ref=copy.deepcopy(op)
    identity=nn.Embedding(5,8).double();rid=copy.deepcopy(identity)
    varq=nn.Linear(8,8,bias=False).double();rq=copy.deepcopy(varq)
    vark=nn.Linear(8,8,bias=False).double();rk=copy.deepcopy(vark)
    bias=nn.Parameter(torch.tensor(.2,dtype=torch.double));rb=nn.Parameter(bias.detach().clone())
    a=example();b=tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in a)
    context=(varq(identity(a[-2])),vark(identity.weight),bias,a[-1])
    got=op(*a[:-2],relation=context)
    q,mem,qt,mt,qv,mv,ty,tx,static,yids,xids=b
    Q=ref.split(ref.q(ref.norm(q+ty)));K=ref.split(ref.k(ref.norm(mem+tx)));V=ref.split(ref.v(ref.norm(mem+tx)))
    outputs=[]
    for batch_id in range(2):
        rows=[]
        for i in range(3):
            legal=mv[batch_id] & (mt[batch_id]<=qt[batch_id,i])
            if not qv[batch_id,i] or not legal.any():rows.append(q[batch_id,i]);continue
            heads=[]
            for h in range(2):
                mass=[];values=[]
                for j in torch.where(legal)[0]:
                    relation_score=(rq(rid(yids[batch_id,i]))*rk(rid(xids[batch_id,j]))).sum()/math.sqrt(8)+rb
                    weight=2*relation_score.sigmoid()*((Q[batch_id,h,i]*K[batch_id,h,j]).sum()/2.).exp()
                    mass.append(weight);values.append(V[batch_id,h,j])
                mass=torch.stack(mass)
                heads.append((mass[:,None]*torch.stack(values)).sum(0)/(1+mass.sum()))
            msg=torch.cat(heads)
            updated=q[batch_id,i]+ref.out(msg)
            rows.append(updated+ref.ffn(ref.ffn_norm(updated)))
        outputs.append(torch.stack(rows))
    expected=torch.stack(outputs)
    torch.testing.assert_close(got,expected,atol=1e-10,rtol=1e-9)
    got.square().sum().backward();expected.square().sum().backward()
    for aa,bb in zip(a[:2],b[:2]):torch.testing.assert_close(aa.grad,bb.grad,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(bias.grad,rb.grad,atol=1e-9,rtol=1e-8)
    for am,bm in ((op,ref),(identity,rid),(varq,rq),(vark,rk)):
        for (name,p),(other,p2) in zip(am.named_parameters(),bm.named_parameters()):
            assert name==other
            if p.grad is None:assert p2.grad is None
            else:torch.testing.assert_close(p.grad,p2.grad,atol=1e-9,rtol=1e-8,msg=name)


def model(query_aggregation='relation_attention',**kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,
        num_heads=2,dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean',
        query_aggregation=query_aggregation,**kwargs)


def test_original_attention_initialization_same_states_no_new_parameters_and_no_y_reuse():
    m=model().eval();old=model('node_attention').eval()
    assert type(m.query_y) is type(m.query_x) is CausalGraphAttention
    assert set(m.state_dict())==set(old.state_dict())
    for name,p in m.state_dict().items():torch.testing.assert_close(p,old.state_dict()[name],rtol=0,atol=0)
    torch.testing.assert_close(m(**batch()),old(**batch()),atol=1e-7,rtol=1e-6)
    seen=[]
    handles=[m.query_y.register_forward_pre_hook(lambda mod,args,kw:seen.append(('y',kw)),with_kwargs=True),
             m.query_x.register_forward_pre_hook(lambda mod,args,kw:seen.append(('x',kw)),with_kwargs=True)]
    m(**batch())
    for h in handles:h.remove()
    assert 'relation' not in seen[0][1]
    assert seen[1][1]['relation'][2] is m.fusion.variable_bias
    assert not hasattr(m,'auxiliary_loss')
    assert m.protocol()['query_extra_parameters']==0 and m.protocol()['query_y_unchanged']


def test_only_external_query_changes_when_fusion_relation_is_nonuniform():
    m=model().eval()
    with torch.no_grad():torch.nn.init.normal_(m.fusion.variable_q.weight,std=.4)
    old=copy.deepcopy(m);old.query_aggregation='node_attention'
    captures=[[],[]];handles=[]
    for k,net in enumerate((m,old)):
        for name in ('within_x','within_y','fusion','query_y'):
            handles.append(getattr(net,name).register_forward_hook(
                lambda mod,args,out,index=k:captures[index].append(out.detach())))
    a,b=m(**batch()),old(**batch())
    for h in handles:h.remove()
    assert len(captures[0])==len(captures[1])==4
    for aa,bb in zip(*captures):torch.testing.assert_close(aa,bb,atol=0,rtol=0)
    assert not torch.allclose(a,b)


def test_query_x_trains_the_existing_fusion_relation_and_query_y_does_not_use_yy_relation():
    m=model()
    hook=m.fusion.register_forward_hook(lambda mod,args,out:out*0)
    m(**batch()).square().sum().backward()
    assert m.fusion.variable_q.weight.grad.abs().sum()>0
    hook.remove()
    m.zero_grad()
    data=example();args=data[:-2]
    # Independent input states disconnect all graph paths. Only query-Y is tested.
    m=m.double()
    out=m.decode_query('y',*args,data[-2],data[-1])
    out.square().sum().backward()
    assert m.within_y.variable_q.weight.grad is None
    assert m.fusion.variable_q.weight.grad is None
    assert m.query_y.q.weight.grad.abs().sum()>0


def test_noexo_exactly_matches_original_query_model_even_after_relation_changes():
    m=model().eval()
    with torch.no_grad():
        torch.nn.init.normal_(m.fusion.variable_q.weight,std=.6)
        m.fusion.variable_bias.fill_(-.8)
    old=copy.deepcopy(m);old.query_aggregation='node_attention'
    data=batch();data['batch_pad_mask'][torch.isin(data['batch_node_type'],torch.tensor([0,2]))]=0
    torch.testing.assert_close(m(**data),old(**data),atol=0,rtol=0)
    m(**data).square().sum().backward();old(**data).square().sum().backward()
    for (name,p),(other,p2) in zip(m.named_parameters(),old.named_parameters()):
        assert name==other
        if p.grad is None:assert p2.grad is None
        else:torch.testing.assert_close(p.grad,p2.grad,atol=0,rtol=0,msg=name)


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_padding_static_permutation_labels_gradients_and_batch_independence(monkeypatch,mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_future_x_visibility_and_future_y_value_isolation():
    m=model().eval()
    with torch.no_grad():torch.nn.init.normal_(m.fusion.variable_q.weight,std=.4)
    before=m(**batch());changed=batch();changed['batch_value'][0,10]+=100
    after=m(**changed)
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    changed=batch();changed['batch_value'][changed['batch_pred_mask'].bool()]=float('nan')
    torch.testing.assert_close(before,m(**changed))


def test_stable_tiny_prior_and_empty_sources_preserve_original_fallback():
    m=model().double().eval()
    with torch.no_grad():m.fusion.variable_bias.fill_(-1000.)
    data=example();args=data[:-2]
    old=copy.deepcopy(m);old.query_aggregation='node_attention'
    q,mem,qt,mt,qv,mv,ty,tx,static,yids,xids=data
    yids=torch.ones_like(yids)
    out=m.decode_query('x',*args,yids,xids)
    assert torch.isfinite(out).all()
    # Legal sources remain: the original residual/FFN still runs with a null message.
    updated=q+m.query_x.ffn(m.query_x.ffn_norm(q))
    active=qv & (mv[:,None,:] & (mt[:,None,:]<=qt[:,:,None])).any(-1)
    torch.testing.assert_close(out,torch.where(active[...,None],updated,q))
    mv=torch.zeros_like(mv)
    out=m.decode_query('x',q,mem,qt,mt,qv,mv,ty,tx,static,yids,xids)
    torch.testing.assert_close(out,q,atol=0,rtol=0)


@pytest.mark.parametrize('entry',['relation_attention','hierarchical_query'])
def test_new_and_compatibility_entry_plan_five_paired_seeds(tmp_path,entry):
    out=tmp_path/entry
    result=subprocess.run(['bash',f'scripts/run_mimic_24h24h_{entry}.sh','--device','cuda:0'],
        cwd=ROOT,env={**os.environ,'PYTHON':sys.executable,'RUN_DIR':str(out),'DRY_RUN':'1'},
        capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['seeds']==[2024,2025,2026,2027,2028] and manifest['total_runs']==10
    assert manifest['query_aggregation']=='relation_attention' and manifest['query_y_unchanged']
    assert not manifest['query_extra_loss'] and manifest['query_null_source']
    configs=list(out.glob('seed_*/*/mimic/config.yaml'));assert len(configs)==10
    for path in configs:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_params']['query_aggregation']=='relation_attention'
        assert c['data_config']['data_processor_params']['history_hours']==24
        assert c['data_config']['data_processor_params']['forecast_hours']==24


def test_actual_full_noexo_micro_training(tmp_path):
    make_mimic(tmp_path/'data');out=tmp_path/'train'
    result=subprocess.run([sys.executable,'scripts/run_mimic_24h24h_relation_attention.py',
        '--data-root',str(tmp_path/'data'),'--output',str(out),'--device','cpu','--seeds','2024',
        '--epochs','1','--small-model','--max-samples-per-split','1','--chunk-size','16','--score-budget','8192'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2000:] for p in out.glob('seed_*/*/mimic/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    rows=json.loads((out/'summary_mean_std.json').read_text())
    assert len(rows)==2 and all(r['complete'] and r['query_aggregation']=='relation_attention' for r in rows)
    results=[json.loads((out/'seed_2024'/mode/'mimic/results/metrics.json').read_text()) for mode in ('FullExo','NoExo')]
    assert results[0]['test']['observed_count_by_target']==results[1]['test']['observed_count_by_target']
    for r in results:
        p=r['protocol']['graph_operator']
        assert p['query_aggregation']=='relation_attention' and p['query_y_unchanged']
        assert not p['query_node_gate_reuse'] and not p['query_extra_loss']


def test_withdrawn_mean_query_and_missing_fusion_gate_fail_explicitly():
    with pytest.raises(ValueError,match='withdrawn'):model('hierarchical_mean')
    with pytest.raises(ValueError,match='requires hierarchical_mean'):
        TemporalTripleMPGNN(num_vars=4,hid_dim=8,num_heads=2,query_aggregation='relation_attention')

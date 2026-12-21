"""Regression checks for restored variable gates and original attention queries."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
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
def test_dense_original_softmax_and_all_gradients(backend,recompute):
    torch.manual_seed(14)
    op=CausalGraphAttention(8,2,0.,1,64,backend=backend,checkpoint_attention=recompute).double()
    ref=copy.deepcopy(op)
    a=example();b=tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in a)
    got=op(*a[:-2])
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
                    weight=((Q[batch_id,h,i]*K[batch_id,h,j]).sum()/2.).exp()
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
    for am,bm in ((op,ref),):
        for (name,p),(other,p2) in zip(am.named_parameters(),bm.named_parameters()):
            assert name==other
            if p.grad is None:assert p2.grad is None
            else:torch.testing.assert_close(p.grad,p2.grad,atol=1e-9,rtol=1e-8,msg=name)


def model(query_aggregation='node_attention',**kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,
        num_heads=2,dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean',
        query_aggregation=query_aggregation,**kwargs)


def test_both_queries_use_original_attention_and_no_relation_inputs():
    m=model().eval()
    assert type(m.query_y) is type(m.query_x) is CausalGraphAttention
    seen=[]
    handles=[getattr(m,'query_'+kind).register_forward_pre_hook(
        lambda mod,args,kw:seen.append(kw),with_kwargs=True) for kind in ('y','x')]
    m(**batch())
    for h in handles:h.remove()
    assert len(seen)==2 and all(not kw for kw in seen)
    protocol=m.protocol()
    assert protocol['hierarchical_mean_mpgnn_count']==3
    assert protocol['query_relation_reuse'] is False
    assert protocol['query_aggregation']=='node_attention'
    assert protocol['query_extra_parameters']==0 and not protocol['query_extra_loss']


def test_fusion_variable_gates_affect_fusion_but_not_independent_query_attention():
    m=model().eval()
    old=copy.deepcopy(m)
    with torch.no_grad():
        torch.nn.init.normal_(m.fusion.variable_q.weight,std=.6)
        m.fusion.variable_bias.fill_(-.8)
    captures=[[],[]];handles=[]
    for index,net in enumerate((m,old)):
        handles.append(net.fusion.register_forward_hook(
            lambda mod,args,out,index=index:captures[index].append(out.detach())))
        net(**batch())
    for h in handles:h.remove()
    assert not torch.allclose(captures[0][0],captures[1][0])
    m=m.double();old=old.double()
    a=example()
    for kind in ('y','x'):
        query=getattr(m,'query_'+kind)
        expected=getattr(old,'query_'+kind)(*a[:-2])
        got=query(*a[:-2])
        torch.testing.assert_close(got,expected,atol=0,rtol=0)
        got.square().sum().backward()
    assert m.fusion.variable_q.weight.grad is None
    assert m.fusion.variable_k.weight.grad is None
    assert m.fusion.variable_bias.grad is None
    assert m.query_y.q.weight.grad.abs().sum()>0
    assert m.query_x.q.weight.grad.abs().sum()>0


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


def test_empty_sources_preserve_original_fallback():
    m=model().double().eval()
    q,mem,qt,mt,qv,mv,ty,tx,static,*_=example()
    for query in (m.query_y,m.query_x):
        out=query(q,mem,qt,mt,qv,torch.zeros_like(mv),ty,tx,static)
        torch.testing.assert_close(out,q,atol=0,rtol=0)


@pytest.mark.parametrize('entry',['relation_attention','hierarchical_query','hierarchical_mean'])
def test_new_and_compatibility_entry_plan_five_paired_seeds(tmp_path,entry):
    out=tmp_path/entry
    result=subprocess.run(['bash',f'scripts/run_mimic_24h24h_{entry}.sh','--device','cuda:0'],
        cwd=ROOT,env={**os.environ,'PYTHON':sys.executable,'RUN_DIR':str(out),'DRY_RUN':'1'},
        capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['seeds']==[2024,2025,2026,2027,2028] and manifest['total_runs']==10
    assert manifest['query_aggregation']=='node_attention' and manifest['query_y_unchanged']
    assert not manifest['query_extra_loss'] and manifest['query_null_source']
    configs=list(out.glob('seed_*/*/mimic/config.yaml'));assert len(configs)==10
    for path in configs:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_params']['query_aggregation']=='node_attention'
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
    assert len(rows)==2 and all(r['complete'] and r['query_aggregation']=='node_attention' for r in rows)
    results=[json.loads((out/'seed_2024'/mode/'mimic/results/metrics.json').read_text()) for mode in ('FullExo','NoExo')]
    assert results[0]['test']['observed_count_by_target']==results[1]['test']['observed_count_by_target']
    for r in results:
        p=r['protocol']['graph_operator']
        assert p['query_aggregation']=='node_attention' and p['query_y_unchanged']
        assert not p['query_node_gate_reuse'] and not p['query_extra_loss']


@pytest.mark.parametrize('query_aggregation',['hierarchical_mean','relation_attention'])
def test_withdrawn_query_modes_fail_explicitly(query_aggregation):
    with pytest.raises(ValueError,match='withdrawn'):
        model(query_aggregation)


def test_withdrawn_cli_option_fails_with_migration_choice(tmp_path):
    result=subprocess.run([sys.executable,'scripts/run_mimic_24h24h_hierarchical_mean.py',
        '--plan-only','--output',str(tmp_path/'rejected'),
        '--query-aggregation','relation_attention'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==2 and 'node_attention' in result.stderr
    assert not (tmp_path/'rejected').exists()

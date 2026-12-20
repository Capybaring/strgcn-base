"""Independent two-mean reference, count balance, shared gradients and actual CLI."""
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
from models.STRGCN.HierarchicalQuery import HierarchicalQuery
from models.STRGCN.LateVariableHierarchicalMeanMPGNN import LateVariableHierarchicalMeanMPGNN
from models.STRGCN.TemporalAttentionMPGNN import LateVariablePrefixMPGNN
from test_decay_mpgnn import batch
from test_mimic_12h36h_exogenous import make_mimic
import test_triple_mpgnn as baseline

ROOT = Path(__file__).resolve().parents[1]


def modules(recompute):
    query = HierarchicalQuery(CausalGraphAttention(8, 2, 0., 1, 48), recompute).double()
    relation = LateVariableHierarchicalMeanMPGNN(LateVariablePrefixMPGNN(8, 0.), 8, 5).double()
    nn.init.normal_(relation.variable_q.weight, std=.3)
    return query, relation, nn.Embedding(5, 8).double()


def example():
    q = torch.randn(2, 3, 8, dtype=torch.double, requires_grad=True)
    mem = torch.randn(2, 5, 8, dtype=torch.double, requires_grad=True)
    qt = torch.tensor([[.1,.8,0.],[.2,.9,1.]], dtype=torch.double)
    st = torch.tensor([[0.,.3,.7,float('nan'),0.],[.4,.5,.8,0.,0.]], dtype=torch.double)
    qvalid = torch.tensor([[1,1,0],[1,1,1]], dtype=torch.bool)
    mvalid = torch.tensor([[1,1,1,0,0],[1,1,1,0,0]], dtype=torch.bool)
    qtypes, mtypes = torch.randn_like(q), torch.randn_like(mem)
    qids = torch.tensor([[1,4,-99],[4,1,4]])
    mids = torch.tensor([[0,0,2,-99,-99],[2,3,2,-99,-99]])
    static = torch.tensor([[0,0,0,0,0],[0,1,0,0,0]], dtype=torch.bool)
    with torch.no_grad():
        mem[~mvalid] = float('nan')
    return q,mem,qt,st,qvalid,mvalid,qtypes,mtypes,static,qids,mids


@pytest.mark.parametrize('recompute', [False, True])
def test_dense_two_means_and_all_input_parameter_gradients(recompute):
    torch.manual_seed(14)
    op, rel, identity = modules(recompute)
    ref, rrel, rid = copy.deepcopy(op), copy.deepcopy(rel), copy.deepcopy(identity)
    a = example()
    b = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in a)
    got = op(*a, identity, rel)
    q,mem,qt,st,qv,mv,ty,tx,static,qids,mids = b
    # Explicit scalar reference, independently grouping legal nodes by source variable.
    safe_mem = torch.where(mv[...,None],mem+tx,0.)
    Q = ref.split(ref.q(ref.norm(torch.where(qv[...,None],q+ty,0.))))
    K,V = ref.split(ref.k(ref.norm(safe_mem))),ref.split(ref.v(ref.norm(safe_mem)))
    rows = []
    for batch_id in range(2):
        output = []
        for i in range(3):
            legal = mv[batch_id] & (st[batch_id] <= qt[batch_id,i])
            if not qv[batch_id,i] or not legal.any():
                output.append(q[batch_id,i]);continue
            heads = []
            for head in range(2):
                variables = []
                for vid in mids[batch_id,legal].unique():
                    nodes = []
                    for j in torch.where(legal & (mids[batch_id]==vid))[0]:
                        gate = torch.sigmoid((Q[batch_id,head,i]*K[batch_id,head,j]).sum()/2.)
                        nodes.append(gate*V[batch_id,head,j])
                    gate = torch.sigmoid((rrel.variable_q(rid(qids[batch_id,i]))*
                        rrel.variable_k(rid(vid))).sum()/math.sqrt(8)+rrel.variable_bias)
                    variables.append(gate*torch.stack(nodes).mean(0))
                heads.append(torch.stack(variables).mean(0))
            message = torch.cat(heads)
            updated = q[batch_id,i]+ref.out(message)
            output.append(updated+ref.ffn(ref.ffn_norm(updated)))
        rows.append(torch.stack(output))
    expected = torch.stack(rows)
    torch.testing.assert_close(got,expected,atol=1e-10,rtol=1e-9)
    got.square().sum().backward();expected.square().sum().backward()
    for aa,bb in zip(a[:2],b[:2]):
        torch.testing.assert_close(aa.grad,bb.grad,atol=1e-9,rtol=1e-8)
    for actual_module, expected_module in ((op,ref),(rel,rrel),(identity,rid)):
        for (name,p),(other,p2) in zip(actual_module.named_parameters(),expected_module.named_parameters()):
            assert name==other
            if p.grad is None:assert p2.grad is None
            else:torch.testing.assert_close(p.grad,p2.grad,atol=1e-9,rtol=1e-8,msg=name)


def test_100_vs_two_observations_do_not_change_variable_share_or_gate_scale():
    op,rel,_ = modules(False)
    # Both variable gates=.5 and all node gates=.5; means give .25*mean(2,10)=1.5.
    def aggregate(n0,n1):
        count=n0+n1
        q=torch.zeros(1,2,1,4,dtype=torch.double)
        k=torch.zeros(1,2,count,4,dtype=torch.double)
        v=torch.tensor([2.]*n0+[10.]*n1,dtype=torch.double)[None,None,:,None].expand(1,2,count,4)
        return op._aggregate(q,k,v,torch.zeros(1,1,8,dtype=torch.double),
            torch.zeros(5,8,dtype=torch.double),rel.variable_bias,torch.ones(1,1,dtype=torch.double),
            torch.zeros(1,count,dtype=torch.double),torch.ones(1,count,dtype=torch.bool),
            torch.tensor([[0]*n0+[1]*n1]))[0]
    out=aggregate(100,2)
    torch.testing.assert_close(out,torch.full_like(out,1.5))
    torch.testing.assert_close(out,aggregate(1,1))
    torch.testing.assert_close(out,aggregate(2,100))
    with torch.no_grad():rel.variable_bias.fill_(-80.)
    assert aggregate(100,2).abs().max()<1e-30


def test_empty_sources_and_not_yet_visible_sources_skip_ffn():
    op,rel,identity=modules(True)
    args=list(example())
    args[5]=torch.zeros_like(args[5])
    torch.testing.assert_close(op(*args,identity,rel),args[0],rtol=0,atol=0)
    args=list(example())
    out=op(*args,identity,rel)
    # Second sample has no source by first query time, although other queries do.
    torch.testing.assert_close(out[1,0],args[0][1,0],rtol=0,atol=0)


def test_checkpoint_does_not_retain_pairwise_masks_counts_or_head_weights():
    op,rel,identity=modules(True)
    shapes=[]
    with torch.autograd.graph.saved_tensors_hooks(lambda t:(shapes.append(tuple(t.shape)) or t),lambda t:t):
        out=op(*example(),identity,rel)
    # Three retained source columns, one receiver per recomputation chunk.
    assert (2,1,3) not in shapes and (2,2,1,3) not in shapes and (2,1,5) not in shapes
    out.square().sum().backward()


def model(**kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,
        num_heads=2,dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean',
        query_aggregation='hierarchical_mean',**kwargs)


def test_shared_objects_query_gradients_and_no_new_parameters():
    m=model()
    torch.manual_seed(47)
    old=TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,dropout=0.,
        within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean')
    assert set(old.state_dict())==set(m.state_dict())
    for name,value in old.state_dict().items():torch.testing.assert_close(value,m.state_dict()[name],rtol=0,atol=0)
    seen=[]
    handles=[m.query_y.register_forward_pre_hook(lambda mod,args:seen.append(args[-1])),
             m.query_x.register_forward_pre_hook(lambda mod,args:seen.append(args[-1]))]
    m(**batch())
    for h in handles:h.remove()
    assert seen[0] is m.within_y and seen[1] is m.fusion
    # Remove historical fusion so X-Y variable Q can only receive QUERY-X gradients.
    h=m.fusion.register_forward_hook(lambda mod,args,out:out*0)
    m.zero_grad();m(**batch()).square().sum().backward()
    assert m.fusion.variable_q.weight.grad.abs().sum()>0
    assert m.fusion.variable_k.weight.grad.abs().sum()==0  # First step: variable Q initializes to zero.
    h.remove()
    # Remove Y-Y messages so its relation parameters can only learn through QUERY-Y.
    h=m.within_y.register_forward_hook(lambda mod,args,out:out*0)
    m.zero_grad();m(**batch()).square().sum().backward()
    assert m.within_y.variable_q.weight.grad.abs().sum()>0
    h.remove()
    assert not hasattr(m,'auxiliary_loss')


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_padding_static_permutation_labels_gradients_and_batch_independence(monkeypatch,mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_future_x_visibility_and_historical_graph_unchanged():
    m=model().eval();before=m(**batch())
    changed=batch();changed['batch_value'][0,10]+=100
    after=m(**changed)
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    changed=batch();changed['batch_value'][changed['batch_pred_mask'].bool()]=float('nan')
    torch.testing.assert_close(before,m(**changed))
    old=copy.deepcopy(m);old.query_aggregation='node_attention'
    # Compare three GRAPH branches independently; query decoders differ deliberately.
    captures=[[],[]]
    handles=[]
    for which,net in enumerate((m,old)):
        for name in ('within_x','within_y','fusion'):
            handles.append(getattr(net,name).register_forward_hook(
                lambda mod,args,out,index=which:captures[index].append(out.detach())))
    m(**batch())
    # Decode helper accepts the original module for the reference path.
    for name in ('query_y','query_x'):
        original=CausalGraphAttention(8,2,0.,256,4194304)
        original.load_state_dict(getattr(old,name).state_dict())
        setattr(old,name,original)
    old(**batch())
    for h in handles:h.remove()
    for a,b in zip(*captures):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_runner_five_paired_seeds_and_actual_full_noexo_training(tmp_path):
    out=tmp_path/'plan'
    result=subprocess.run(['bash','scripts/run_mimic_24h24h_hierarchical_query.sh','--device','cuda:0'],
        cwd=ROOT,env={**os.environ,'PYTHON':sys.executable,'RUN_DIR':str(out),'DRY_RUN':'1'},
        capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['seeds']==[2024,2025,2026,2027,2028] and manifest['total_runs']==10
    assert manifest['query_aggregation']=='hierarchical_mean' and manifest['query_extra_parameters']==0
    assert not manifest['query_extra_loss'] and not manifest['stop_gradient']
    configs=list(out.glob('seed_*/*/mimic/config.yaml'));assert len(configs)==10
    for path in configs:
        p=yaml.safe_load(path.read_text())
        assert p['model_config']['model_params']['query_aggregation']=='hierarchical_mean'
        assert p['data_config']['data_processor_params']['history_hours']==24
        assert p['data_config']['data_processor_params']['forecast_hours']==24
    make_mimic(tmp_path/'data');out=tmp_path/'train'
    result=subprocess.run([sys.executable,'scripts/run_mimic_24h24h_hierarchical_query.py',
        '--data-root',str(tmp_path/'data'),'--output',str(out),'--device','cpu','--seeds','2024',
        '--epochs','1','--small-model','--max-samples-per-split','1','--chunk-size','16','--score-budget','8192'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2000:] for p in out.glob('seed_*/*/mimic/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    rows=json.loads((out/'summary_mean_std.json').read_text())
    assert len(rows)==2 and all(r['complete'] and r['query_aggregation']=='hierarchical_mean' for r in rows)
    results=[json.loads((out/'seed_2024'/mode/'mimic/results/metrics.json').read_text()) for mode in ('FullExo','NoExo')]
    assert results[0]['test']['observed_count_by_target']==results[1]['test']['observed_count_by_target']
    for r in results:
        p=r['protocol']['graph_operator']
        assert p['query_aggregation']=='hierarchical_mean' and p['query_extra_parameters']==0
        assert not p['query_extra_loss'] and p['hierarchical_mean_mpgnn_count']==3


def test_invalid_mixed_aggregation_is_rejected():
    with pytest.raises(ValueError,match='require hierarchical_mean'):
        TemporalTripleMPGNN(num_vars=4,hid_dim=8,num_heads=2,query_aggregation='hierarchical_mean')

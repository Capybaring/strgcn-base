"""Independent dense formulas, shared gradients, causal masks and actual runner."""
import copy,json,os,subprocess,sys,math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
from torch.nn import functional as F
import yaml

from models import TemporalTripleMPGNN
from models.STRGCN.SparseRelationMPGNN import HardConcreteRelations,SparseRelationFusion,RelationQueryAttention
from models.STRGCN.TemporalAttentionMPGNN import LateVariablePrefixMPGNN
from models.STRGCN.LateVariableHierarchicalMeanMPGNN import LateVariableHierarchicalMeanMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention
from test_decay_mpgnn import batch
from test_mimic_12h36h_exogenous import make_mimic

ROOT=Path(__file__).resolve().parents[1]

def relation():
    return HardConcreteRelations(torch.tensor([1,0,1,1,0],dtype=torch.bool),torch.tensor([0,0,0,1,0],dtype=torch.bool)).double()

def fusion(recompute):
    original=LateVariableHierarchicalMeanMPGNN(LateVariablePrefixMPGNN(8,0.),8,5,
        chunk_size=1,score_budget=24,checkpoint_aggregation=recompute).double()
    result=SparseRelationFusion(original)
    for p in (result.node_q.weight,result.gap_weight):torch.nn.init.normal_(p,std=.2)
    return result

def example():
    torch.manual_seed(8)
    y=torch.randn(1,3,16,dtype=torch.double,requires_grad=True)
    x=torch.randn(1,4,16,dtype=torch.double,requires_grad=True)
    yt=torch.tensor([[.1,.5,.9]],dtype=torch.double)
    xt=torch.tensor([[0.,.3,.7,float('inf')]],dtype=torch.double)
    yv=torch.ones(1,3,dtype=torch.bool);xv=torch.tensor([[1,1,1,0]],dtype=torch.bool)
    ytypes=torch.randn(1,3,8,dtype=torch.double);xtypes=torch.randn(1,4,8,dtype=torch.double)
    yi=torch.tensor([[1,4,1]]);xi=torch.tensor([[3,0,2,0]])
    static=torch.tensor([[1,0,0,0]],dtype=torch.bool)
    a=torch.tensor([[.4,.7],[.3,0.]],dtype=torch.double,requires_grad=True)
    return y,x,yt,xt,yv,xv,ytypes,xtypes,yi,xi,static,a

def test_hard_concrete_sample_eval_and_l0_formula():
    rel=relation();rel.logits.data.copy_(torch.tensor([[-1.,0.],[1.,2.]],dtype=torch.double))
    u=torch.tensor([[.25,.4],[.6,.75]],dtype=torch.double)
    rel.train()
    with patch('torch.rand_like',return_value=u):actual=rel()
    expected=((rel.zeta-rel.gamma)*torch.sigmoid((u.log()-(1-u).log()+rel.logits)/rel.temperature)+rel.gamma).clamp(0,1)
    torch.testing.assert_close(actual,expected)
    rel.eval();torch.testing.assert_close(rel(),((rel.zeta-rel.gamma)*rel.logits.sigmoid()+rel.gamma).clamp(0,1))
    torch.testing.assert_close(rel.penalty(),torch.sigmoid(rel.logits-rel.temperature*math.log(-rel.gamma/rel.zeta)).mean())
    rel.penalty().backward();assert (rel.logits.grad>0).all()
    assert rel.logits.shape==(2,2)  # static X3 never adds a sparse column.

@pytest.mark.parametrize('recompute',[False,True])
def test_fusion_dense_count_normalization_outputs_and_gradients(recompute):
    torch.manual_seed(4);op=fusion(recompute);ref=copy.deepcopy(op);rel=relation()
    a=example();b=tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in a)
    got=op(*a,rel)
    y,x,yt,xt,yv,xv,ty,tx,yi,xi,static,A=b
    r=ref.receiver_norm(y+F.pad(ty,(0,8)));s=ref.source_norm(x+F.pad(tx,(0,8)))
    s=torch.where(xv[...,None],s,0.);m=ref.message(s)
    summaries=[]
    for i in range(3):
        variables=[]
        for vid in [0,2,3]:
            use=xv[0]&(xi[0]==vid)&(xt[0]<=yt[0,i])
            if not use.any():continue
            nodes=[]
            for j in torch.where(use)[0]:
                gap=yt[0,i]-xt[0,j]
                phase=gap*ref.frequency
                phi=torch.stack((phase.sin(),phase.cos()),-1).flatten()
                score=(ref.node_q(r[0,i])*ref.node_k(s[0,j])).sum()/math.sqrt(8)+ref.node_bias
                if not static[0,j]:score=score+(ref.gap_weight*phi).sum()
                nodes.append(score.sigmoid()*m[0,j])
            weight=1. if vid==3 else A[0 if yi[0,i]==1 else 1,0 if vid==0 else 1]
            variables.append(weight*torch.stack(nodes).mean(0))
        summaries.append(torch.stack(variables).mean(0))
    z=torch.stack(summaries)[None]
    expected=ref.residual(y)+ref.update(torch.cat((r,z),-1))
    torch.testing.assert_close(got,expected)
    got.square().sum().backward();expected.square().sum().backward()
    for i in [0,1,11]:torch.testing.assert_close(a[i].grad,b[i].grad,atol=1e-9,rtol=1e-8)
    for (na,pa),(nb,pb) in zip(op.named_parameters(),ref.named_parameters()):
        assert na==nb
        torch.testing.assert_close(pa.grad,pb.grad,atol=1e-9,rtol=1e-8)
    assert not any('variable_q' in n or 'variable_k' in n for n,_ in op.named_parameters())

@pytest.mark.parametrize('backend',['reference','sdpa'])
@pytest.mark.parametrize('recompute',[False,True])
def test_query_exact_null_normalization_and_shared_node_gradients(backend,recompute):
    torch.manual_seed(9)
    core=CausalGraphAttention(8,2,0.,1,64,backend=backend,checkpoint_attention=recompute).double()
    query=RelationQueryAttention(core);ref=copy.deepcopy(query)
    op=fusion(recompute);opref=copy.deepcopy(op);rel=relation()
    y,x,yt,xt,yv,xv,ty,tx,yi,xi,static,A=example()
    q=y[...,:8].detach().clone().requires_grad_();mem=x[...,:8].detach().clone().requires_grad_()
    ids=y[...,8:].detach();raw=x.detach().clone().requires_grad_()
    qt=yt+.5
    got=query(q,mem,qt,xt,yv,xv,ty,tx,static,yi,xi,raw,ids,A,op,rel)
    qr=q.detach().clone().requires_grad_();mr=mem.detach().clone().requires_grad_();xr=raw.detach().clone().requires_grad_()
    Ar=A.detach().clone().requires_grad_()
    Q=ref.split(ref.q(ref.norm(qr+ty)));source=ref.norm(mr+tx)
    K,V=ref.split(ref.k(source)),ref.split(ref.v(source))
    r=opref.receiver_norm(torch.cat((qr,ids),-1)+F.pad(ty,(0,8)))
    s=opref.source_norm(xr+F.pad(tx,(0,8)))
    graph=rel.edges(Ar,yi,xi)
    all_messages=[]
    for i in range(3):
        heads=[]
        for h in range(2):
            weights=[];vectors=[]
            for j in range(4):
                if not xv[0,j] or xt[0,j]>qt[0,i] or graph[0,i,j]==0:continue
                phase=(qt[0,i]-xt[0,j])*opref.frequency
                phi=torch.stack((phase.sin(),phase.cos()),-1).flatten()
                logit=(opref.node_q(r[0,i])*opref.node_k(s[0,j])).sum()/math.sqrt(8)+opref.node_bias
                if not static[0,j]:logit=logit+(opref.gap_weight*phi).sum()
                omega=graph[0,i,j]*logit.sigmoid()
                score=(Q[0,h,i]*K[0,h,j]).sum()/2.
                weights.append(omega*score.exp());vectors.append(V[0,h,j])
            weights=torch.stack(weights)
            heads.append((weights[:,None]*torch.stack(vectors)).sum(0)/(1+weights.sum()))
        all_messages.append(torch.cat(heads))
    z=torch.stack(all_messages)[None]
    updated=qr+ref.out(z);expected=updated+ref.ffn(ref.ffn_norm(updated))
    torch.testing.assert_close(got,expected,atol=1e-10,rtol=1e-9)
    got.square().sum().backward();expected.square().sum().backward()
    for aa,bb in [(q,qr),(mem,mr),(raw,xr),(A,Ar)]:torch.testing.assert_close(aa.grad,bb.grad,atol=1e-8,rtol=1e-7)
    for (_,p),(_,p2) in zip(op.named_parameters(),opref.named_parameters()):
        if p.grad is not None:torch.testing.assert_close(p.grad,p2.grad,atol=1e-8,rtol=1e-7)

def model(**kwargs):
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,
        num_heads=2,dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean',
        relation_learning='hard_concrete',relation_init_logit=0.,**kwargs)

@patch('torch.rand_like',side_effect=lambda x:torch.full_like(x,.5))
def test_one_draw_reused_without_detach_and_gradients_from_each_path(fixed_noise):
    torch.manual_seed(4);m=model(checkpoint_aggregation=True);m.train()
    seen=[]
    def hook(module,args):seen.append(args[-2] if isinstance(module,SparseRelationFusion) else args[-3])
    h1=m.fusion.register_forward_pre_hook(hook);h2=m.query_x.register_forward_pre_hook(hook)
    with patch.object(m.relations,'forward',wraps=m.relations.forward) as draw:
        pred=m(**batch());pred.square().sum().backward();assert draw.call_count==1
    h1.remove();h2.remove();assert seen[0] is seen[1] and seen[0].requires_grad
    # Both forward routes return gradients to the SAME sampled A.
    f0=m.fusion.register_forward_hook(lambda mod,args,out: out*0)
    m.zero_grad();m(**batch()).square().sum().backward()
    assert m.relations.logits.grad.abs().sum()>0
    assert m.fusion.node_q.weight.grad.abs().sum()>0
    f0.remove()
    q0=m.query_x.register_forward_hook(lambda mod,args,out:args[0])
    m.zero_grad();m(**batch()).square().sum().backward()
    assert m.relations.logits.grad.abs().sum()>0
    q0.remove()

def test_all_closed_query_returns_input_even_with_ffn_and_no_sources():
    m=model();m.eval();m.relations.logits.data.fill_(-100.)
    captured=[]
    h=m.query_x.register_forward_hook(lambda module,args,out:captured.append((args[0],out)))
    out=m(**batch());h.remove()
    torch.testing.assert_close(captured[0][0],captured[0][1],atol=0,rtol=0)
    assert torch.isfinite(out).all()
    b=batch();take=~torch.isin(b['batch_node_type'],torch.tensor([0,2]))
    no={k:v[:,take[0]] for k,v in b.items()}
    assert torch.isfinite(m(**no)).all() and m.auxiliary_loss()==0

def test_future_x_cannot_modify_fused_history_or_earlier_queries():
    m=model();m.eval();m.relations.logits.data.fill_(2.)
    fused=[];h=m.fusion.register_forward_hook(lambda mod,args,out:fused.append(out))
    a=m(**batch());changed=batch();changed['batch_value'][0,10]+=100
    b=m(**changed);h.remove()
    torch.testing.assert_close(fused[0],fused[1]);torch.testing.assert_close(a[:,9],b[:,9])
    assert not torch.allclose(a[:,11],b[:,11])
    changed=batch();changed['batch_value'][changed['batch_pred_mask'].bool()]+=1000
    torch.testing.assert_close(a,m(**changed))

def test_within_role_parameters_unchanged_and_eval_repeatable():
    torch.manual_seed(5);new=model()
    torch.manual_seed(5);old=TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,
        num_heads=2,dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean')
    for name in ['within_x','within_y','query_y','layers','readout']:
        for key,value in getattr(old,name).state_dict().items():torch.testing.assert_close(value,getattr(new,name).state_dict()[key])
    new.eval();torch.testing.assert_close(new(**batch()),new(**batch()),rtol=0,atol=0)

def test_sparse_runner_plan_and_paired_micro_training(tmp_path):
    out=tmp_path/'plan'
    result=subprocess.run(['bash','scripts/run_mimic_24h24h_sparse_relation.sh','--device','cuda:0'],
        cwd=ROOT,env={**os.environ,'PYTHON':sys.executable,'RUN_DIR':str(out),'DRY_RUN':'1'},capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['seeds']==[2024,2025,2026,2027,2028] and manifest['total_runs']==5
    assert manifest['relation_shape']==[53,43] and manifest['history_hours']==manifest['forecast_hours']==24
    assert not manifest['historical_auxiliary_loss'] and not manifest['stop_gradient']
    for p in out.glob('seed_*/*/*/config.yaml'):
        cfg=yaml.safe_load(p.read_text())
        assert cfg['model_config']['model_params']['relation_learning']=='hard_concrete'
    make_mimic(tmp_path/'data');out=tmp_path/'train'
    result=subprocess.run([sys.executable,'scripts/run_mimic_24h24h_sparse_relation.py',
        '--data-root',str(tmp_path/'data'),'--output',str(out),'--device','cpu','--seeds','2024',
        '--input-mode','both','--epochs','1','--small-model','--max-samples-per-split','1',
        '--chunk-size','16','--score-budget','8192'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2000:] for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    summaries=json.loads((out/'summary_mean_std.json').read_text())
    assert len(summaries)==2 and all(r['complete'] and r['relation_learning']=='hard_concrete' for r in summaries)
    for path in out.glob('seed_*/*/*/results/metrics.json'):
        p=json.loads(path.read_text())['protocol']['graph_operator']
        assert p['relation_learning']=='hard_concrete' and p['relation_shape']==[53,43]
        assert p['historical_auxiliary_loss'] is False and p['stop_gradient'] is False

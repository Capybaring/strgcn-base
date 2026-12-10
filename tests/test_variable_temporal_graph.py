"""Time-edge math/gradients, Q/K conditioning and variable/segment isolation."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from models import CausalGraphMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention
from models.STRGCN.VariableTemporalGraph import VariableTemporalGraph
from test_decay_mpgnn import batch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('checkpoint',[False,True])
def test_time_graph_matches_dense_output_and_backward(checkpoint):
    torch.manual_seed(5)
    a=VariableTemporalGraph(8,2,0.,2,64,checkpoint).double()
    b=copy.deepcopy(a)
    nodes=torch.randn(3,5,8,dtype=torch.float64,requires_grad=True)
    dense_nodes=nodes.detach().clone().requires_grad_()
    times=torch.tensor([[0.,.1,.3,.7,1.],[.2,.2,.8,0.,0.],[0.,0.,0.,0.,0.]],dtype=torch.float64)
    valid=torch.tensor([[1,1,1,1,1],[1,1,1,0,0],[0,0,0,0,0]],dtype=torch.bool)
    actual=a(nodes,times,valid)
    h=torch.where(valid[...,None],dense_nodes,0.)
    t=torch.where(valid,times,0.)
    gap=t[:,:,None]-t[:,None,:]
    bounded=gap/(1+gap.abs())
    bases=torch.stack([bounded,bounded.abs(),torch.sin(math.pi*gap),torch.cos(math.pi*gap),
                       torch.sin(4*math.pi*gap),torch.cos(4*math.pi*gap)],-1)
    scores=F.linear(bases,b.edge.weight).permute(0,3,1,2)
    scores=scores.masked_fill(~valid[:,None,None,:],-torch.inf)
    null=torch.zeros(3,2,5,1,dtype=torch.float64).masked_fill(valid.any(-1)[:,None,None,None],-torch.inf)
    weights=torch.cat([scores,null],-1).softmax(-1)
    v=b.value(b.norm(h)).reshape(3,5,2,4).transpose(1,2)
    msg=(weights@F.pad(v,(0,0,0,1))).transpose(1,2).reshape_as(h)
    updated=h+b.out(msg)
    updated=updated+b.ffn(b.ffn_norm(updated))
    expected=torch.where(valid[...,None],updated,0.).sum(1)/valid.sum(1).clamp_min(1)[:,None]
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(nodes.grad,dense_nodes.grad,atol=1e-11,rtol=1e-9)
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other and p.grad is not None and q.grad is not None
        assert torch.isfinite(p.grad).all(),name
        torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-8,msg=name)
    assert a.edge.weight.grad.abs().sum()>0
    assert not actual[2].any()


def test_time_graph_uses_intervals_not_absolute_time_and_ignores_padding():
    torch.manual_seed(13)
    m=VariableTemporalGraph(8,2,0.,2,128).double().eval()
    h=torch.randn(1,4,8,dtype=torch.float64)
    t=torch.tensor([[.1,.3,.9,0.]],dtype=torch.float64)
    valid=torch.tensor([[1,1,1,0]],dtype=torch.bool)
    before=m(h,t,valid)
    torch.testing.assert_close(m(h,t+10,valid),before)
    assert not torch.allclose(m(h,t*1.7,valid),before)
    altered=h.clone();altered[:,3]=float('nan')
    altered_t=t.clone();altered_t[:,3]=float('nan')
    torch.testing.assert_close(m(altered,altered_t,valid),before)
    torch.testing.assert_close(m(h[:,:3],t[:,:3],valid[:,:3]),before)
    order=torch.tensor([2,0,3,1])
    torch.testing.assert_close(m(h[:,order],t[:,order],valid[:,order]),before)


def test_temporal_context_is_concat_projection_for_qk_and_never_added_to_v():
    torch.manual_seed(9)
    m=CausalGraphAttention(8,2,0.,2,128,temporal_context=True).double().eval()
    h=torch.randn(1,3,8,dtype=torch.float64)
    types=torch.randn_like(h);context=torch.randn(2,8,dtype=torch.float64,requires_grad=True)
    index=torch.tensor([[0,1,0]])
    t=torch.tensor([[0.,.4,.9]],dtype=torch.float64);valid=torch.ones(1,3,dtype=torch.bool)
    normalized=m.norm(h+types);g=m.context_norm(context)[index]
    q=m.split(F.linear(torch.cat([normalized,g],-1),torch.cat([m.q.weight,m.q_context.weight],-1),m.q.bias))
    k=m.split(F.linear(torch.cat([normalized,g],-1),torch.cat([m.k.weight,m.k_context.weight],-1),m.k.bias))
    v=m.split(m.v(normalized))
    scores=q@k.transpose(-1,-2)/2.
    scores=scores.masked_fill(~(t[:,:,None]>=t[:,None,:])[:,None],-torch.inf)
    weights=F.pad(scores,(0,1),value=0.).softmax(-1)
    message=(weights@F.pad(v,(0,0,0,1))).transpose(1,2).reshape_as(h)
    expected=h+m.out(message);expected=expected+m.ffn(m.ffn_norm(expected))
    v_inputs=[];handle=m.v.register_forward_pre_hook(lambda module,args:v_inputs.append(args[0]))
    actual=m(h,h,t,t,valid,valid,types,types,~valid,temporal_features=context,
             query_context_index=index,memory_context_index=index)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    changed=context.detach().clone();changed[0,0]+=10.
    after=m(h,h,t,t,valid,valid,types,types,~valid,temporal_features=changed,
            query_context_index=index,memory_context_index=index)
    torch.testing.assert_close(v_inputs[0],v_inputs[1])
    assert not torch.allclose(actual,after)
    actual.square().sum().backward()
    assert context.grad.abs().sum()>0
    handle.remove()


def new_model(**kwargs):
    torch.manual_seed(47)
    return CausalGraphMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],
                            hid_dim=8,num_heads=2,dropout=0.,**kwargs)


@pytest.mark.parametrize('checkpoint',[False,True])
def test_whole_model_chunking_backend_and_gradient_equivalence(checkpoint):
    a=new_model(receiver_chunk_size=2,attention_score_budget=32,checkpoint_messages=checkpoint)
    b=new_model(receiver_chunk_size=128,attention_backend='reference');b.load_state_dict(a.state_dict())
    x={k:v.repeat(2,1) for k,v in batch().items()}
    actual,expected=a(**x),b(**x)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    actual.square().sum().backward();expected.square().sum().backward()
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other and (p.grad is None)==(q.grad is None),name
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(),name
            torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=2e-3,msg=name)
    assert a.temporal_graph.edge.weight.grad.abs().sum()>0
    assert a.layers[0].q_context.weight.grad.abs().sum()>0
    assert a.layers[0].k_context.weight.grad.abs().sum()>0
    assert a.layers[0].rate is None and a.query_x.context_norm is None and a.query_y.context_norm is None


def test_summaries_are_once_per_variable_segment_and_future_x_stays_out_of_fusion():
    m=new_model(n_layer=2).eval();x=batch();records=[];fused=[]
    def capture(module,args,kwargs):
        records.append((args,kwargs))
    handles=[m.layers[0].register_forward_pre_hook(capture,with_kwargs=True),
             m.fusion.register_forward_hook(lambda module,args,out:fused.append(out))]
    before=m(**x)
    args,kw=records[0];index=kw['query_context_index'];summary=kw['temporal_features']
    assert summary.shape==(4,8) # X0 history, X2 history, Y1 history, X0 future.
    assert index[0,0]==index[0,1]==index[0,3] # X0 historical nodes share one summary.
    assert index[0,0]!=index[0,5] # X0 future uses another summary.
    assert len(set(index[1,:4].tolist()))==1 # Y1 history.
    altered={k:v.clone() for k,v in x.items()};altered['batch_value'][0,10]+=10.
    m(**altered)
    history_indices=torch.unique(index[:,:5])
    torch.testing.assert_close(summary[history_indices],records[1][1]['temporal_features'][history_indices])
    torch.testing.assert_close(fused[0],fused[1])
    altered={k:v.clone() for k,v in x.items()};altered['batch_value'][x['batch_node_type']==3]=float('nan')
    torch.testing.assert_close(m(**altered),before) # Future Y labels are never features.
    for handle in handles:handle.remove()


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_new_model_padding_batch_permutation_and_input_modes(mode):
    m=new_model(include_future_x=mode=='FullExo',static_var_indices=[2]).eval();x=batch()
    if mode=='NoExo':x['batch_pad_mask'][0,[0,2,4,6,8,10]]=0
    before=m(**x)
    order=torch.randperm(x['batch_value'].shape[1])
    torch.testing.assert_close(m(**{k:v[:,order] for k,v in x.items()}),before[:,order])
    torch.testing.assert_close(m(**{k:v.repeat(2,1) for k,v in x.items()}),before.repeat(2,1,1))
    altered={k:v.clone() for k,v in x.items()}
    altered['batch_value'][~x['batch_pad_mask'].bool()]=float('nan')
    altered['batch_value'][x['batch_node_type']==3]=float('nan')
    altered['batch_value'][0,8]=9999. # Later static duplicate is discarded.
    if mode!='FullExo':altered['batch_value'][0,10]=float('nan')
    torch.testing.assert_close(m(**altered),before)
    values=x['batch_value'].clone().requires_grad_()
    m(**dict(x,batch_value=values))[:,11].sum().backward()
    assert (values.grad[x['batch_node_type']==3]==0).all()
    assert torch.isfinite(values.grad).all()


def test_whole_segment_context_is_reported_without_claiming_prefix_causality():
    p=new_model().protocol()
    assert p['temporal_graph'] and p['temporal_graph_passes']==1
    assert not p['prefix_causal'] and not p['feature_prefix_causal'] and not p['future_query_prefix_causal']
    assert p['fusion_history_time_constraint'] and not p['future_x_to_historical_y']
    assert not p['time_decay'] and not p['mpgnn_time_decay'] and not p['query_time_value_gate']


def test_ragged_samples_do_not_share_summaries_and_layers_reuse_one_time_graph_pass():
    m=new_model(n_layer=3).eval();first=batch()
    second={k:v.clone() for k,v in first.items()}
    second['batch_value']=second['batch_value']*2+3
    second['batch_timestamp']=second['batch_timestamp']*.8
    second['batch_pad_mask'][0,[2,4,6,10]]=0
    combined={k:torch.cat([first[k],second[k]],0) for k in first}
    contexts=[];time_calls=[]
    handles=[layer.register_forward_pre_hook(lambda module,args,kwargs:contexts.append(
        kwargs['temporal_features']),with_kwargs=True) for layer in m.layers]
    handles.append(m.temporal_graph.register_forward_hook(lambda module,args,out:time_calls.append(out)))
    together=m(**combined)
    assert len(contexts)==3 and all(g is contexts[0] for g in contexts)
    assert sum(len(g) for g in time_calls)==7 # Four first-sample and three second-sample groups.
    for handle in handles:handle.remove()
    torch.testing.assert_close(together[:1],m(**first),atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(together[1:],m(**second),atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize('enabled',[False,True])
def test_temporal_graph_cli_config_and_manifest_match(tmp_path,enabled):
    out=tmp_path/'plan'
    env={k:v for k,v in os.environ.items() if k not in ('TEMPORAL_GRAPH','TIME_VALUE_GATE','EPOCHS','INPUT_MODE')}
    env.update(PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1',TEMPORAL_GRAPH=str(int(enabled)))
    result=subprocess.run(['bash','scripts/run_causal_graph_mpgnn.sh','--device','cpu'],cwd=ROOT,
                           env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['temporal_graph']==enabled and manifest['strict_prefix_causal']==(not enabled)
    assert not manifest['time_value_gate']
    import yaml
    configs=list(out.glob('FullExo/*/config.yaml'))
    assert len(configs)==4
    for path in configs:
        params=yaml.safe_load(path.read_text())['model_config']['model_params']
        assert params['use_temporal_graph']==enabled and not params['use_time_value_gate']


def test_incompatible_time_modules_are_rejected_before_creating_output(tmp_path):
    with pytest.raises(ValueError,match='not both'):new_model(use_time_value_gate=True)
    out=tmp_path/'plan'
    result=subprocess.run([sys.executable,'scripts/run_causal_graph_mpgnn.py','--output',str(out),
        '--time-value-gate','--plan-only'],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode!=0 and not out.exists()

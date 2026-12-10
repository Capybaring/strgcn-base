"""Legacy operator regressions and the current all-data training entry point."""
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
from torch import nn
from models import CausalGraphMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention, DirectedPrefixMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
from test_exen_processed import archive

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    # Legacy causal-path assertions apply to the content/gate controls. Whole
    # segment time summaries are deliberately covered separately.
    kwargs.setdefault('use_temporal_graph',False)
    return CausalGraphMPGNN(num_vars=4, exogenous_var_indices=[0,2,3], hid_dim=8,
                            num_heads=2, dropout=0., **kwargs)


@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('time_decay',[False,True])
def test_batched_attention_reference_chunking_and_gradients(checkpoint,time_decay):
    a=model(checkpoint_messages=checkpoint,receiver_chunk_size=2,attention_score_budget=32,use_time_value_gate=time_decay)
    b=model(attention_backend='reference',receiver_chunk_size=64,use_time_value_gate=time_decay)
    b.load_state_dict(a.state_dict())
    x={k:v.repeat(2,1) for k,v in batch().items()}
    actual,expected=a(**x),b(**x)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    actual.square().sum().backward();expected.square().sum().backward()
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name == other and (p.grad is None) == (q.grad is None),name
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(),name
            torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=2e-3,msg=name)
    if time_decay: assert a.layers[0].rate.grad.abs().sum()>0
    else: assert all(layer.rate is None for layer in a.layers)
    assert not any(isinstance(m,(nn.GRU,nn.GRUCell,nn.LSTM,nn.LSTMCell)) for m in a.modules())
    assert not hasattr(a,'relation') and not hasattr(a,'memory')


def test_time_decay_attention_matches_explicit_logits_and_ignores_future_sources():
    torch.manual_seed(10)
    m=CausalGraphAttention(8,2,0.,2,128,True).double().eval()
    h=torch.randn(1,4,8,dtype=torch.float64)
    times=torch.tensor([[0.,.3,.7,1.]],dtype=torch.float64)
    valid=torch.ones(1,4,dtype=torch.bool);types=torch.randn_like(h)
    static=torch.tensor([[True,False,False,False]])
    q=m.split(m.q(m.norm(h+types))); k=m.split(m.k(m.norm(h+types)));v=m.split(m.v(m.norm(h+types)))
    gap=times[:,:,None]-times[:,None,:]
    age=torch.where(static[:,None],0.,gap.clamp_min(0))
    logits=q@k.transpose(-1,-2)/2.
    logits=logits.masked_fill(~(gap>=0)[:,None],-torch.inf)
    logits=torch.nn.functional.pad(logits,(0,1),value=0.)
    v=torch.nn.functional.pad(v,(0,0,0,1))
    discount=torch.exp(-torch.nn.functional.softplus(m.rate)[None,:,None,None]*age[:,None])
    weights=logits.softmax(-1)*torch.nn.functional.pad(discount,(0,1),value=1.)
    msg=(weights@v).transpose(1,2).reshape_as(h)
    expected=h+m.out(msg);expected=expected+m.ffn(m.ffn_norm(expected))
    actual=m(h,h,times,times,valid,valid,types,types,static)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    changed=h.clone();changed[:,3]+=100
    out=m(changed,changed,times,times,valid,valid,types,types,static)
    torch.testing.assert_close(out[:,:3],actual[:,:3])


def test_no_decay_removes_gap_bias_but_preserves_causal_mask():
    torch.manual_seed(10)
    m=CausalGraphAttention(8,2,0.,2,128,False).double().eval()
    h=torch.randn(1,4,8,dtype=torch.float64)
    times=torch.tensor([[0.,.3,.7,1.]],dtype=torch.float64)
    valid=torch.ones(1,4,dtype=torch.bool);types=torch.randn_like(h)
    static=torch.tensor([[True,False,False,False]])
    q=m.split(m.q(m.norm(h+types)));k=m.split(m.k(m.norm(h+types)));v=m.split(m.v(m.norm(h+types)))
    legal=times[:,:,None]>=times[:,None,:]
    logits=(q@k.transpose(-1,-2)/2.).masked_fill(~legal[:,None],-torch.inf)
    logits=torch.nn.functional.pad(logits,(0,1),value=0.)
    message=(logits.softmax(-1)@torch.nn.functional.pad(v,(0,0,0,1))).transpose(1,2).reshape_as(h)
    expected=h+m.out(message);expected=expected+m.ffn(m.ffn_norm(expected))
    actual=m(h,h,times,times,valid,valid,types,types,static)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    # Changing distances while keeping order and supplied features fixed cannot change no-decay attention.
    torch.testing.assert_close(m(h,h,times*100,times*100,valid,valid,types,types,static),actual)
    changed=h.clone();changed[:,3,0]+=10
    torch.testing.assert_close(m(changed,changed,times,times,valid,valid,types,types,static)[:,:3],actual[:,:3])


def test_decay_toggle_keeps_common_initial_parameters_identical():
    off=model(use_time_value_gate=False);on=model(use_time_value_gate=True)
    off_state,on_state=off.state_dict(),on.state_dict()
    assert set(on_state)-set(off_state)=={'layers.0.rate'}
    for key,value in off_state.items():torch.testing.assert_close(value,on_state[key],rtol=0,atol=0)
    assert not off.protocol()['time_decay'] and on.protocol()['time_decay']


def test_post_softmax_gate_reduces_message_mass_without_renormalizing():
    torch.manual_seed(3)
    m=CausalGraphAttention(8,2,0.,2,128,True).double()
    query=torch.randn(1,1,8,dtype=torch.float64).repeat(1,2,1)
    memory=torch.randn(1,1,8,dtype=torch.float64)
    qt=torch.tensor([[0.,1.]],dtype=torch.float64);mt=torch.tensor([[0.]],dtype=torch.float64)
    qv=torch.ones(1,2,dtype=torch.bool);mv=torch.ones(1,1,dtype=torch.bool)
    captured=[];handle=m.out.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
    m(query,memory,qt,mt,qv,mv,torch.zeros_like(query),torch.zeros_like(memory),~mv)
    torch.testing.assert_close(captured[0][:,1],captured[0][:,0]*.5) # softplus(0)=log(2).
    captured.clear()
    m(query,memory,qt,mt,qv,mv,torch.zeros_like(query),torch.zeros_like(memory),mv)
    torch.testing.assert_close(captured[0][:,1],captured[0][:,0]) # Static sources never discount.
    handle.remove()


def test_post_softmax_gate_dense_reference_gradients():
    torch.manual_seed(19)
    a=CausalGraphAttention(8,2,0.,2,128,True).double();b=copy.deepcopy(a)
    h=torch.randn(1,4,8,dtype=torch.float64,requires_grad=True)
    hh=h.detach().clone().requires_grad_()
    t=torch.tensor([[0.,.2,.6,1.]],dtype=torch.float64);ok=torch.ones(1,4,dtype=torch.bool)
    types=torch.randn_like(h);fixed=torch.tensor([[True,False,False,False]])
    actual=a(h,h,t,t,ok,ok,types,types,fixed)
    q=b.split(b.q(b.norm(hh+types)));k=b.split(b.k(b.norm(hh+types)));v=b.split(b.v(b.norm(hh+types)))
    gap=t[:,:,None]-t[:,None,:]
    scores=q@k.transpose(-1,-2)/math.sqrt(b.head_dim)
    scores=torch.nn.functional.pad(scores.masked_fill(~(gap>=0)[:,None],-torch.inf),(0,1),value=0.)
    alpha=scores.softmax(-1)
    age=torch.where(fixed[:,None,:],0.,gap.clamp_min(0))
    discount=torch.exp(-torch.nn.functional.softplus(b.rate)[None,:,None,None]*age[:,None])
    weighted=alpha*torch.nn.functional.pad(discount,(0,1),value=1.)
    msg=(weighted@torch.nn.functional.pad(v,(0,0,0,1))).transpose(1,2).reshape_as(hh)
    expected=hh+b.out(msg);expected=expected+b.ffn(b.ffn_norm(expected))
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(h.grad,hh.grad,atol=1e-10,rtol=1e-8)
    for p,r in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(p.grad,r.grad,atol=1e-10,rtol=1e-8)


def test_prefix_mpgnn_is_dense_directed_message_mean_and_gradient_equivalent():
    torch.manual_seed(8)
    a=DirectedPrefixMPGNN(8,0.).double();b=copy.deepcopy(a)
    x=torch.randn(2,5,8,dtype=torch.float64,requires_grad=True)
    y=torch.randn(2,4,8,dtype=torch.float64,requires_grad=True)
    xx=x.detach().clone().requires_grad_();yy=y.detach().clone().requires_grad_()
    xt=torch.tensor([[0.,.2,.2,.8,float('inf')],[.1,.4,.5,.9,float('inf')]],dtype=torch.float64)
    yt=torch.tensor([[-.1,.2,.6,1.],[-.1,.2,.6,1.]],dtype=torch.float64)
    hist=torch.tensor([[True,True,True,False,False],[False,False,False,False,False]])
    valid=torch.tensor([[True,True,False,True],[True,True,True,True]])
    tx=torch.randn_like(x);ty=torch.randn_like(y)
    actual=a(y,x,yt,xt,valid,hist,ty,tx)
    legal=hist[:,None,:]&(xt[:,None,:]<=yt[:,:,None])
    messages=b.message(b.source_norm(xx+tx))
    mean=torch.einsum('bys,bsd->byd',legal.double(),messages)/legal.sum(-1).clamp_min(1)[...,None]
    expected=yy+b.update(torch.cat((b.receiver_norm(yy+ty),mean),-1))
    expected=torch.where((valid & legal.any(-1))[...,None],expected,yy)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(x.grad,xx.grad,atol=1e-10,rtol=1e-8)
    torch.testing.assert_close(y.grad,yy.grad,atol=1e-10,rtol=1e-8)
    for p,q in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=1e-10,rtol=1e-8)


def test_no_future_x_to_history_y_but_visible_future_x_affects_later_query():
    m=model().eval();inputs=batch();captured=[]
    handle=m.fusion.register_forward_hook(lambda module,args,out:captured.append(out))
    before=m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,10]=1000.
    after=m(**altered)
    torch.testing.assert_close(captured[0],captured[1])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    handle.remove()
    captured=[];handle=m.layers[0].register_forward_hook(lambda module,args,out:captured.append(out))
    m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][inputs['batch_node_type']==1]+=100
    m(**altered)
    torch.testing.assert_close(captured[0][0::2],captured[1][0::2]) # X never reads Y
    handle.remove()
    values=inputs['batch_value'].clone().requires_grad_()
    m(**dict(inputs,batch_value=values))[:,9].sum().backward()
    assert (values.grad[0,[9,10,11,12]]==0).all()


@pytest.mark.parametrize('layers',[1,3])
def test_history_attention_restores_causal_time_direction(layers):
    m=model(n_layer=layers).eval();inputs=batch();states=[]
    handle=m.layers[-1].register_forward_hook(lambda module,args,out:states.append(out))
    m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,8]+=3.
    m(**altered)
    torch.testing.assert_close(states[0][0,0],states[1][0,0]) # Early history X cannot read later history X.
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,7]+=3.
    m(**altered)
    torch.testing.assert_close(states[0][1,0],states[2][1,0]) # Early history Y cannot read later history Y.
    handle.remove()


@pytest.mark.parametrize('layers',[1,3])
def test_late_history_x_cannot_reach_earlier_y_in_time_constrained_fusion(layers):
    m=model(n_layer=layers).eval();inputs=batch();encoded=[];fused=[]
    handles=[m.layers[-1].register_forward_hook(lambda module,args,out:encoded.append(out)),
             m.fusion.register_forward_hook(lambda module,args,out:fused.append(out))]
    m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,8]+=3. # X at .8, after all historical Y.
    m(**altered)
    torch.testing.assert_close(encoded[0][0,0],encoded[1][0,0]) # Feature attention still cannot read forward in time.
    torch.testing.assert_close(encoded[0][1],encoded[1][1]) # Y encoder never reads X.
    torch.testing.assert_close(fused[0],fused[1]) # X(.8) cannot reach any historical Y(t<=.7).
    for handle in handles:handle.remove()


@pytest.mark.parametrize('layers',[1,3])
def test_history_future_query_preserves_future_prefix_and_sequential_y_query(layers):
    m=model(n_layer=layers).eval();inputs=batch()
    extra=dict(batch_value=[4.,0.],batch_timestamp=[1.05,1.02],batch_var_idx=[0,1],
        batch_node_type=[2,3],batch_pred_mask=[0,1],batch_pad_mask=[1,1])
    inputs={k:torch.cat((v,torch.tensor([extra[k]],dtype=v.dtype)),1) for k,v in inputs.items()}
    memories=[];fused=[];y_queries=[]
    handles=[m.query_x.register_forward_pre_hook(lambda module,args:memories.append(args)),
             m.fusion.register_forward_hook(lambda module,args,out:fused.append(out)),
             m.query_y.register_forward_hook(lambda module,args,out:y_queries.append(out))]
    before=m(**inputs)
    torch.testing.assert_close(memories[0][0],y_queries[0]) # X query starts from the fused Y query.
    visible=memories[0][5]
    assert visible.sum()==7
    assert (memories[0][3][visible]<.9).any() # Historical X is restored to direct query K/V.
    assert (memories[0][3][visible]>=1.).any()
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,13]+=5.
    after=m(**altered)
    torch.testing.assert_close(fused[0],fused[1])
    early_future=(memories[0][3]==1.) & visible
    torch.testing.assert_close(memories[0][1][early_future],memories[1][1][early_future])
    torch.testing.assert_close(before[:,14],after[:,14]) # Y(1.02) cannot read X(1.05), including indirectly.
    assert not torch.allclose(before[:,11],after[:,11])
    for handle in handles:handle.remove()


@pytest.mark.parametrize('no_future',['disabled','absent','no_exogenous'])
def test_history_x_query_remains_active_without_future_x(no_future):
    m=model(include_future_x=no_future!='disabled').eval();inputs=batch();captured=[]
    if no_future=='absent':inputs['batch_pad_mask'][0,10]=0
    if no_future=='no_exogenous':inputs['batch_pad_mask'][0,[0,2,4,6,8,10]]=0
    handle=m.query_x.register_forward_hook(lambda module,args,out:captured.append((args,out)))
    assert torch.isfinite(m(**inputs)).all()
    args,out=captured[0]
    if no_future=='no_exogenous':
        assert not args[5].any()
        torch.testing.assert_close(out,args[0])
    else:
        assert args[5].sum()==5
        assert not torch.allclose(out,args[0]) # Historical X still supplies a direct query path in HistExo.
    handle.remove()


def test_batch_padding_permutation_ties_static_and_query_independence():
    m=model(static_var_indices=[2]).eval();inputs=batch()
    inputs={k:torch.cat((v,v[:,2:3]),1) for k,v in inputs.items()}
    before=m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()}
    altered['batch_value'][:,[8,9,11,12]]=float('nan') # later static copy and unknown labels/pad
    # Later static copies remain known inputs and must be finite under validation.
    altered['batch_value'][:,8]=9999.
    torch.testing.assert_close(m(**altered),before)
    order=torch.randperm(14)
    torch.testing.assert_close(m(**{k:v[:,order] for k,v in inputs.items()}),before[:,order])
    torch.testing.assert_close(m(**{k:v.repeat(2,1) for k,v in inputs.items()}),before.repeat(2,1,1))
    keep=torch.tensor([i for i in range(14) if i!=11])
    torch.testing.assert_close(m(**{k:v[:,keep] for k,v in inputs.items()})[:,9],before[:,9])
    for remove in ([0,2,4,6,8,10,13],list(range(9))+[10,13]):
        missing={k:v.clone() for k,v in inputs.items()};missing['batch_pad_mask'][:,remove]=0
        assert torch.isfinite(m(**missing)).all()
    m=model(include_future_x=False).eval();inputs=batch();before=m(**inputs)
    inputs['batch_value'][0,10]=float('inf');inputs['batch_timestamp'][0,10]=float('nan')
    torch.testing.assert_close(m(**inputs),before)


@pytest.mark.parametrize('dataset',['activity','mimic','physionet','ushcn'])
def test_new_cli_train_validation_test_and_protocol(tmp_path,dataset):
    make_data(tmp_path/'data',dataset,n=5)
    out=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_causal_graph_mpgnn.py','--output',str(out),
        '--datasets',dataset,'--data-root',str(tmp_path/'data'),'--device','cpu','--epochs','1',
        '--batch-size','1','--small-model','--max-samples-per-split','1','--profile-steps','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    metrics=json.loads((out/'FullExo'/dataset/'results/metrics.json').read_text())
    protocol=metrics['protocol']['graph_operator']
    assert not protocol['gru'] and not protocol['lag_relation'] and not protocol['future_x_to_historical_y']
    assert not protocol['feature_prefix_causal'] and not protocol['history_bidirectional']
    assert protocol['direct_historical_x_query'] and protocol['fusion_history_time_constraint']
    assert not protocol['time_decay'] and protocol['time_encoding']
    assert protocol['temporal_graph'] and not protocol['time_value_gate']
    assert protocol['temporal_context_in']=='feature Q/K only; concat-equivalent factored projections'
    assert protocol['time_decay_location']=='none' and not protocol['mpgnn_time_decay']
    assert protocol['static_var_indices']==([0,1,2,3] if dataset=='physionet' else [])
    assert 'BATCH_TIMING' in result.stdout
    assert (out/'FullExo'/dataset/'results/test_y_mask.npy').exists()


@pytest.mark.parametrize('mode',['HistExo','NoExo'])
def test_new_cli_input_modes(tmp_path,mode):
    make_data(tmp_path/'data','activity',n=5);out=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_causal_graph_mpgnn.py','--output',str(out),
        '--datasets','activity','--data-root',str(tmp_path/'data'),'--input-mode',mode,
        '--epochs','1','--batch-size','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    metrics=json.loads((out/mode/'activity/results/metrics.json').read_text())
    assert metrics['protocol']['known_future_exogenous_var_ids']==[]


def test_new_processed_dag_path(tmp_path):
    path,_,_=archive(tmp_path)
    cfg=yaml.safe_load((ROOT/'config/CausalGraphMPGNN/processed/BE.yaml').read_text())
    cfg['global_config']['exen_data_path']=str(path)
    cfg['data_config']['data_processor_params'].update(history_len=7,forecast_len=3,target_names=['Y'],max_windows_per_split=1)
    cfg['model_config']['model_params'].update(hid_dim=8,num_heads=2,dropout=0.)
    cfg['train_config']['trainer_params']['max_epoch_num']=1;cfg['train_config']['batch_size']=1
    config=tmp_path/'config.yaml';config.write_text(yaml.safe_dump(cfg));out=tmp_path/'results'
    result=subprocess.run([sys.executable,'main.py','--config_path',str(config),'--device','cpu',
        '--model_save_dir_path',str(tmp_path/'checkpoints'),'--result_save_dir_path',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    metrics=json.loads((out/'metrics.json').read_text())
    assert metrics['protocol']['primary_space']=='train_standardized'
    assert not metrics['protocol']['graph_operator']['lag_relation']
    assert (out/'test_y_mask.npy').exists()


def test_default_epochs_remain_50(tmp_path):
    for path in (ROOT/'config/CausalGraphMPGNN').glob('*/*.yaml'):
        assert yaml.safe_load(path.read_text())['train_config']['trainer_params']['max_epoch_num']==50
    for launcher in ('python','shell'):
        out=tmp_path/launcher
        if launcher=='python':
            command=[sys.executable,'scripts/run_causal_graph_mpgnn.py','--output',str(out),'--plan-only']
            env=None
        else:
            command=['bash','scripts/run_causal_graph_mpgnn.sh','--device','cpu']
            env={k:v for k,v in os.environ.items() if k not in ('EPOCHS','INPUT_MODE','TIME_VALUE_GATE','TEMPORAL_GRAPH')}
            env.update(PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1')
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
        assert result.returncode==0,result.stdout+result.stderr
        assert not json.loads((out/'manifest.json').read_text())['diagnostic']
        assert json.loads((out/'manifest.json').read_text())['temporal_graph']
        configs=list(out.glob('FullExo/*/config.yaml'))
        assert {path.parent.name for path in configs}=={'activity','mimic','physionet','ushcn'}
        for path in configs:
            assert yaml.safe_load(path.read_text())['train_config']['trainer_params']['max_epoch_num']==50
            assert yaml.safe_load(path.read_text())['model_config']['model_params']['use_temporal_graph']


@pytest.mark.parametrize('decay',[False,True])
def test_time_value_gate_flag_is_saved_in_manifest_and_effective_config(tmp_path,decay):
    out=tmp_path/'plan'
    env={k:v for k,v in os.environ.items() if k not in ('TIME_VALUE_GATE','INPUT_MODE','EPOCHS','TEMPORAL_GRAPH')}
    env.update(PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1',TIME_VALUE_GATE=str(int(decay)),TEMPORAL_GRAPH='0')
    result=subprocess.run(['bash','scripts/run_causal_graph_mpgnn.sh','ushcn','--device','cpu'],
        cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert json.loads((out/'manifest.json').read_text())['time_decay']==decay
    assert json.loads((out/'manifest.json').read_text())['time_value_gate']==decay
    c=yaml.safe_load((out/'FullExo/ushcn/config.yaml').read_text())
    assert c['model_config']['model_params']['use_time_value_gate']==decay
    assert c['train_config']['trainer_params']['max_epoch_num']==50

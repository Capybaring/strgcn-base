"""Bidirectional histories, causal future X, masked-mean MPGNN and CLI tests."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
import yaml
from torch import nn
from models import CausalGraphMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention, DirectedHistoricalMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
from test_exen_processed import archive

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return CausalGraphMPGNN(num_vars=4, exogenous_var_indices=[0,2,3], hid_dim=8,
                            num_heads=2, dropout=0., **kwargs)


@pytest.mark.parametrize('checkpoint',[False,True])
def test_batched_attention_reference_chunking_and_gradients(checkpoint):
    a=model(checkpoint_messages=checkpoint,receiver_chunk_size=2,attention_score_budget=32)
    b=model(attention_backend='reference',receiver_chunk_size=64)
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
    assert a.layers[0].rate.grad.abs().sum()>0
    assert not any(isinstance(m,(nn.GRU,nn.GRUCell,nn.LSTM,nn.LSTMCell)) for m in a.modules())
    assert not hasattr(a,'relation') and not hasattr(a,'memory')


@pytest.mark.parametrize('causal', [False, True])
def test_time_decay_attention_matches_explicit_logits_and_time_direction(causal):
    torch.manual_seed(10)
    m=CausalGraphAttention(8,2,0.,2,128,True).double().eval()
    h=torch.randn(1,4,8,dtype=torch.float64)
    times=torch.tensor([[0.,.3,.7,1.]],dtype=torch.float64)
    valid=torch.ones(1,4,dtype=torch.bool);types=torch.randn_like(h)
    static=torch.tensor([[True,False,False,False]])
    q=m.split(m.q(m.norm(h+types))); k=m.split(m.k(m.norm(h+types)));v=m.split(m.v(m.norm(h+types)))
    gap=times[:,:,None]-times[:,None,:]
    age=torch.where(static[:,None],0.,gap.clamp_min(0) if causal else gap.abs())
    logits=q@k.transpose(-1,-2)/2.-torch.nn.functional.softplus(m.rate)[None,:,None,None]*age[:,None]
    if causal:
        logits=logits.masked_fill(~(gap>=0)[:,None],-torch.inf)
    logits=torch.nn.functional.pad(logits,(0,1),value=0.)
    v=torch.nn.functional.pad(v,(0,0,0,1))
    msg=(logits.softmax(-1)@v).transpose(1,2).reshape_as(h)
    expected=h+m.out(msg);expected=expected+m.ffn(m.ffn_norm(expected))
    actual=m(h,h,times,times,valid,valid,types,types,static,causal=causal)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    changed=h.clone();changed[:,3,0]+=10
    out=m(changed,changed,times,times,valid,valid,types,types,static,causal=causal)
    if causal:
        torch.testing.assert_close(out[:,:3],actual[:,:3])
    else:
        assert not torch.allclose(out[:,:3],actual[:,:3])


def test_history_mpgnn_is_dense_all_history_mean_and_gradient_equivalent():
    torch.manual_seed(8)
    a=DirectedHistoricalMPGNN(8,0.).double();b=copy.deepcopy(a)
    x=torch.randn(2,5,8,dtype=torch.float64,requires_grad=True)
    y=torch.randn(2,4,8,dtype=torch.float64,requires_grad=True)
    xx=x.detach().clone().requires_grad_();yy=y.detach().clone().requires_grad_()
    hist=torch.tensor([[True,True,True,False,False],[False,False,False,False,False]])
    valid=torch.tensor([[True,True,False,True],[True,True,True,True]])
    tx=torch.randn_like(x);ty=torch.randn_like(y)
    actual=a(y,x,valid,hist,ty,tx)
    legal=hist[:,None,:].expand(-1,y.shape[1],-1)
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
    captured=[];handle=m.fusion.register_forward_pre_hook(lambda module,args:captured.append(args[1]))
    m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][inputs['batch_node_type']==1]+=100
    m(**altered)
    torch.testing.assert_close(captured[0],captured[1]) # Historical X never reads Y
    handle.remove()
    values=inputs['batch_value'].clone().requires_grad_()
    m(**dict(inputs,batch_value=values))[:,9].sum().backward()
    assert (values.grad[0,[9,10,11,12]]==0).all()


@pytest.mark.parametrize('layers', [1, 3])
def test_history_is_bidirectional_and_future_never_flows_back(layers):
    m=model(n_layer=layers).eval();inputs=batch();encoded=[];fused=[];future=[]
    handles=[m.fusion.register_forward_pre_hook(lambda module,args:encoded.append((args[0],args[1]))),
             m.fusion.register_forward_hook(lambda module,args,out:fused.append(out)),
             m.query_x.register_forward_pre_hook(lambda module,args:future.append(args[1]))]
    m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()}
    altered['batch_value'][0,8]+=3. # Last historical X can influence FIRST historical X and Y.
    m(**altered)
    assert not torch.allclose(encoded[0][1][:,0],encoded[1][1][:,0])
    torch.testing.assert_close(encoded[0][0],encoded[1][0]) # Within-role encoder stays separate.
    assert not torch.allclose(fused[0][:,0],fused[1][:,0])
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,7]+=3.
    m(**altered)
    assert not torch.allclose(encoded[0][0][:,0],encoded[2][0][:,0])
    torch.testing.assert_close(encoded[0][1],encoded[2][1])
    torch.testing.assert_close(future[0],future[2]) # Future X also never reads Y.
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,10]+=3.
    m(**altered)
    for a,b in zip(encoded[0],encoded[3]):torch.testing.assert_close(a,b)
    torch.testing.assert_close(fused[0],fused[3])
    for handle in handles:handle.remove()


@pytest.mark.parametrize('layers', [1, 3])
def test_future_x_encoding_and_queries_cannot_read_later_future_x(layers):
    m=model(n_layer=layers).eval();inputs=batch()
    extra=dict(batch_value=[4.,0.],batch_timestamp=[1.05,1.02],batch_var_idx=[0,1],
        batch_node_type=[2,3],batch_pred_mask=[0,1],batch_pad_mask=[1,1])
    inputs={k:torch.cat((v,torch.tensor([extra[k]],dtype=v.dtype)),1) for k,v in inputs.items()}
    future=[]
    handle=m.query_x.register_forward_pre_hook(lambda module,args:future.append((args[1],args[3],args[5])))
    before=m(**inputs)
    altered={k:v.clone() for k,v in inputs.items()};altered['batch_value'][0,13]+=5.
    after=m(**altered)
    torch.testing.assert_close(future[0][0][:,0],future[1][0][:,0])
    torch.testing.assert_close(before[:,14],after[:,14]) # Y(1.02) cannot read X(1.05), directly or indirectly.
    assert not torch.allclose(before[:,11],after[:,11])
    torch.testing.assert_close(future[0][1][future[0][2]],torch.tensor([1.,1.05])) # ONLY future X is queried.
    values=inputs['batch_value'].clone().requires_grad_()
    m(**dict(inputs,batch_value=values))[:,14].sum().backward()
    assert values.grad[0,13]==0
    handle.remove()


def test_no_future_x_query_is_identity_and_history_has_no_direct_query_path():
    m=model(include_future_x=False).eval();captured=[]
    handle=m.query_x.register_forward_hook(lambda module,args,out:captured.append((args,out)))
    m(**batch());args,out=captured[0]
    assert args[1].shape[1]==0
    torch.testing.assert_close(out,args[0])
    handle.remove()


def test_mixed_ragged_batch_with_empty_future_or_historical_x_matches_single_samples():
    m=model(n_layer=2).eval();inputs={k:v.repeat(3,1) for k,v in batch().items()}
    inputs['batch_pad_mask'][1,10]=0 # One sample has no future X.
    inputs['batch_pad_mask'][2,[0,2,4,6,8]]=0 # Another has future X but no historical X.
    actual=m(**inputs)
    for i in range(3):
        expected=m(**{k:v[i:i+1] for k,v in inputs.items()})
        torch.testing.assert_close(actual[i:i+1],expected,atol=2e-6,rtol=2e-5)
    actual.square().sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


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
    assert protocol['history_bidirectional'] and protocol['future_x_prefix_causal']
    assert not protocol['direct_historical_x_query'] and not protocol['feature_prefix_causal']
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


@pytest.mark.parametrize('launcher', ['python', 'shell'])
def test_default_epochs_are_50_in_all_templates_and_entrypoints(tmp_path,launcher):
    for path in (ROOT/'config/CausalGraphMPGNN').glob('*/*.yaml'):
        assert yaml.safe_load(path.read_text())['train_config']['trainer_params']['max_epoch_num']==50
    out=tmp_path/'plan'
    if launcher=='python':
        command=[sys.executable,'scripts/run_causal_graph_mpgnn.py','--output',str(out),'--plan-only']
        env=None
    else:
        command=['bash','scripts/run_causal_graph_mpgnn.sh','records','--device','cpu']
        env={k:v for k,v in os.environ.items() if k not in ('EPOCHS','INPUT_MODE')}
        env.update(PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1')
    result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert not json.loads((out/'manifest.json').read_text())['diagnostic']
    configs=list(out.glob('FullExo/*/config.yaml'))
    assert len(configs)==4
    for path in configs:
        assert yaml.safe_load(path.read_text())['train_config']['trainer_params']['max_epoch_num']==50

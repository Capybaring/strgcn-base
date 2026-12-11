"""Three-stream prefix MPGNN math, directions, modes and full CLI training."""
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
from models import TripleMPGNN
from models.STRGCN.TripleMPGNN import RolePrefixMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention, DirectedPrefixMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
from test_exen_processed import archive

ROOT=Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return TripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,dropout=0.,**kwargs)


def test_role_mpgnns_match_dense_causal_means_and_parameter_gradients():
    torch.manual_seed(9)
    a=RolePrefixMPGNN(8,0.).double();b=copy.deepcopy(a)
    h=torch.randn(4,5,8,dtype=torch.float64,requires_grad=True)
    hh=h.detach().clone().requires_grad_();types=torch.randn_like(h)
    times=torch.tensor([[0.,.2,.2,.9,0.],[.1,.3,.8,0.,0.],
                        [.2,.4,.5,.6,.8],[.1,.1,.7,.9,0.]],dtype=torch.float64)
    valid=torch.tensor([[1,1,1,1,0],[1,1,1,0,0],[1,1,1,1,1],[1,1,1,1,0]],dtype=torch.bool)
    static=torch.zeros_like(valid);static[0,0]=True
    actual=a(h,h,times,times,valid,valid,types,types,static,static)
    outputs=[]
    for role,op in [(0,b.x),(1,b.y)]:
        rows=slice(role,None,2);v=valid[rows];t=times[rows];q=hh[rows];ty=types[rows]
        legal=v[:,None,:]&(t[:,None,:]<=t[:,:,None])
        messages=op.message(op.source_norm(q+ty))
        mean=legal.double()@messages/legal.sum(-1).clamp_min(1)[...,None]
        updated=q+op.update(torch.cat([op.receiver_norm(q+ty),mean],-1))
        active=v&legal.any(-1)&~static[rows]
        outputs.append(torch.where(active[...,None],updated,q))
    expected=torch.stack(outputs,1).flatten(0,1)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(h.grad,hh.grad,atol=1e-11,rtol=1e-9)
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other and p.grad is not None
        torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-9,msg=name)


def test_three_mpgnns_are_independent_and_attention_exists_only_in_queries():
    m=model();p=m.protocol()
    assert sum(isinstance(x,DirectedPrefixMPGNN) for x in m.modules())==3
    assert sum(isinstance(x,CausalGraphAttention) for x in m.modules())==2
    assert isinstance(m.query_y,CausalGraphAttention) and isinstance(m.query_x,CausalGraphAttention)
    assert not p['feature_attention'] and not p['feature_parameter_sharing']
    assert p['mpgnn_operator_count']==3 and p['query_attention_blocks']==2
    assert not p['dcf_lag'] and not p['time_decay'] and m.lag_estimator is None
    assert p['prefix_causal'] and not any(isinstance(x,(nn.GRU,nn.GRUCell)) for x in m.modules())
    assert not ({id(p) for p in m.layers[0].x.parameters()} & {id(p) for p in m.layers[0].y.parameters()})
    with pytest.raises(ValueError,match='no time-decay'):model(use_time_decay=True)


@pytest.mark.parametrize('depth',[1,3])
def test_feature_and_fusion_causality_future_x_visibility_and_role_isolation(depth):
    m=model(n_layer=depth).eval();x=batch();features=[];fused=[]
    handles=[m.layers[-1].register_forward_hook(lambda module,args,out:features.append(out)),
             m.fusion.register_forward_hook(lambda module,args,out:fused.append(out))]
    before=m(**x)
    changed={k:v.clone() for k,v in x.items()};changed['batch_value'][0,10]+=100.
    after=m(**changed)
    torch.testing.assert_close(features[0][0,:5],features[1][0,:5])
    torch.testing.assert_close(fused[0],fused[1])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    changed={k:v.clone() for k,v in x.items()};changed['batch_value'][0,8]+=20. # X(.8), after every historical Y.
    m(**changed)
    torch.testing.assert_close(features[0][0,0],features[2][0,0])
    torch.testing.assert_close(fused[0],fused[2])
    changed={k:v.clone() for k,v in x.items()};changed['batch_value'][0,7]+=20.
    m(**changed)
    torch.testing.assert_close(features[0][1,0],features[3][1,0])
    torch.testing.assert_close(features[0][0],features[3][0]) # X never reads Y in feature extraction.
    for handle in handles:handle.remove()


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode):
    m=model(include_future_x=mode=='FullExo',static_var_indices=[2]).eval();x=batch()
    if mode=='NoExo':x['batch_pad_mask'][0,[0,2,4,6,8,10]]=0
    before=m(**x);perm=torch.randperm(13)
    torch.testing.assert_close(m(**{k:v[:,perm] for k,v in x.items()}),before[:,perm])
    changed={k:v.clone() for k,v in x.items()}
    changed['batch_value'][0,8]=9999. # Later static duplicate.
    changed['batch_value'][x['batch_node_type']==3]=float('nan')
    if mode!='FullExo':changed['batch_value'][0,10]=float('nan')
    torch.testing.assert_close(m(**changed),before)
    other={k:v.clone() for k,v in x.items()}
    other['batch_value']=other['batch_value']*.7+1
    other['batch_pad_mask'][0,2]=0
    together=m(**{k:torch.cat([x[k],other[k]],0) for k in x})
    torch.testing.assert_close(together[:1],before)
    torch.testing.assert_close(together[1:],m(**other))
    values=x['batch_value'].clone().requires_grad_()
    m(**dict(x,batch_value=values))[:,9].sum().backward()
    assert torch.isfinite(values.grad).all()
    assert (values.grad[0,[9,10,11,12]]==0).all()
    for name,p in m.named_parameters():
        if p.grad is not None:assert torch.isfinite(p.grad).all(),name


@pytest.mark.parametrize('dataset',['activity','mimic','physionet','ushcn'])
def test_four_record_datasets_train_validate_test_and_export(tmp_path,dataset):
    make_data(tmp_path/'data',dataset,n=5);out=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_triple_mpgnn.py','--output',str(out),
        '--datasets',dataset,'--data-root',str(tmp_path/'data'),'--epochs','1','--small-model',
        '--batch-size','1','--max-samples-per-split','1','--profile-steps','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    metrics=json.loads((out/'FullExo'/dataset/'results/metrics.json').read_text())
    p=metrics['protocol']['graph_operator']
    assert metrics['protocol']['model_name']=='TripleMPGNN'
    assert p['mpgnn_operator_count']==3 and not p['dcf_lag'] and not p['time_decay']
    assert p['static_var_indices']==([0,1,2,3] if dataset=='physionet' else [])
    assert (out/'FullExo'/dataset/'results/test_y_mask.npy').exists()
    assert 'BATCH_TIMING' in result.stdout


@pytest.mark.parametrize('mode',['HistExo','NoExo'])
def test_input_modes_complete_cli_training(tmp_path,mode):
    make_data(tmp_path/'data','activity',n=5);out=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_triple_mpgnn.py','--output',str(out),
        '--datasets','activity','--data-root',str(tmp_path/'data'),'--input-mode',mode,
        '--epochs','1','--small-model','--batch-size','1','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    p=json.loads((out/mode/'activity/results/metrics.json').read_text())['protocol']
    assert p['known_future_exogenous_var_ids']==[]
    assert p['use_exogenous']==(mode!='NoExo')


def test_processed_dataset_integration(tmp_path):
    path,_,_=archive(tmp_path)
    c=yaml.safe_load((ROOT/'config/TripleMPGNN/processed/BE.yaml').read_text())
    c['global_config']['exen_data_path']=str(path)
    c['data_config']['data_processor_params'].update(history_len=7,forecast_len=3,target_names=['Y'],max_windows_per_split=1)
    c['model_config']['model_params'].update(hid_dim=8,num_heads=2,dropout=0.)
    c['train_config']['trainer_params']['max_epoch_num']=1;c['train_config']['batch_size']=1
    config=tmp_path/'config.yaml';config.write_text(yaml.safe_dump(c));out=tmp_path/'results'
    result=subprocess.run([sys.executable,'main.py','--config_path',str(config),'--device','cpu',
        '--model_save_dir_path',str(tmp_path/'weights'),'--result_save_dir_path',str(out)],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    p=json.loads((out/'metrics.json').read_text())['protocol']
    assert p['primary_space']=='train_standardized' and p['model_name']=='TripleMPGNN'
    assert p['graph_operator']['mpgnn_operator_count']==3


@pytest.mark.parametrize('entry',['shell','python'])
def test_defaults_are_four_datasets_50_epochs_dcf_off_and_independent_configs(tmp_path,entry):
    out=tmp_path/'plan'
    env={k:v for k,v in os.environ.items() if k not in ('INPUT_MODE','TIME_DECAY','LAG_DCF','EPOCHS')}
    env.update(PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1')
    command=['bash','scripts/run_triple_mpgnn.sh','--device','cpu'] if entry=='shell' else [
        sys.executable,'scripts/run_triple_mpgnn.py','--output',str(out),'--plan-only']
    result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    p=json.loads((out/'manifest.json').read_text())
    assert p['model']=='TripleMPGNN' and not p['dcf_lag'] and not p['time_decay']
    assert p['strict_prefix_causal'] and not p['diagnostic']
    paths=list(out.glob('FullExo/*/config.yaml'))
    assert {p.parent.name for p in paths}=={'activity','mimic','physionet','ushcn'}
    for path in paths:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_name']=='TripleMPGNN'
        assert not c['model_config']['model_params']['use_dcf_lag']
        assert c['train_config']['trainer_params']['max_epoch_num']==50


def test_optional_dcf_only_changes_fusion_and_cannot_enable_attention_decay():
    m=model(use_dcf_lag=True,dcf_min_pairs=1,dcf_min_observations=2,dcf_bins=3)
    assert m.protocol()['dcf_lag'] and not m.protocol()['feature_attention']
    assert torch.isfinite(m(**batch())).all()

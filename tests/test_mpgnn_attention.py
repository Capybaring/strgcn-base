"""TripleMPGNN features with ONLY the fusion changed to causal attention."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from models import MPGNNAttention, TripleMPGNN
from models.STRGCN.MPGNNAttention import HistoricalGraphAttentionFusion
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention, DirectedPrefixMPGNN
import test_triple_mpgnn as triple_checks
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
from test_exen_processed import archive

ROOT=Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return MPGNNAttention(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,dropout=0.,**kwargs)


@pytest.mark.parametrize('checkpoint',[False,True])
def test_fusion_matches_explicit_causal_attention_and_backward(checkpoint):
    torch.manual_seed(8)
    a=HistoricalGraphAttentionFusion(dim=8,heads=2,dropout=0.,chunk_size=2,
        score_budget=32,backend='sdpa',checkpoint_attention=checkpoint).double()
    b=copy.deepcopy(a);op=b.attention
    x=torch.randn(2,5,8,dtype=torch.float64,requires_grad=True)
    y=torch.randn(2,3,8,dtype=torch.float64,requires_grad=True)
    xx=x.detach().clone().requires_grad_();yy=y.detach().clone().requires_grad_()
    xt=torch.tensor([[0.,.2,.7,.9,float('inf')]]*2,dtype=torch.float64)
    yt=torch.tensor([[.1,.6,.8]]*2,dtype=torch.float64)
    hx=torch.tensor([[1,1,1,0,0],[0,0,0,0,0]],dtype=torch.bool)
    valid=torch.ones(2,3,dtype=torch.bool);valid[0,1]=False
    tx=torch.randn_like(x);ty=torch.randn_like(y)
    actual=a(y,x,yt,xt,valid,hx,ty,tx)
    q=op.split(op.q(op.norm(yy+ty)));k=op.split(op.k(op.norm(xx+tx)));v=op.split(op.v(op.norm(xx+tx)))
    legal=hx[:,None,:]&(xt[:,None,:]<=yt[:,:,None])
    scores=(q@k.transpose(-1,-2)/2.).masked_fill(~legal[:,None],-torch.inf)
    scores=F.pad(scores,(0,1),value=0.)
    message=(scores.softmax(-1)@F.pad(v,(0,0,0,1))).transpose(1,2).reshape_as(y)
    updated=yy+op.out(message);updated=updated+op.ffn(op.ffn_norm(updated))
    expected=torch.where((valid&legal.any(-1))[...,None],updated,yy)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(x.grad,xx.grad,atol=1e-11,rtol=1e-9)
    torch.testing.assert_close(y.grad,yy.grad,atol=1e-11,rtol=1e-9)
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name==other
        torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-9,msg=name)


def test_structure_has_two_feature_mpgnns_and_one_fusion_attention_without_relations():
    m=model();p=m.protocol()
    assert sum(isinstance(x,DirectedPrefixMPGNN) for x in m.modules())==2
    assert sum(isinstance(x,CausalGraphAttention) for x in m.modules())==3
    assert not any(isinstance(x,(nn.GRU,nn.GRUCell,nn.LSTM,nn.LSTMCell)) for x in m.modules())
    assert m.lag_estimator is None and not hasattr(m,'relation')
    assert p['graph_attention_fusion'] and p['mpgnn_operator_count']==2 and p['query_attention_blocks']==2
    assert not p['gru'] and not p['dcf_lag'] and not p['lag_relation'] and not p['time_decay']
    assert not p['neural_relation_matrix'] and p['lag_matrix'] is None
    with pytest.raises(ValueError,match='neither DCF'):model(use_dcf_lag=True)
    with pytest.raises(ValueError,match='neither DCF'):model(use_time_decay=True)


@pytest.mark.parametrize('depth',[1,3])
def test_time_directions_and_role_isolation_match_triple(monkeypatch,depth):
    monkeypatch.setattr(triple_checks,'model',model)
    triple_checks.test_feature_and_fusion_causality_future_x_visibility_and_role_isolation(depth)


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_static_padding_gradients_and_input_modes(monkeypatch,mode):
    monkeypatch.setattr(triple_checks,'model',model)
    triple_checks.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_feature_encoder_is_identical_to_triple_and_noexo_matches_after_copying_common_weights():
    hybrid=model().eval();triple=triple_checks.model().eval()
    for name,p in hybrid.layers.named_parameters():
        torch.testing.assert_close(p,dict(triple.layers.named_parameters())[name],atol=0,rtol=0)
    # Operators use different initial parameter draws, so explicitly compare
    # the unchanged components with matched weights, excluding only fusion.
    common={name:p for name,p in triple.state_dict().items() if not name.startswith('fusion.')}
    result=hybrid.load_state_dict(common,strict=False)
    assert not result.unexpected_keys and all(k.startswith('fusion.') for k in result.missing_keys)
    x=batch();x['batch_pad_mask'][0,[0,2,4,6,8,10]]=0
    torch.testing.assert_close(hybrid(**x),triple(**x))


@pytest.mark.parametrize('dataset,mode',[('activity','FullExo'),('mimic','FullExo'),
    ('physionet','FullExo'),('ushcn','FullExo'),('activity','HistExo'),('activity','NoExo')])
def test_record_cli_train_validation_test_and_export(tmp_path,dataset,mode):
    make_data(tmp_path/'data',dataset,n=5);out=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_mpgnn_attention.py','--output',str(out),
        '--datasets',dataset,'--input-mode',mode,'--data-root',str(tmp_path/'data'),
        '--epochs','1','--small-model','--max-samples-per-split','1','--batch-size','1','--profile-steps','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    p=json.loads((out/mode/dataset/'results/metrics.json').read_text())['protocol']
    assert p['model_name']=='MPGNNAttention' and p['graph_operator']['graph_attention_fusion']
    assert p['graph_operator']['static_var_indices']==([0,1,2,3] if dataset=='physionet' else [])
    assert not p['graph_operator']['dcf_lag'] and not p['graph_operator']['gru']
    assert (out/mode/dataset/'results/test_y_mask.npy').exists() and 'BATCH_TIMING' in result.stdout


def test_processed_cli_training_and_protocol(tmp_path):
    path,_,_=archive(tmp_path)
    c=yaml.safe_load((ROOT/'config/MPGNNAttention/processed/BE.yaml').read_text())
    c['global_config']['exen_data_path']=str(path)
    c['data_config']['data_processor_params'].update(history_len=7,forecast_len=3,target_names=['Y'],max_windows_per_split=1)
    c['model_config']['model_params'].update(hid_dim=8,num_heads=2,dropout=0.)
    c['train_config']['trainer_params']['max_epoch_num']=1;c['train_config']['batch_size']=1
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(c));out=tmp_path/'results'
    r=subprocess.run([sys.executable,'main.py','--config_path',str(path),'--device','cpu',
        '--model_save_dir_path',str(tmp_path/'weights'),'--result_save_dir_path',str(out)],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert r.returncode==0,r.stdout+r.stderr
    p=json.loads((out/'metrics.json').read_text())['protocol']
    assert p['primary_space']=='train_standardized' and p['graph_operator']['graph_attention_fusion']


@pytest.mark.parametrize('entry',['python','shell'])
def test_four_dataset_defaults_50_epochs_ushcn192_and_no_time_or_relation_modules(tmp_path,entry):
    out=tmp_path/'plan'
    env={k:v for k,v in os.environ.items() if k not in ('INPUT_MODE','BATCH_SIZE','LAG_DCF','TIME_DECAY','EPOCHS')}
    env.update(PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1')
    command=['bash','scripts/run_mpgnn_attention.sh','--device','cpu'] if entry=='shell' else [
        sys.executable,'scripts/run_mpgnn_attention.py','--output',str(out),'--plan-only']
    r=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stdout+r.stderr
    p=json.loads((out/'manifest.json').read_text())
    assert p['model']=='MPGNNAttention' and p['architecture_version']=='mpgnn_attention_v1'
    assert not p['dcf_lag'] and not p['time_decay'] and p['strict_prefix_causal']
    configs=list(out.glob('FullExo/*/config.yaml'))
    assert {p.parent.name for p in configs}=={'activity','mimic','physionet','ushcn'}
    for path in configs:
        c=yaml.safe_load(path.read_text());t=c['train_config'];params=c['model_config']['model_params']
        assert t['batch_size']==(192 if path.parent.name=='ushcn' else 32)
        assert t['trainer_params']['max_epoch_num']==50
        assert not params['use_dcf_lag'] and not params['use_time_decay']

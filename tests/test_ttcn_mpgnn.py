"""Causal TTCN math, boundaries, model information flow and multiseed CLI."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
import yaml
from models import TTCNMPGNN
from models.STRGCN.TTCNMPGNN import CausalTTCN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
import test_triple_mpgnn as baseline

ROOT=Path(__file__).resolve().parents[1]


def test_prefix_ttcn_matches_explicit_causal_filters_and_gradients():
    torch.manual_seed(17)
    a=CausalTTCN(4,.5,0.).double();b=copy.deepcopy(a)
    h=torch.randn(2,7,4,dtype=torch.double,requires_grad=True)
    hh=h.detach().clone().requires_grad_()
    values=torch.randn(2,7,dtype=torch.double,requires_grad=True)
    vv=values.detach().clone().requires_grad_()
    t=torch.tensor([[.1,.1,.2,.3,.5,.7,.8],[.1,.2,.4,.5,.6,.6,.9]],dtype=torch.double)
    var=torch.tensor([[0,0,1,0,0,1,0],[2,2,0,0,2,2,0]])
    valid=torch.ones_like(var,dtype=torch.bool);valid[0,-1]=False
    static=torch.zeros_like(valid);static[1,2]=True
    actual=a(h,t,valid,var,values,static)
    bins=(t/.5).floor();phase=((t-bins*.5)/.5)[...,None]
    inputs=torch.cat((vv[...,None],b.linear_time(phase),b.periodic_time(phase).sin()),-1)
    logits=(8*torch.tanh(b.filter(inputs)/8)).reshape(2,7,4,9)
    result=[]
    for row in range(2):
        outputs=[]
        for i in range(7):
            legal=valid[row]&(var[row]==var[row,i])&(bins[row]==bins[row,i])&(t[row]<=t[row,i])
            pooled=(logits[row,legal].softmax(0)*inputs[row,legal,None,:]).sum((0,2))
            outputs.append(hh[row,i] if not valid[row,i] or static[row,i] else hh[row,i]+b.out((pooled+b.bias).relu()))
        result.append(torch.stack(outputs))
    expected=torch.stack(result)
    torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-9)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(h.grad,hh.grad)
    torch.testing.assert_close(values.grad,vv.grad,atol=1e-10,rtol=1e-8)
    for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=1e-10,rtol=1e-8,msg=name)


def model(**kw):
    torch.manual_seed(47)
    return TTCNMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,dropout=0.,**kw)


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_modes_static_padding_permutation_and_label_gradients(monkeypatch,mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_future_x_never_enters_history_fusion():
    m=model(ttcn_window_size=2.).eval();x=batch();captured=[]
    handle=m.fusion.register_forward_hook(lambda module,args,out:captured.append(out))
    before=m(**x)
    changed={k:v.clone() for k,v in x.items()};changed['batch_value'][0,10]+=100
    after=m(**changed)
    torch.testing.assert_close(captured[0],captured[1]);torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    handle.remove()


def test_three_seed_plan(tmp_path):
    out=tmp_path/'plan'
    env=dict(os.environ,PYTHON=sys.executable,DRY_RUN='1',RUN_DIR=str(out),JOBS='3',INPUT_MODE='FullExo',EPOCHS='50')
    r=subprocess.run(['bash','scripts/run_ttcn_mpgnn_multiseed.sh','records','--device','cuda:0'],
                     cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert r.returncode==0,r.stdout+r.stderr
    configs=list(out.glob('seed_*/FullExo/*/config.yaml'));assert len(configs)==12
    for path in configs:
        c=yaml.safe_load(path.read_text());params=c['model_config']['model_params']
        assert c['model_config']['model_name']=='TTCNMPGNN'
        assert not params['use_dcf_lag'] and not params['use_time_decay']
        assert params['ttcn_window_size']>0
        assert c['train_config']['batch_size']==(192 if path.parent.name=='ushcn' else 32)
        assert c['train_config']['random_seed']==int(path.parents[2].name.split('_')[1])


@pytest.mark.parametrize('dataset',['activity','mimic','physionet','ushcn'])
def test_three_seed_record_training(tmp_path,dataset):
    make_data(tmp_path/'data',dataset,n=5);out=tmp_path/'run'
    r=subprocess.run([sys.executable,'scripts/run_ttcn_mpgnn_multiseed.py','--output',str(out),
        '--data-root',str(tmp_path/'data'),'--datasets',dataset,'--device','cpu',
        '--epochs','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=150)
    assert r.returncode==0,r.stdout+r.stderr+'\n'.join(p.read_text()[-2000:] for p in out.glob('seed_*.log'))
    assert json.loads((out/'summary_mean_std.json').read_text())[0]['complete']
    for seed in [2025,2026,2027]:
        p=json.loads((out/f'seed_{seed}'/'FullExo'/dataset/'results/metrics.json').read_text())['protocol']['graph_operator']
        assert p['mpgnn_operator_count']==1 and p['query_attention_blocks']==2
        assert not p['time_decay'] and not p['dcf_lag']

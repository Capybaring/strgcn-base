"""Temporal features, parallel role MPGNNs and final directed fusion."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F
import yaml

from models import TemporalTripleMPGNN
from models.STRGCN.TemporalAttentionMPGNN import LateVariablePrefixMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
import test_triple_mpgnn as baseline

ROOT=Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],
        hid_dim=8,num_heads=2,dropout=0.,**kwargs)


def test_three_independent_mpgnns_and_dense_pipeline_gradients():
    a=model().double();b=copy.deepcopy(a)
    assert sum(isinstance(m,LateVariablePrefixMPGNN) for m in a.modules())==3
    assert not ({id(p) for p in a.within_x.parameters()} & {id(p) for p in a.within_y.parameters()})
    x=torch.randn(1,4,8,dtype=torch.double,requires_grad=True)
    y=torch.randn(1,3,8,dtype=torch.double,requires_grad=True)
    xx=x.detach().clone().requires_grad_();yy=y.detach().clone().requires_grad_()
    xt=torch.tensor([[.1,.2,.6,1.]],dtype=torch.double)
    yt=torch.tensor([[.2,.4,.8]],dtype=torch.double)
    xv=torch.tensor([[1,1,1,0]],dtype=torch.bool);yv=torch.ones(1,3,dtype=torch.bool)
    xi=torch.tensor([[0,2,0,2]]);yi=torch.ones(1,3,dtype=torch.long)
    tx=torch.randn_like(x);ty=torch.randn_like(y)
    actual,actual_x=a.fuse_features(y,x,yt,xt,yv,xv,ty,tx,None,yi,xi)
    def dense(op,y,x,yt,xt,yv,xv,ty,tx):
        msg=op.message(op.source_norm(x+F.pad(tx,(0,8))))
        legal=xv[:,None,:] & (xt[:,None,:]<=yt[:,:,None])
        mean=legal.double()@msg/legal.sum(-1).clamp_min(1)[...,None]
        delta=op.update(torch.cat((op.receiver_norm(y+F.pad(ty,(0,8))),mean),-1))
        base=op.residual(y)
        return torch.where((yv & legal.any(-1))[...,None],base+delta,base)
    ex,ey=b.variable(xi),b.variable(yi)
    cx,cy=torch.cat((xx,ex),-1),torch.cat((yy,ey),-1)
    nx=dense(b.within_x,cx,cx,xt,xt,torch.ones_like(xv),torch.ones_like(xv),tx,tx)
    ny=dense(b.within_y,cy,cy,yt,yt,yv,yv,ty,ty)
    cx,cy=torch.cat((nx,ex),-1),torch.cat((ny,ey),-1)
    expected=dense(b.fusion,cy,cx,yt,xt,yv,xv,ty,tx)
    expected_x=b.x_memory(cx)
    torch.testing.assert_close(actual,expected);torch.testing.assert_close(actual_x,expected_x)
    (actual.square().sum()+actual_x.square().sum()).backward()
    (expected.square().sum()+expected_x.square().sum()).backward()
    torch.testing.assert_close(x.grad,xx.grad);torch.testing.assert_close(y.grad,yy.grad)
    for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,msg=name)


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_modes_static_padding_labels_and_permutation(monkeypatch,mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_cross_variable_role_updates_and_future_isolation():
    m=model().eval();xs=[];ys=[];fused=[]
    handles=[
        m.within_x.register_forward_hook(lambda mod,args,out:xs.append(out.detach().clone())),
        m.within_y.register_forward_hook(lambda mod,args,out:ys.append(out.detach().clone())),
        m.fusion.register_forward_hook(lambda mod,args,out:fused.append(out.detach().clone()))]
    before=m(**batch())
    changed=batch();changed['batch_value'][0,4]+=50 # variable2 at .4 -> variable0 at .6
    m(**changed)
    assert not torch.allclose(xs[0][:,3],xs[1][:,3])
    torch.testing.assert_close(ys[0],ys[1])
    changed=batch();changed['batch_value'][0,10]+=100 # futureX at 1.0
    after=m(**changed)
    torch.testing.assert_close(fused[0],fused[2])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    # Historical Y before the changed X does not see it even through X-X.
    torch.testing.assert_close(fused[0][:,:2],fused[1][:,:2])
    for h in handles:h.remove()
    assert m.protocol()['mpgnn_operator_count']==3


def test_new_shell_plans_all_seeds_and_datasets(tmp_path):
    out=tmp_path/'plan'
    env=dict(os.environ,PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1',JOBS='1')
    p=subprocess.run(['bash','scripts/run_temporal_triple_mpgnn_multiseed.sh','records','--device','cuda:2'],
        cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert p.returncode==0,p.stdout+p.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['mpgnn_operator_count']==3 and manifest['jobs']==1 and manifest['device']=='cuda:2'
    configs=list(out.glob('seed_*/FullExo/*/config.yaml'));assert len(configs)==12
    for path in configs:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_name']=='TemporalTripleMPGNN'
        assert c['train_config']['batch_size']==(192 if path.parent.name=='ushcn' else 32)
        assert c['train_config']['random_seed']==int(path.parents[2].name.split('_')[1])
        assert c['train_config']['trainer_params']['max_epoch_num']==50


def test_three_seeds_four_datasets_training(tmp_path):
    for d in ['activity','mimic','physionet','ushcn']:make_data(tmp_path/'data',d,n=5)
    out=tmp_path/'train'
    p=subprocess.run([sys.executable,'scripts/run_temporal_triple_mpgnn_multiseed.py',
        '--output',str(out),'--data-root',str(tmp_path/'data'),'--device','cpu',
        '--epochs','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=200)
    logs='\n'.join(x.read_text()[-2000:] for x in out.glob('seed_*.log'))
    assert p.returncode==0,p.stdout+p.stderr+logs
    assert all(row['complete'] for row in json.loads((out/'summary_mean_std.json').read_text()))
    for path in out.glob('seed_*/FullExo/*/results/metrics.json'):
        protocol=json.loads(path.read_text())['protocol']['graph_operator']
        assert protocol['mpgnn_operator_count']==3 and protocol['within_role_mpgnn']

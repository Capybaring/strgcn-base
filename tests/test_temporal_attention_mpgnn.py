"""Temporal QKV math, variable/causal isolation, late identity and serial queue."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from models import TemporalAttentionMPGNN
from models.STRGCN.TemporalAttentionMPGNN import VariableTemporalAttention, LateVariablePrefixMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
import test_triple_mpgnn as baseline

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return TemporalAttentionMPGNN(num_vars=4, exogenous_var_indices=[0,2,3],
        hid_dim=8, num_heads=2, dropout=0., **kwargs)


@pytest.mark.parametrize('checkpoint', [False, True])
def test_temporal_sdpa_matches_explicit_qkv_and_gradients(checkpoint):
    torch.manual_seed(8)
    a = VariableTemporalAttention(8,2,0.,2,128,checkpoint_attention=checkpoint).double()
    b = copy.deepcopy(a)
    z = torch.randn(2,5,8,dtype=torch.double,requires_grad=True)
    zz = z.detach().clone().requires_grad_()
    t = torch.tensor([[.1,.2,.2,.8,0.],[.3,.3,.5,0.,0.]],dtype=torch.double)
    valid = torch.tensor([[1,1,1,1,0],[1,1,1,0,0]],dtype=torch.bool)
    fixed = torch.zeros_like(valid);fixed[0,0]=True
    actual = a(z,t,valid,fixed)
    def split(x):return x.reshape(2,5,2,4).transpose(1,2)
    q,k,v = (split(op(zz)) for op in (b.q,b.k,b.v))
    legal = valid[:,None,:] & (t[:,None,:]<=t[:,:,None])
    legal = torch.where(valid[:,:,None],legal,valid[:,None,:])
    weights = (q@k.transpose(-1,-2)/math.sqrt(4)).masked_fill(~legal[:,None],-torch.inf).softmax(-1)
    message = (weights@v).transpose(1,2).reshape(2,5,8)
    out = zz+b.out(message);out = out+b.ffn(b.norm(out))
    expected = torch.where((valid & ~fixed)[...,None],out,zz)
    torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-9)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(z.grad,zz.grad)
    for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=1e-10,rtol=1e-8,msg=name)


def test_fusion_concat_prefix_matches_dense_legal_mean_and_gradients():
    torch.manual_seed(11)
    a = LateVariablePrefixMPGNN(4,0.).double();b=copy.deepcopy(a)
    x=torch.randn(2,5,8,dtype=torch.double,requires_grad=True)
    y=torch.randn(2,4,8,dtype=torch.double,requires_grad=True)
    xx=x.detach().clone().requires_grad_();yy=y.detach().clone().requires_grad_()
    xt=torch.tensor([[.1,.2,.2,.8,float('inf')],[.1,.4,.7,.9,float('inf')]],dtype=torch.double)
    yt=torch.tensor([[0.,.2,.6,1.],[.1,.5,.8,1.]],dtype=torch.double)
    xv=torch.tensor([[1,1,1,0,0],[1,1,1,1,0]],dtype=torch.bool)
    yv=torch.ones(2,4,dtype=torch.bool);yv[1,-1]=False
    ty=torch.randn(2,4,4,dtype=torch.double);tx=torch.randn(2,5,4,dtype=torch.double)
    actual=a(y,x,yt,xt,yv,xv,ty,tx)
    messages=b.message(b.source_norm(xx+torch.nn.functional.pad(tx,(0,4))))
    legal=xv[:,None,:] & (xt[:,None,:]<=yt[:,:,None])
    mean=legal.double()@messages/legal.sum(-1).clamp_min(1)[...,None]
    update=b.update(torch.cat((b.receiver_norm(yy+torch.nn.functional.pad(ty,(0,4))),mean),-1))
    base=b.residual(yy)
    expected=torch.where((yv & legal.any(-1))[...,None],base+update,base)
    torch.testing.assert_close(actual,expected)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(x.grad,xx.grad);torch.testing.assert_close(y.grad,yy.grad)
    for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,msg=name)


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_modes_static_padding_permutation_labels_and_batch_isolation(monkeypatch,mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_encoder_formula_and_variable_identity_is_only_used_after_attention():
    m=model().eval();values=torch.randn(2,5);t=torch.rand(2,5)
    ids=torch.randint(0,4,(2,5));static=torch.zeros_like(ids,dtype=torch.bool)
    torch.testing.assert_close(m.encode_nodes(values,t,ids,static),
                               m.encoder(values[...,None])+m.time(t))
    features=[];original=m.encode_features
    def capture(*args):
        out=original(*args);features.append(out.detach().clone());return out
    m.encode_features=capture
    before=m(**batch())
    with torch.no_grad():m.variable.weight.add_(torch.randn_like(m.variable.weight)*3)
    after=m(**batch())
    torch.testing.assert_close(features[0],features[1])
    assert not torch.allclose(before,after)
    assert m.fusion.message[0].in_features==16 and m.fusion.message[0].out_features==8
    assert m.protocol()['variable_embedding_scope'].startswith('after temporal attention')


def test_temporal_features_do_not_mix_variables_roles_or_later_points():
    m=model().eval()
    h=torch.randn(2,5,8);t=torch.tensor([[.1,.2,.3,.4,.5]]*2)
    var=torch.tensor([[0,2,0,2,0],[1,1,1,1,1]])
    valid=torch.ones(2,5,dtype=torch.bool);static=torch.zeros_like(valid)
    zeros=torch.zeros_like(h);values=torch.zeros_like(t)
    before=m.encode_features(h,t,valid,zeros,static,var,values)
    changed=h.clone();changed[0,1]+=100
    after=m.encode_features(changed,t,valid,zeros,static,var,values)
    torch.testing.assert_close(before[0,[0,2,4]],after[0,[0,2,4]])
    torch.testing.assert_close(before[1],after[1])
    changed=h.clone();changed[0,4]+=100
    after=m.encode_features(changed,t,valid,zeros,static,var,values)
    torch.testing.assert_close(before[0,:4],after[0,:4])


def test_future_x_does_not_enter_historical_y_but_is_visible_to_later_query():
    m=model().eval();features=[];fused=[]
    handle=m.fusion.register_forward_hook(lambda module,args,out:fused.append(out))
    before=m(**batch())
    changed=batch();changed['batch_value'][0,10]+=100
    after=m(**changed)
    torch.testing.assert_close(fused[0],fused[1])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    handle.remove()


def test_sequential_queue_plans_12_new_and_54_baseline_runs(tmp_path):
    out=tmp_path/'queue'
    result=subprocess.run([sys.executable,'scripts/run_temporal_then_six.py','--output',str(out),
        '--plan-only'],cwd=ROOT,capture_output=True,text=True,timeout=120,
        env={**os.environ,'JOBS':'3','BATCH_SIZE':'1','SEED':'3407'})
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['device']=='cuda:2' and manifest['jobs']==1
    assert manifest['expected_runs']==dict(new_model=12,six_baselines_remaining=54)
    statuses=json.loads((out/'stage_status.json').read_text())
    assert [s['stage'] for s in statuses]==['new_model','six_baselines_remaining']
    assert all(s['state']=='planned' for s in statuses)
    assert statuses[0]['finished']<=statuses[1]['started']
    new=json.loads((out/'new_model/manifest.json').read_text())
    six=json.loads((out/'six_baselines_remaining/manifest.json').read_text())
    assert new['jobs']==six['jobs']==1
    assert six['datasets']==['mimic','physionet','ushcn']
    assert six['epochs_override'] is None
    configs=list((out/'new_model').glob('seed_*/FullExo/*/config.yaml'))
    assert len(configs)==12
    for path in configs:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_name']=='TemporalAttentionMPGNN'
        assert c['train_config']['batch_size']==(192 if path.parent.name=='ushcn' else 32)
        assert c['train_config']['random_seed']==int(path.parents[2].name.split('_')[1])
    plans=json.loads((out/'six_baselines_remaining/planned_runs.json').read_text())
    assert len(plans)==54 and all(p['dataset']!='activity' and p['status']=='planned' for p in plans)


def test_queue_stops_before_baselines_if_new_model_fails(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('queue',ROOT/'scripts/run_temporal_then_six.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    commands=[]
    class FailedProcess:
        def __init__(self,command,**kwargs):commands.append(command)
        def wait(self):return 7
    monkeypatch.setattr(module.subprocess,'Popen',FailedProcess)
    monkeypatch.setattr(module.subprocess,'check_output',lambda *args,**kwargs:'commit')
    monkeypatch.setattr(sys,'argv',['queue','--output',str(tmp_path/'fail')])
    assert module.main()==7 and len(commands)==1
    assert json.loads((tmp_path/'fail/stage_status.json').read_text())[0]['state']=='failed'


def test_new_model_three_seeds_four_datasets_train_and_export(tmp_path):
    for d in ['activity','mimic','physionet','ushcn']:make_data(tmp_path/'data',d,n=5)
    out=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_temporal_attention_mpgnn_multiseed.py',
        '--output',str(out),'--data-root',str(tmp_path/'data'),'--device','cpu',
        '--epochs','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2000:] for p in out.glob('seed_*.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    rows=json.loads((out/'summary_all_seeds.json').read_text())
    assert len(rows)==12 and all(r['exit_code']==0 for r in rows)
    assert all(r['complete'] for r in json.loads((out/'summary_mean_std.json').read_text()))
    for row in rows:
        metrics=json.loads((out/f"seed_{row['seed']}"/'FullExo'/row['dataset']/'results/metrics.json').read_text())
        protocol=metrics['protocol']['graph_operator']
        assert protocol['mpgnn_operator_count']==1 and protocol['mpgnn_input_width']==16
        assert not protocol['time_decay'] and not protocol['dcf_lag']
        assert 'variable_local_temporal' in metrics['protocol']['relation_scope']

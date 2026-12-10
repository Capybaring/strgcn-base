"""Classical DCF reference, known delays, neutral fallbacks and fusion math."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from models import CausalGraphMPGNN
from models.STRGCN.CausalGraphMPGNN import DirectedPrefixMPGNN
from models.STRGCN.DCFLagEstimator import DCFLagEstimator
from test_decay_mpgnn import batch

ROOT=Path(__file__).resolve().parents[1]


def test_dcf_matches_scalar_pair_binning_and_global_normalization():
    x=torch.tensor([[1.,4.,2.,7.,5.,99.]],dtype=torch.float64)
    y=torch.tensor([[3.,1.,6.,4.,8.]],dtype=torch.float64)
    xt=torch.tensor([[0.,.2,.7,1.,1.4,9.]],dtype=torch.float64)
    yt=torch.tensor([[.1,.4,.9,1.3,1.7]],dtype=torch.float64)
    xv=torch.tensor([[0,0,2,0,2,0]]);yv=torch.tensor([[1,1,3,1,3]])
    xm=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool);ym=torch.ones_like(y,dtype=torch.bool)
    m=DCFLagEstimator(4,[0,2],[1,3],bins=5,max_lag_fraction=.8,min_pairs=1,min_observations=2,chunk_size=2)
    d=m(x,y,xt,yt,xv,yv,xm,ym)
    width=1.7*.8/4
    sums=torch.zeros(2,2,5,dtype=torch.float64);counts=torch.zeros(2,2,5,dtype=torch.long)
    for yi,vid_y in enumerate([1,3]):
        target=(yv[0]==vid_y)&ym[0];values_y=y[0,target]
        zy=(y[0]-values_y.mean())/values_y.std(unbiased=False)
        for xi,vid_x in enumerate([0,2]):
            source=(xv[0]==vid_x)&xm[0];values_x=x[0,source]
            zx=(x[0]-values_x.mean())/values_x.std(unbiased=False)
            for i in torch.where(target)[0].tolist():
                for j in torch.where(source)[0].tolist():
                    gap=float(yt[0,i]-xt[0,j])
                    if 0<=gap<=1.7*.8:
                        k=min(4,int(gap/width+.5))
                        sums[yi,xi,k]+=zy[i]*zx[j];counts[yi,xi,k]+=1
    curve=sums/counts.clamp_min(1)
    torch.testing.assert_close(d['curve'][0],curve)
    assert torch.equal(d['pair_counts'][0],counts)
    for yi in range(2):
        for xi in range(2):
            valid=counts[yi,xi]>0
            assert d['supported'][0,yi,xi]==valid.any()
            if valid.any():
                peak=curve[yi,xi].abs().masked_fill(~valid,-torch.inf).argmax()
                assert d['lag'][0,yi,xi]==pytest.approx(float(peak)*width)
    # Future values/timestamps, query labels and hidden states are not inputs.
    altered=x.clone();altered[0,-1]=float('nan');tt=xt.clone();tt[0,-1]=float('nan')
    other=m(altered,y,tt,yt,xv,yv,xm,ym)
    torch.testing.assert_close(other['curve'],d['curve'])


@pytest.mark.parametrize('sign',[1.,-1.])
def test_known_delay_is_recovered_on_irregular_observations_and_keeps_sign(sign):
    torch.manual_seed(12)
    t=torch.arange(64,dtype=torch.float64)+torch.rand(64,dtype=torch.float64)*.15
    signal=torch.randn(1,64,dtype=torch.float64)
    mask=torch.ones_like(signal,dtype=torch.bool)
    m=DCFLagEstimator(2,[0],[1],bins=33,max_lag_fraction=.5,min_pairs=12)
    d=m(signal,sign*signal,t[None],(t+3.)[None],torch.zeros(1,64,dtype=torch.long),
        torch.ones(1,64,dtype=torch.long),mask,mask)
    assert d['supported'].item()
    assert abs(d['lag'].item()-3.)<=d['bin_width'].item()/2
    assert d['peak_correlation'].item()*sign>.9
    assert d['peak_pairs'].item()>=64
    # DCF is invariant under independent positive affine value transformations.
    altered=m(signal*2+5,sign*signal*3-7,t[None],(t+3.)[None],torch.zeros(1,64,dtype=torch.long),
        torch.ones(1,64,dtype=torch.long),mask,mask)
    torch.testing.assert_close(d['lag'],altered['lag'])
    torch.testing.assert_close(d['curve'],altered['curve'],atol=1e-12,rtol=1e-10)


def test_constant_sparse_missing_and_zero_span_pairs_are_unknown_not_zero_lag():
    m=DCFLagEstimator(2,[0],[1],bins=5,min_pairs=2)
    x=torch.tensor([[1.,1.,1.],[1.,2.,3.],[1.,2.,3.],[1.,2.,3.]])
    y=torch.tensor([[2.,4.,3.]]).repeat(4,1)
    xt=torch.tensor([[0.,.2,.4]]).repeat(4,1);yt=xt+.1
    xm=torch.ones(4,3,dtype=torch.bool);ym=xm.clone()
    xm[1]=False;ym[2,1:]=False;xt[3]=0;yt[3]=0
    d=m(x,y,xt,yt,torch.zeros(4,3,dtype=torch.long),torch.ones(4,3,dtype=torch.long),xm,ym)
    assert not d['supported'].any() and not d['lag'].any()
    for name in ['lag','peak_correlation','bin_width','curve']:
        assert torch.isfinite(d[name]).all(),name
    assert not list(m.parameters())


def test_estimator_chunk_padding_batch_and_permutation_invariance():
    torch.manual_seed(6)
    a=DCFLagEstimator(2,[0],[1],bins=9,min_pairs=1,chunk_size=2,pair_budget=8)
    b=DCFLagEstimator(2,[0],[1],bins=9,min_pairs=1,chunk_size=99)
    x=torch.randn(2,8);y=torch.randn(2,7)
    xt=torch.rand(2,8);yt=torch.rand(2,7)
    xm=torch.ones(2,8,dtype=torch.bool);ym=torch.ones(2,7,dtype=torch.bool)
    xm[1,4:]=False;ym[0,5:]=False
    xv=torch.zeros(2,8,dtype=torch.long);yv=torch.ones(2,7,dtype=torch.long)
    actual=a(x,y,xt,yt,xv,yv,xm,ym);expected=b(x,y,xt,yt,xv,yv,xm,ym)
    for k in ['lag','supported','curve','pair_counts']:torch.testing.assert_close(actual[k],expected[k])
    order_x=torch.randperm(8);order_y=torch.randperm(7)
    changed=a(x[:,order_x],y[:,order_y],xt[:,order_x],yt[:,order_y],xv[:,order_x],yv[:,order_y],xm[:,order_x],ym[:,order_y])
    for k in ['lag','curve','pair_counts']:torch.testing.assert_close(actual[k],changed[k],atol=1e-6,rtol=1e-5)
    for i in range(2):
        single=a(x[i:i+1],y[i:i+1],xt[i:i+1],yt[i:i+1],xv[i:i+1],yv[i:i+1],xm[i:i+1],ym[i:i+1])
        torch.testing.assert_close(single['lag'],actual['lag'][i:i+1])


@pytest.mark.parametrize('strength',[0.,.5,1.])
def test_lag_fusion_matches_dense_weighted_mean_and_gradients(strength):
    torch.manual_seed(3)
    a=DirectedPrefixMPGNN(8,0.,chunk_size=2,score_budget=16,lag_strength=strength).double()
    b=copy.deepcopy(a)
    x=torch.randn(2,5,8,dtype=torch.float64,requires_grad=True)
    y=torch.randn(2,3,8,dtype=torch.float64,requires_grad=True)
    xx=x.detach().clone().requires_grad_();yy=y.detach().clone().requires_grad_()
    xt=torch.tensor([[0.,.2,.4,.8,float('inf')]]*2,dtype=torch.float64)
    yt=torch.tensor([[.1,.5,.9]]*2,dtype=torch.float64)
    xm=torch.tensor([[1,1,1,0,0],[0,0,0,0,0]],dtype=torch.bool)
    ym=torch.ones(2,3,dtype=torch.bool)
    xv=torch.tensor([[0,2,0,0,0]]*2);yv=torch.ones(2,3,dtype=torch.long)
    tx=torch.randn_like(x);ty=torch.randn_like(y)
    lag=dict(lag=torch.tensor([[[.3,.1]],[[.3,.1]]],dtype=torch.float64),
        supported=torch.tensor([[[1,0]],[[1,0]]],dtype=torch.bool),
        bin_width=torch.tensor([.1,.1],dtype=torch.float64),
        source_index=torch.tensor([0,-1,1]),receiver_index=torch.tensor([-1,0,-1]))
    actual=a(y,x,yt,xt,ym,xm,ty,tx,lag,yv,xv)
    gap=yt[:,:,None]-xt[:,None,:];legal=xm[:,None]&(gap>=0)
    tau=torch.where(xv==0,xt.new_tensor(.3),xt.new_tensor(.1))[:,None,:]
    weight=1-strength+strength*torch.exp(-.5*((gap-tau)/.1).square())
    weight=torch.where((xv==0)[:,None,:],weight,1.)
    weight=torch.where(legal,weight,0.)
    weight=torch.where((weight.sum(-1)>0)[...,None],weight,legal.double())
    messages=b.message(b.source_norm(xx+tx))
    mean=(weight@messages)/weight.sum(-1).clamp_min(torch.finfo(torch.float64).tiny)[...,None]
    expected=yy+b.update(torch.cat((b.receiver_norm(yy+ty),mean),-1))
    expected=torch.where((ym&legal.any(-1))[...,None],expected,yy)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
    actual.square().sum().backward();expected.square().sum().backward()
    torch.testing.assert_close(x.grad,xx.grad,atol=1e-11,rtol=1e-9)
    torch.testing.assert_close(y.grad,yy.grad,atol=1e-11,rtol=1e-9)
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-9)


def model(**kwargs):
    torch.manual_seed(47)
    return CausalGraphMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,dropout=0.,
        dcf_bins=3,dcf_min_pairs=1,dcf_min_observations=2,dcf_max_lag_fraction=1.,**kwargs)


def test_model_matrix_is_one_per_window_and_excludes_future_and_static_values():
    m=model(static_var_indices=[2]).eval();x=batch();d=m.estimate_lags(**x)
    assert d['lag'].shape==(1,1,3)
    assert d['source_var_ids'].tolist()==[0,2,3] and d['receiver_var_ids'].tolist()==[1]
    assert d['supported'][0,0,0] and not d['supported'][0,0,1:].any()
    altered={k:v.clone() for k,v in x.items()}
    altered['batch_value'][0,[8,10,9,11]]=999.
    dd=m.estimate_lags(**altered)
    for k in ['lag','supported','curve','pair_counts']:torch.testing.assert_close(d[k],dd[k])
    assert not d['lag'].requires_grad
    fused=[];handle=m.fusion.register_forward_hook(lambda module,args,out:fused.append(out))
    before=m(**x);future={k:v.clone() for k,v in x.items()};future['batch_value'][0,10]+=100.
    after=m(**future)
    torch.testing.assert_close(fused[0],fused[1])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    handle.remove()


@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_model_padding_permutation_noexo_and_label_gradients(mode):
    m=model(include_future_x=mode=='FullExo').eval();x=batch()
    if mode=='NoExo':x['batch_pad_mask'][0,[0,2,4,6,8,10]]=0
    before=m(**x)
    perm=torch.randperm(13)
    torch.testing.assert_close(m(**{k:v[:,perm] for k,v in x.items()}),before[:,perm],atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(m(**{k:v.repeat(2,1) for k,v in x.items()}),before.repeat(2,1,1),atol=2e-6,rtol=2e-5)
    altered={k:v.clone() for k,v in x.items()};altered['batch_value'][x['batch_node_type']==3]=float('nan')
    if mode!='FullExo':altered['batch_value'][0,10]=float('nan')
    torch.testing.assert_close(m(**altered),before)
    values=x['batch_value'].clone().requires_grad_()
    m(**dict(x,batch_value=values))[:,11].sum().backward()
    assert torch.isfinite(values.grad).all() and (values.grad[x['batch_node_type']==3]==0).all()


def test_noexo_and_zero_strength_match_the_original_model_without_new_parameters():
    on=model().eval();off=model(use_dcf_lag=False).eval()
    assert set(dict(on.named_parameters()))==set(dict(off.named_parameters()))
    for name,p in on.named_parameters():torch.testing.assert_close(p,dict(off.named_parameters())[name],rtol=0,atol=0)
    x=batch();x['batch_pad_mask'][0,[0,2,4,6,8,10]]=0
    torch.testing.assert_close(on(**x),off(**x))
    zero=model(lag_strength=0.).eval()
    torch.testing.assert_close(zero(**batch()),off(**batch()))


def test_unknown_pairs_and_underflowing_full_strength_kernel_fall_back_to_original_mean():
    torch.manual_seed(10)
    m=DirectedPrefixMPGNN(8,0.,lag_strength=1.).double().eval()
    y=torch.randn(1,2,8,dtype=torch.float64);x=torch.randn(1,3,8,dtype=torch.float64)
    yt=torch.tensor([[10.,11.]],dtype=torch.float64);xt=torch.tensor([[0.,.1,.2]],dtype=torch.float64)
    ym=torch.ones(1,2,dtype=torch.bool);xm=torch.ones(1,3,dtype=torch.bool)
    yv=torch.ones(1,2,dtype=torch.long);xv=torch.zeros(1,3,dtype=torch.long)
    lag=dict(lag=torch.zeros(1,1,1,dtype=torch.float64),supported=torch.ones(1,1,1,dtype=torch.bool),
        bin_width=torch.tensor([1e-5],dtype=torch.float64),
        source_index=torch.tensor([0,-1]),receiver_index=torch.tensor([-1,0]))
    baseline=m(y,x,yt,xt,ym,xm,torch.zeros_like(y),torch.zeros_like(x))
    for supported in [True,False]:
        lag['supported'].fill_(supported)
        actual=m(y,x,yt,xt,ym,xm,torch.zeros_like(y),torch.zeros_like(x),lag,yv,xv)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,baseline,atol=1e-12,rtol=1e-10)


@pytest.mark.parametrize('enabled',[False,True])
def test_dcf_cli_manifest_and_configs(tmp_path,enabled):
    env={k:v for k,v in os.environ.items() if k not in ('LAG_DCF','TIME_DECAY','EPOCHS','INPUT_MODE')}
    env.update(PYTHON=sys.executable,RUN_DIR=str(tmp_path/'plan'),DRY_RUN='1',LAG_DCF=str(int(enabled)),
               DCF_BINS='9',DCF_MIN_PAIRS='7',LAG_STRENGTH='0.7')
    result=subprocess.run(['bash','scripts/run_causal_graph_mpgnn.sh','--device','cpu'],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((tmp_path/'plan/manifest.json').read_text())
    assert manifest['dcf_lag']==enabled and manifest['strict_prefix_causal']==(not enabled)
    assert manifest['dcf_config']['bins']==9
    paths=list((tmp_path/'plan').glob('FullExo/*/config.yaml'));assert len(paths)==4
    for p in paths:
        params=yaml.safe_load(p.read_text())['model_config']['model_params']
        assert params['use_dcf_lag']==enabled and params['dcf_bins']==9 and params['dcf_min_pairs']==7
        assert params['lag_strength']==.7 and not params['use_time_decay']

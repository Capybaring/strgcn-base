"""Native regular features and auxiliary heads behind one direct query decoder."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from datasets.SharedQueryRegularDataset import SharedQueryRegularDataset,fit_history_grid
from models import RegularBackboneQueryForecast,TemporalTripleMPGNN
from models.exogenous.shared_query import initialize_shared_query_head
from models.regular import RegularForecast
from scripts.run_regular_shared_query import build_config
from test_regular_baselines import packet
from test_shared_query_backbones import arguments,make_industrial
from test_mimic_12h36h_exogenous import make_mimic
from test_tpatch_records import make_data

ROOT=Path(__file__).resolve().parents[1]
METHODS=('DAG','CrossLinear','XLinears')


def prepared(method,*,training=False):
    g={'device':'cpu'}
    ds=SharedQueryRegularDataset(packet(),type='train',global_args=g,seq_len=6,interpolation='linear')
    native=dict(d_model=8,d_ff=16,n_heads=2,e_layers=1,patch_len=2,dropout=0.)
    m=RegularBackboneQueryForecast(method=method,global_args=g,hid_dim=8,num_heads=2,dropout=0.,backbone_params=native)
    initialize_shared_query_head(m,2024)
    m.train(training)
    return m,ds,ds.collate_fn([ds[0]])


def test_grid_fit_excludes_empty_pairs_static_and_validation():
    p=packet();p['mask'][:2,0]=False;p['baseline_ids']=[1]
    fit=fit_history_grid(p)
    assert fit['nonempty_pairs']==1 and fit['total_observations']==2 and fit['seq_len']==2
    g={};train=SharedQueryRegularDataset(p,type='train',global_args=g,interpolation='linear')
    changed=copy.deepcopy(p);changed['windows']=[(0,4,5,0.)]
    valid=SharedQueryRegularDataset(changed,type='valid',global_args=g,interpolation='linear')
    assert train.seq_len==valid.seq_len==2
    with pytest.raises(ValueError,match='training dataset first'):
        SharedQueryRegularDataset(changed,type='test',global_args={},interpolation='linear')


@pytest.mark.parametrize('method',METHODS)
def test_shared_head_structure_values_gradients_and_label_isolation(method):
    m,ds,b=prepared(method,training=True)
    own=TemporalTripleMPGNN(num_vars=3,exogenous_var_indices=[1],hid_dim=8,num_heads=2,dropout=0.,
        within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean')
    initialize_shared_query_head(own,2024)
    for name in ('variable','node_type','query_y','query_x','readout'):
        left,right=getattr(m,name).state_dict(),getattr(own,name).state_dict()
        assert left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left)
    out=m(**b)
    assert out.shape==(*b['batch_value'].shape,1) and torch.isfinite(out).all()
    (out.square().mean()+m.auxiliary_loss()).backward()
    for name in ('query_y','query_x','readout','x_adapter','y_adapter'):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(m,name).parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.native.parameters())
    m.eval();before=m(**b)
    b['batch_value'][b['batch_pred_mask'].bool()]=float('nan')
    torch.testing.assert_close(m(**b),before,atol=0,rtol=0)
    ds.packet['values'][2:,[0,2]]=-1e6
    changed=ds.collate_fn([ds[0]])
    torch.testing.assert_close(changed['batch_backbone_regular_history'],b['batch_backbone_regular_history'])
    torch.testing.assert_close(m(**changed),before,atol=0,rtol=0)
    p=m.protocol()
    assert p['output_alignment'].startswith('direct') and not p['query_relation_reuse']
    assert p['auxiliary_loss']==(method=='DAG')


@pytest.mark.parametrize('method',['CrossLinear','XLinears'])
def test_original_y_prehead_features_and_window_scale_are_preserved(method):
    m,ds,b=prepared(method)
    g=copy.deepcopy(ds.global_args)
    old=RegularForecast(g,method,future_fusion=False,**m.native_params).eval()
    # New adapters remove only the original output head parameters.
    state=old.state_dict();state.update(m.native.state_dict());old.load_state_dict(state)
    history=b['batch_backbone_regular_history'];future=b['batch_backbone_regular_future']
    y,_,mean,std=m._linear_features(history,future)
    for j,core in enumerate(old.core):
        capture=[]
        hook=core.head.register_forward_pre_hook(lambda module,args:capture.append(args[0]))
        order=[k for k in range(history.shape[-1]) if k!=j]+[j]
        core(history[...,order],None,None,None) if method=='CrossLinear' else core(history[...,order])
        hook.remove()
        torch.testing.assert_close(y[:,j],capture[0].flatten(1))
    expected_mean=history[:,:,:len(m.targets)].mean(1)
    expected_std=history[:,:,:len(m.targets)].std(1) if method=='CrossLinear' else (history[:,:,:len(m.targets)].var(1,unbiased=False)+1e-5).sqrt()
    torch.testing.assert_close(mean,expected_mean);torch.testing.assert_close(std,expected_std)
    assert all(not hasattr(c,'head') for c in m.native.core)


def test_dag_native_auxiliary_loss_and_auxiliary_gradients_are_preserved():
    m,ds,b=prepared('DAG',training=True)
    old=RegularForecast(copy.deepcopy(ds.global_args),'DAG',future_fusion=False,**m.native_params).train()
    state=old.state_dict();state.update(m.native.state_dict());old.load_state_dict(state)
    h,f=b['batch_backbone_regular_history'],b['batch_backbone_regular_future']
    _,expected=old.core(h,f)
    m(**b);actual=m.auxiliary_loss()
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.backward();expected.backward()
    for name in ('temporal_encoder.exog_head.linear.weight','cov_encoder.history_projection.sequence_proj.weight'):
        a=dict(m.native.core.named_parameters())[name];c=dict(old.core.named_parameters())[name]
        assert a.grad.abs().sum()>0
        torch.testing.assert_close(a.grad,c.grad)
    assert not list(m.native.core.temporal_encoder.x_head.parameters())
    assert not list(m.native.core.cov_encoder.future_projection.parameters())


@pytest.mark.parametrize('method',METHODS)
def test_direct_queries_skip_grid_prediction_alignment_and_later_memory(method,monkeypatch):
    import models.regular as regular
    m,_,b=prepared(method)
    def forbidden(*a,**kw):raise AssertionError('Prediction interpolation was called')
    monkeypatch.setattr(regular,'align_regular_predictions',forbidden)
    for key in ('left_index','right_index','weight','position'):
        b['batch_backbone_regular_'+key].fill_(float('nan') if b['batch_backbone_regular_'+key].is_floating_point() else 999999)
    assert torch.isfinite(m(**b)).all()
    q=torch.randn(1,1,8);memory=torch.randn(1,2,8)
    args=(torch.tensor([[.6]]),torch.tensor([[.2,.8]]),torch.ones(1,1,dtype=torch.bool),torch.ones(1,2,dtype=torch.bool),
        torch.zeros_like(q),torch.zeros_like(memory),torch.zeros(1,2,dtype=torch.bool))
    before=m.query_x(q,memory,*args)
    memory[:,1]=999
    torch.testing.assert_close(m.query_x(q,memory,*args),before,atol=0,rtol=0)


@pytest.mark.parametrize('method',METHODS)
def test_batch_and_node_order_independence(method):
    m,_,b=prepared(method)
    single=m(**b)
    doubled={k:torch.cat((v,v),0) for k,v in b.items()}
    # Give sample two a different source signal to detect cross-sample paths.
    doubled['batch_backbone_regular_history'][1]*=2
    doubled['batch_backbone_regular_history'][1,:,len(m.targets):]=torch.arange(b['batch_backbone_regular_history'].shape[1]).square()[:,None]
    doubled['batch_backbone_regular_future'][1]*=3
    torch.testing.assert_close(m(**doubled)[:1],single,atol=1e-5,rtol=1e-5)
    perm=torch.randperm(b['batch_value'].shape[1])
    shuffled={k:(v[:,perm] if v.shape[1]==b['batch_value'].shape[1] and not k.startswith('batch_backbone_regular_') else v) for k,v in b.items()}
    torch.testing.assert_close(m(**shuffled),single[:,perm],atol=1e-5,rtol=1e-5)


def test_plan_is_sixty_full_exo_runs_and_no_own_model(tmp_path):
    out=tmp_path/'plan'
    result=subprocess.run([sys.executable,'scripts/run_regular_shared_query.py','--plan-only','--output',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['models']==list(METHODS) and manifest['total_runs']==60 and manifest['input_mode']=='FullExo'
    assert manifest['tasks']['mimic']==[24,24] and manifest['prediction_interpolation'].startswith('none')
    assert 'prepared_linear/GHL_random_drop.npz' in manifest['ghl_input']
    configs=list(out.glob('seed_*/*/*/config.yaml'));assert len(configs)==60
    for path in configs:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_name']=='RegularBackboneQueryForecast'
        assert c['data_config']['dataset_name']=='SharedQueryRegularDataset'
        assert c['train_config']['strict_reproducibility'] and c['train_config']['batch_size']==32
        assert c['data_config']['dataset_params']['interpolation']=='linear'


def test_all_regular_datasets_train_and_repeat_with_original_labels(tmp_path):
    args=arguments(tmp_path)
    make_data(args.data_root,'physionet',n=5);make_mimic(args.data_root)
    make_industrial(args.dist_data,'dist');make_industrial(args.ghl_data,'ghl')
    common=[sys.executable,'scripts/run_regular_shared_query.py','--data-root',str(args.data_root),
        '--dist-data',str(args.dist_data),'--ghl-data',str(args.ghl_data),'--seeds','2024','--epochs','1',
        '--batch-size','2','--max-samples-per-split','1','--small-model','--chunk-size','32','--score-budget','8192',
        '--grid-cache-dir',str(tmp_path/'cache')]
    out=tmp_path/'all'
    result=subprocess.run(common+['--output',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=300)
    logs='\n'.join(p.read_text()[-2500:] for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    rows=json.loads((out/'summary_mean_std.json').read_text());assert len(rows)==12 and all(r['complete'] for r in rows)
    for dataset in ('physionet','mimic','dist','ghl'):
        dirs=[out/'seed_2024'/dataset/m/'results' for m in METHODS]
        for name in ('test_y_true.npy','test_y_mask.npy','test_var_idx.npy','test_window_id.npy'):
            arrays=[np.load(d/name) for d in dirs]
            assert all(np.array_equal(arrays[0],a) for a in arrays[1:]),(dataset,name)
        for d in dirs:
            protocol=json.loads((d/'metrics.json').read_text())['protocol']
            assert protocol['regular_grid']['prediction_interpolation']=='none'
            assert protocol['graph_operator']['auxiliary_loss']==(d.parent.name=='DAG')
    repeat=tmp_path/'repeat'
    result=subprocess.run(common+['--output',str(repeat),'--datasets','mimic'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2500:] for p in repeat.glob('seed_*/*/*/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    for method in METHODS:
        a,b=[d/'seed_2024/mimic'/method/'results' for d in (out,repeat)]
        assert json.loads((a/'epoch_result.json').read_text())==json.loads((b/'epoch_result.json').read_text())
        np.testing.assert_array_equal(np.load(a/'test_y_pred.npy'),np.load(b/'test_y_pred.npy'))
        assert json.loads((a/'reproducibility.json').read_text())['test_checkpoint']['tensor_sha256']==json.loads((b/'reproducibility.json').read_text())['test_checkpoint']['tensor_sha256']
        log=(b.parent/'run.log').read_text();assert 'REGULAR_GRID_CACHE loaded' in log


@pytest.mark.parametrize('method',['CrossLinear','XLinears'])
def test_future_x_middle_grid_point_is_not_lost_by_fixed_width_embedding(method):
    g={'device':'cpu'}
    ds=SharedQueryRegularDataset(packet(),type='train',global_args=g,seq_len=2,interpolation='linear')
    m=RegularBackboneQueryForecast(method=method,global_args=g,hid_dim=8,num_heads=2,dropout=0.,
        backbone_params=dict(d_model=8,d_ff=16,patch_len=1,n_heads=2,e_layers=1,dropout=0.)).eval()
    initialize_shared_query_head(m,2024)
    b=ds.collate_fn([ds[0]])
    assert b['batch_backbone_regular_future'].shape[1]==3
    future=b['batch_backbone_regular_future'].clone().requires_grad_()
    b['batch_backbone_regular_future']=future
    out=m(**b)
    out.square().sum().backward()
    assert future.grad[:,1].abs().sum()>0


def test_exogenous_point_values_come_only_from_regular_inputs():
    m,_,b=prepared('XLinears')
    before=m(**b)
    # Raw X is used only to schedule memories; its scalar has already entered the
    # frozen regular grid. Changing it alone must not bypass regularization.
    changed=copy.deepcopy(b)
    changed['batch_value'][torch.isin(changed['batch_node_type'],torch.tensor([0,2]))]+=1000
    torch.testing.assert_close(m(**changed),before,atol=0,rtol=0)

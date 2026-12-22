"""Controlled backbone swaps: shared heads, raw labels, masks and full runners."""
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

from models import BackboneQueryForecast, TemporalTripleMPGNN
from models.STRGCN.CausalGraphMPGNN import CausalGraphAttention
from models.exogenous.shared_query import initialize_shared_query_head
from scripts.run_shared_query_backbones import build_config, summarize, MODELS, DATASETS, read_config
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
from test_mimic_12h36h_exogenous import make_mimic

ROOT=Path(__file__).resolve().parents[1]


def model(backbone,**kwargs):
    native=dict(hid_dim=8,latent_dim=4,gen_hidden=8,te_dim=8,num_ref_points=8) if backbone=='mtan' else dict(hid_dim=8,n_layer=1,n_heads=1,te_dim=8,node_dim=4)
    m=BackboneQueryForecast(backbone=backbone,backbone_params=native,num_vars=4,
        exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,dropout=0.,**kwargs)
    initialize_shared_query_head(m,2024)
    return m


def arguments(tmp_path):
    return argparse.Namespace(data_root=tmp_path/'data',dist_data=tmp_path/'DIST.npz',ghl_data=tmp_path/'GHL_random_drop.npz',
        dist_selected_blocks=[0,2,4,5,7,9],max_samples_per_split=1,small_model=True,
        batch_size=2,device='cpu',epochs=1,chunk_size=32,score_budget=8192,
        models=list(MODELS),datasets=list(DATASETS),seeds=[2024])


@pytest.mark.parametrize('backbone',['tpatchgnn','hipatch','mtan'])
def test_exact_head_structure_weights_and_no_discarded_prediction_heads(backbone):
    m=model(backbone)
    own=TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],hid_dim=8,num_heads=2,
        dropout=0.,within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean')
    state=torch.random.get_rng_state().clone()
    initialize_shared_query_head(own,2024)
    assert torch.equal(state,torch.random.get_rng_state())
    for name in ('variable','node_type','query_y','query_x','readout'):
        a,b=getattr(m,name).state_dict(),getattr(own,name).state_dict()
        assert a.keys()==b.keys()
        assert all(torch.equal(a[key],b[key]) for key in a)
    assert type(m.query_x) is type(m.query_y) is CausalGraphAttention
    assert not hasattr(m,'fusion')
    if backbone!='mtan':assert m.auxiliary_loss().item()==0.
    assert not hasattr(m.core,'decoder') if backbone!='mtan' else not hasattr(m.core.decoder,'z0_to_obs')


@pytest.mark.parametrize('backbone',['tpatchgnn','hipatch','mtan'])
def test_one_native_encoding_batch_labels_padding_and_real_gradients(backbone,monkeypatch):
    torch.manual_seed(42)
    m=model(backbone).eval()
    count=[]
    name='encode' if backbone=='mtan' else 'encode_queries'
    original=getattr(m.core,name)
    def counted(*a,**kw):count.append(1);return original(*a,**kw)
    monkeypatch.setattr(m.core,name,counted)
    b=batch();out=m(**b)
    assert len(count)==1 and torch.isfinite(out).all()
    changed=copy.deepcopy(b)
    changed['batch_value'][changed['batch_pred_mask'].bool()]=float('nan')
    torch.testing.assert_close(out,m(**changed),rtol=0,atol=0)
    padded=copy.deepcopy(b)
    padded['batch_pad_mask'][0,-1]=0
    for key in ('batch_value','batch_timestamp','batch_var_idx','batch_node_type'):
        padded[key][0,-1]=float('nan') if padded[key].is_floating_point() else 999
    torch.testing.assert_close(out,m(**padded),rtol=0,atol=0)
    out.square().sum().backward()
    assert m.memory_adapter.weight.grad.abs().sum()>0
    for name in ('query_y','query_x','readout'):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(m,name).parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.core.parameters())
    p=m.protocol()
    assert p['backbone_evaluations_per_batch']==1 and p['mpgnn_operator_count']==0
    assert not p['feature_prefix_causal']
    assert p['auxiliary_loss']==(backbone=='mtan')
    assert p['native_kl_weight']==(.001 if backbone=='mtan' else 0.)


@pytest.mark.parametrize('backbone',['tpatchgnn','hipatch','mtan'])
def test_direct_query_mask_blocks_later_memory_and_its_gradient(backbone):
    m=model(backbone).eval()
    q=torch.randn(1,1,8,requires_grad=True)
    memory=torch.randn(1,2,8,requires_grad=True)
    qt=torch.tensor([[.6]]);mt=torch.tensor([[.2,.8]])
    valid=torch.ones(1,2,dtype=torch.bool)
    args=(qt,mt,valid[:,:1],valid,torch.zeros_like(q),torch.zeros_like(memory),~valid)
    out=m.query_x(q,memory,*args)
    changed=memory.detach().clone();changed[:,1]=1000
    torch.testing.assert_close(out,m.query_x(q,changed,*args),rtol=0,atol=0)
    out.square().sum().backward()
    assert memory.grad[:,1].abs().sum()==0 and memory.grad[:,0].abs().sum()>0


def test_configs_unify_data_training_and_heads_while_preserving_backbone_boundary(tmp_path):
    args=arguments(tmp_path)
    for dataset in DATASETS:
        configs=[build_config(args,m,dataset,2024) for m in MODELS]
        for c in configs[1:]:
            assert c['data_config']==configs[0]['data_config']
            assert c['train_config']==configs[0]['train_config']
        for c in configs:
            tc=c['train_config'];p=c['model_config']['model_params']
            assert tc['strict_reproducibility'] and tc['shared_query_head_seed']==2024
            assert tc['batch_size']==2 and tc['optimizer_params']['lr']==.003
            assert p['hid_dim']==8 and p['num_heads']==2
        if dataset=='mimic':
            assert configs[0]['data_config']['data_processor_params']['history_hours']==24
            assert configs[0]['data_config']['data_processor_params']['forecast_hours']==24
        if dataset=='dist':
            assert configs[0]['data_config']['data_processor_params']['selected_blocks']==[0,2,4,5,7,9]
        assert configs[-1]['model_config']['model_params']['within_aggregation']=='hierarchical_mean'
        assert all(c['model_config']['model_name']=='BackboneQueryForecast' for c in configs[:3])
        assert configs[2]['model_config']['model_params']['kl_weight']==.001
        assert all('kl_weight' not in c['model_config']['model_params'] for c in (configs[0],configs[1],configs[3]))


def test_default_plan_has_eighty_full_exo_runs(tmp_path):
    out=tmp_path/'plan'
    result=subprocess.run([sys.executable,'scripts/run_shared_query_backbones.py','--plan-only','--output',str(out)],
        cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['total_runs']==80 and manifest['input_mode']=='FullExo'
    assert manifest['protocol']=='shared_query_backbones_v2_native_kl'
    assert manifest['mtan_kl_weight_by_dataset']==dict.fromkeys(DATASETS,.001)
    assert manifest['tasks']['mimic']==[24,24]
    assert len(list(out.glob('seed_*/*/*/config.yaml')))==80
    for path in out.glob('seed_*/*/*/config.yaml'):
        config=yaml.safe_load(path.read_text())
        assert config['train_config']['batch_size']==32
        assert config['train_config']['strict_reproducibility']


def test_summary_does_not_average_missing_seeds(tmp_path):
    args=arguments(tmp_path);args.seeds=[2024,2025]
    summarize(tmp_path,[dict(model='mtan',dataset='mimic',seed=2024,status='complete',mse=.1,mae=.2)],args)
    row=next(r for r in json.loads((tmp_path/'summary_mean_std.json').read_text()) if r['dataset']=='mimic' and r['model']=='mtan')
    assert not row['complete'] and row['completed_seeds']==[2024] and row['mse_mean'] is None


def make_industrial(path,dataset):
    cfg=read_config('DecayMPGNN',dataset)['data_config']['data_processor_params']
    h,f=cfg['history_len'],cfg['forecast_len']
    names=cfg['target_names']+['X_a','X_b']
    t=np.arange(0,101*(h+f),(h+f)/20)
    x=np.stack([np.sin(t/(h+f)+i)+i+2 for i in range(len(names))],-1).astype('float32')
    mask=np.ones_like(x,dtype=bool);mask[::3,-1]=False
    np.savez(path,time=t,values=x,mask=mask,names=np.array(names))


def test_actual_sixteen_train_valid_test_runs_share_labels_and_repeat_native_test(tmp_path):
    args=arguments(tmp_path)
    make_data(args.data_root,'physionet',n=5);make_mimic(args.data_root)
    make_industrial(args.dist_data,'dist');make_industrial(args.ghl_data,'ghl')
    common=[sys.executable,'scripts/run_shared_query_backbones.py','--data-root',str(args.data_root),
        '--dist-data',str(args.dist_data),'--ghl-data',str(args.ghl_data),'--seeds','2024',
        '--epochs','1','--batch-size','2','--max-samples-per-split','1','--small-model',
        '--chunk-size','32','--score-budget','8192']
    out=tmp_path/'all'
    result=subprocess.run(common+['--output',str(out)],cwd=ROOT,capture_output=True,text=True,timeout=300)
    logs='\n'.join(p.read_text()[-2500:] for p in out.glob('seed_*/*/*/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    summary=json.loads((out/'summary_mean_std.json').read_text())
    assert len(summary)==16 and all(r['complete'] and r['mse_mean'] is not None for r in summary)
    for dataset in DATASETS:
        dirs=[out/'seed_2024'/dataset/m/'results' for m in MODELS]
        for name in ('test_y_true.npy','test_y_mask.npy','test_var_idx.npy','test_window_id.npy'):
            arrays=[np.load(p/name) for p in dirs]
            assert all(np.array_equal(arrays[0],a) for a in arrays[1:]),(dataset,name)
        for path in dirs:
            protocol=json.loads((path/'metrics.json').read_text())['protocol']['graph_operator']
            assert protocol['query_aggregation']=='node_attention' and not protocol['query_relation_reuse']
            if path.parent.name=='mtan':
                assert protocol['native_kl_weight']==.001 and protocol['auxiliary_loss']
    repeat=tmp_path/'repeat'
    result=subprocess.run(common+['--output',str(repeat),'--datasets','mimic','--models','tpatchgnn','hipatch','mtan'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2500:] for p in repeat.glob('seed_*/*/*/run.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    for model in MODELS[:3]:
        a,b=[p/'seed_2024/mimic'/model/'results' for p in (out,repeat)]
        assert json.loads((a/'epoch_result.json').read_text())==json.loads((b/'epoch_result.json').read_text())
        np.testing.assert_array_equal(np.load(a/'test_y_pred.npy'),np.load(b/'test_y_pred.npy'))
        ra,rb=[json.loads((p/'reproducibility.json').read_text()) for p in (a,b)]
        assert ra['test_checkpoint']['tensor_sha256']==rb['test_checkpoint']['tensor_sha256']


def test_hipatch_torch_reductions_match_native_and_bypass_optional_external_kernels(monkeypatch):
    from baseline.patch_fusion.vendor import hipatch
    m=model('hipatch').eval();old=copy.deepcopy(m)
    for layer in old.core.modules():
        if isinstance(layer,hipatch.Intra_Inter_Patch_Graph_Layer):layer.torch_reductions=False
    expected=old(**batch());got=m(**batch())
    torch.testing.assert_close(got,expected,rtol=1e-6,atol=1e-7)
    got.square().sum().backward();expected.square().sum().backward()
    for (name,p),(_,q) in zip(m.named_parameters(),old.named_parameters()):
        if p.grad is None:assert q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,rtol=1e-5,atol=1e-6,msg=name)
    def forbidden(*args,**kwargs):raise AssertionError('External CUDA reduction path used')
    monkeypatch.setattr(hipatch,'scatter',forbidden)
    for layer in m.core.modules():
        if isinstance(layer,hipatch.Intra_Inter_Patch_Graph_Layer):monkeypatch.setattr(layer,'propagate',forbidden)
    torch.testing.assert_close(m(**batch()),got,rtol=0,atol=0)


@pytest.mark.parametrize('backbone',['tpatchgnn','hipatch','mtan'])
def test_native_packing_preserves_batch_and_observation_permutation(backbone):
    m=model(backbone).eval();b=batch()
    single=m(**b)
    doubled={k:torch.cat([v,v],0) for k,v in b.items()}
    twice=m(**doubled)
    torch.testing.assert_close(twice[:1],single,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(twice[1:],single,rtol=1e-5,atol=1e-6)
    perm=torch.randperm(b['batch_value'].shape[1])
    shuffled={k:v[:,perm] for k,v in b.items()}
    torch.testing.assert_close(m(**shuffled),single[:,perm],rtol=1e-5,atol=1e-6)


def test_mtan_kl_matches_native_distribution_and_trains_only_encoder():
    m=model('mtan').train()
    with pytest.raises(RuntimeError,match='must run forward'):m.auxiliary_loss()
    captured=[]
    hook=m.core.encoder.register_forward_hook(lambda module,args,out:captured.append(out))
    m(**batch());hook.remove()
    mu,logvar=captured[0].split(m.core.latent_dim,-1)
    q=torch.distributions.Normal(mu,(.5*logvar).exp())
    prior=torch.distributions.Normal(torch.zeros_like(mu),torch.ones_like(mu))
    expected=torch.distributions.kl_divergence(q,prior).sum(-1).mean()
    torch.testing.assert_close(m.core.kl,expected)
    torch.testing.assert_close(m.auxiliary_loss(),.001*expected)
    m.auxiliary_loss().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.core.encoder.parameters())
    assert all(p.grad is None for module in (m.query_y,m.query_x,m.readout,m.core.decoder) for p in module.parameters())


@pytest.mark.parametrize('weight',[-.1,float('nan'),float('inf'),True])
def test_invalid_kl_coefficients_are_rejected(weight):
    with pytest.raises(ValueError,match='kl_weight'):model('mtan',kl_weight=weight)


def test_mtan_empty_batch_does_not_reuse_previous_kl():
    m=model('mtan').eval();m(**batch())
    assert m.auxiliary_loss()>0
    empty=batch();empty['batch_pad_mask'].zero_()
    m(**empty)
    assert m.auxiliary_loss()==0


def test_actual_trainer_adds_native_kl_to_prediction_loss(tmp_path):
    from trainers.TPatchForecastTrainer import TPatchForecastTrainer
    from utils.tpatch_evaluation import variable_macro_loss
    m=model('mtan').train();reference=copy.deepcopy(m);b=batch()
    b['batch_value']=b['batch_value']/1000.  # Inputs and labels are MinMax-scaled in the experiment.
    rng=torch.get_rng_state()
    pred=reference(**b).squeeze(-1)
    forecast=variable_macro_loss(pred,b['batch_value'],b['batch_pred_mask'].bool() & b['batch_pad_mask'].bool(),b['batch_var_idx'],4)
    expected=forecast+reference.auxiliary_loss()
    expected.backward()
    torch.set_rng_state(rng)
    trainer=TPatchForecastTrainer(model=m,optimizer=torch.optim.SGD(m.parameters(),lr=0.),scheduler=None,scaler=None,
        model_save_dir_path=str(tmp_path),result_save_dir_path=str(tmp_path),max_epoch_num=1,
        do_inverse_scaling=False,global_args=dict(num_of_vals=4))
    actual=trainer.train_one_epoch([b])
    assert actual==pytest.approx(expected.item(),rel=1e-7)
    assert actual>forecast.item()
    for (name,p),(_,q) in zip(m.named_parameters(),reference.named_parameters()):
        if p.grad is None:assert q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,msg=name)

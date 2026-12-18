"""Regularization leakage gates, real-query losses and executable baseline runs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from datasets.RegularGridDataset import RegularGridDataset, previous_value
from models.regular import DAG, CrossLinear, XLinears
from test_tpatch_records import make_data
from data_processors import TPatchRecordProcessor

ROOT = Path(__file__).resolve().parents[1]


def test_locf_ties_empty_and_no_future_lookup():
    t = torch.tensor([.6,.2,.2],dtype=torch.float64)
    y = torch.tensor([10.,2.,4.])
    q = torch.tensor([0.,.2,.5,.6,.9],dtype=torch.float64)
    torch.testing.assert_close(previous_value(t,y,q),torch.tensor([0.,3.,3.,10.,10.]))
    assert not previous_value(t[:0],y[:0],q).any()


def packet():
    return dict(names=['Y2','X','Y1'],target_ids=[2,0],exogenous_ids=[1],
        history_seconds=3.,duration_seconds=5.,
        windows=[(0,2,5,0.)],time=np.array([0.,2.,3.,4.,4.9]),
        values=np.array([[1.,10.,2.],[3.,20.,4.],[999.,30.,999.],[888.,40.,888.],[777.,50.,777.]],dtype='float32'),
        mask=np.ones((5,3),dtype=bool))


def prepared(mode='FullExo'):
    g = dict(device='cpu')
    ds = RegularGridDataset(packet(),type='train',global_args=g,seq_len=6,
        known_future_exogenous_var_ids='all' if mode == 'FullExo' else [],use_exogenous=mode != 'NoExo')
    return g,ds,ds.collate_fn([ds[0]])


@pytest.mark.parametrize('cls',[DAG,CrossLinear,XLinears])
@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_target_order_backward_and_label_isolation(cls,mode):
    torch.manual_seed(3407)
    g,ds,b = prepared(mode)
    m = cls(g,d_model=8,d_ff=16,patch_len=2,n_heads=2,e_layers=1,dropout=0.)
    out = m(**b)
    mask = b['batch_pred_mask'].bool()
    assert out.shape == (*b['batch_value'].shape,1) and torch.isfinite(out).all()
    loss = (out.squeeze(-1)[mask]-b['batch_value'][mask]).square().mean()+m.auxiliary_loss()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval(); before = m(**b)
    b['batch_value'][mask] = float('nan')
    torch.testing.assert_close(before,m(**b))
    # Perturb actual source labels and re-collate, proving grids never use future Y.
    ds.packet['values'][2:,[0,2]] = -1e9
    after = ds.collate_fn([ds[0]])
    torch.testing.assert_close(b['batch_backbone_regular_history'],after['batch_backbone_regular_history'])
    torch.testing.assert_close(before,m(**after))
    assert g['regular_grid']['target_ids'] == [2,0]


def test_future_known_policy_and_hist_exo_persistence():
    _,ds,b = prepared()
    f = b['batch_backbone_regular_future'][0,:,0]
    torch.testing.assert_close(f,torch.tensor([30.,30.,40.,40.,50.]))
    g,_,b = prepared('HistExo')
    assert (b['batch_backbone_regular_future']==20).all()
    assert g['regular_grid']['known_future_exogenous_var_ids']==[]
    _,_,b = prepared('NoExo')
    assert b['batch_backbone_regular_history'].shape[-1] == 2
    assert b['batch_backbone_regular_future'].shape[-1] == 0


@pytest.mark.parametrize('dataset',['activity','mimic','physionet','ushcn'])
def test_record_window_origins_and_endpoints(tmp_path,dataset):
    make_data(tmp_path,dataset)
    g = {'device':'cpu'}
    data = TPatchRecordProcessor(g,dataset,data_root=tmp_path,max_samples_per_split=2).process()
    ds = RegularGridDataset(data['train_data'],type='train',global_args=g,seq_len=8)
    b = ds.collate_fn([ds[i] for i in range(len(ds))])
    assert b['batch_backbone_regular_history'].shape[:2] == (len(ds),8)
    m = DAG(g,d_model=8,d_ff=16,n_heads=2,e_layers=1,patch_len=2,dropout=0.)
    assert torch.isfinite(m(**b)).all()


def test_xlinear_provenance():
    root = ROOT/'models/regular/vendor'
    meta = json.loads((root/'PROVENANCE.json').read_text())
    assert hashlib.sha256((root/'xlinear.py').read_bytes()).hexdigest() == meta['sha256']


def test_launcher_preserves_batch_seed_device_and_refuses_reuse(tmp_path):
    out = tmp_path/'plan'
    cmd = [sys.executable,'scripts/run_regular_baselines.py','--config',
        'config/TPatchQueryFusion/processed/DIST.yaml','--output',str(out),
        '--device','cuda:1','--small-model','--plan-only']
    run = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    assert run.returncode == 0,run.stdout+run.stderr
    for cfg in out.glob('*/config.yaml'):
        c = yaml.safe_load(cfg.read_text())
        assert c['train_config']['batch_size']==1
        assert c['train_config']['random_seed']==3407
        assert c['train_config']['device']=='cuda:1'
    assert subprocess.run(cmd,cwd=ROOT,capture_output=True).returncode != 0


@pytest.mark.parametrize('record',[False,True])
def test_three_models_train_checkpoint_and_metrics(tmp_path,record):
    if record:
        make_data(tmp_path,'activity')
        config = ROOT/'config/TPatchQueryFusion/tpatch/activity.yaml'
        extra = ['--data-root',str(tmp_path)]
    else:
        t = np.arange(201,dtype=float)
        data = tmp_path/'data.npz'
        np.savez(data,time=t,values=np.column_stack([np.sin(t)+3,np.cos(t)+4,t+1]).astype('float32'),
                 mask=np.ones((201,3),dtype=bool),names=['Y','X','Y2'])
        c = yaml.safe_load((ROOT/'config/TPatchQueryFusion/processed/DIST.yaml').read_text())
        c['data_config']['data_processor_params'].update(split_blocks=1, history_len=12,forecast_len=4,target_names=['Y2','Y'])
        config = tmp_path/'config.yaml';config.write_text(yaml.safe_dump(c))
        extra = ['--data',str(data)]
    out = tmp_path/'run'
    run = subprocess.run([sys.executable,'scripts/run_regular_baselines.py','--config',str(config),
        '--output',str(out),'--epochs','1','--seq-len','8','--small-model',
        '--max-samples-per-split','2',*extra],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs = '\n'.join(p.read_text()[-3500:] for p in out.glob('*/run.log'))
    assert run.returncode == 0,run.stdout+run.stderr+logs
    for model in ('DAG','CrossLinear','XLinears'):
        run_dir = out/model
        metrics = json.loads((run_dir/'results/metrics.json').read_text())
        assert np.isfinite(metrics['test']['mse'])
        assert metrics['test']['forecast_window_count']==2
        assert (run_dir/'checkpoints/model.pth').exists()
        assert metrics['protocol']['regular_grid']['seq_len']==8
        assert metrics['protocol']['aggregation']=='global_mean_per_variable_then_equal_mean_available_variables'
        pred = np.load(run_dir/'results/test_y_pred.npy')
        actual = np.load(run_dir/'results/test_y_true.npy')
        mask = np.load(run_dir/'results/test_y_mask.npy').astype(bool)
        ids = np.load(run_dir/'results/test_var_idx.npy')
        mse = np.mean([((pred[mask & (ids==i)]-actual[mask & (ids==i)])**2).mean()
                       for i in metrics['protocol']['target_ids'] if (mask & (ids==i)).any()])
        assert metrics['test']['mse']==pytest.approx(mse,rel=1e-5)


@pytest.mark.parametrize('cls',[DAG,CrossLinear,XLinears])
@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_future_x_perturbation_respects_availability(cls,mode):
    torch.manual_seed(3407)
    g,ds,b = prepared(mode)
    m = cls(g,d_model=8,d_ff=16,patch_len=2,n_heads=2,e_layers=1,dropout=0.).eval()
    before = m(**b)
    ds.packet['values'][2:,1] += 100
    changed = ds.collate_fn([ds[0]])
    after = m(**changed)
    if mode == 'FullExo':
        assert not torch.allclose(before,after)
    else:
        torch.testing.assert_close(before,after,rtol=0,atol=0)


def test_native_history_versions_disable_future_extension():
    for cls in (CrossLinear,XLinears):
        g,_,b = prepared('HistExo')
        m = cls(g,d_model=8,d_ff=16,patch_len=2,n_heads=2,e_layers=1,dropout=0.,future_fusion=False)
        assert m.future_fusion is None
        assert torch.isfinite(m(**b)).all()
        assert g['regular_grid']['future_extension']=='history only'

"""Linear input regularization for all four record datasets and three models."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from datasets.RegularGridDataset import RegularGridDataset, linear_value
from models.regular import DAG, CrossLinear, XLinears
from test_regular_baselines import packet
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


def test_linear_values_duplicates_endpoints_singleton_and_empty():
    time = torch.tensor([2.,0.,2.,float('nan'),3.],dtype=torch.float64)
    value = torch.tensor([4.,0.,8.,99.,float('nan')])
    grid = torch.tensor([-1.,0.,.5,1.,2.,3.],dtype=torch.float64)
    torch.testing.assert_close(linear_value(time,value,grid),torch.tensor([0.,0.,1.5,3.,6.,6.]))
    assert not linear_value(time[:0],value[:0],grid).any()
    torch.testing.assert_close(linear_value(time[:1],value[:1],grid),torch.full((6,),4.))


def dataset(mode='FullExo',known='all'):
    g = {'device':'cpu'}
    ds = RegularGridDataset(packet(),type='train',global_args=g,seq_len=6,interpolation='linear',
        use_exogenous=mode != 'NoExo',known_future_exogenous_var_ids=known if mode == 'FullExo' else [])
    return g,ds,ds.collate_fn([ds[0]])


def test_linear_grid_uses_physical_time_and_keeps_original_labels():
    g,ds,b = dataset()
    h = b['batch_backbone_regular_history'][0]
    torch.testing.assert_close(h[:,0],torch.tensor([2.,2.5,3.,3.5,4.,4.]))
    torch.testing.assert_close(h[:,2],torch.tensor([10.,12.5,15.,17.5,20.,20.]))
    torch.testing.assert_close(b['batch_backbone_regular_future'][0,:,0],
                              torch.tensor([30.,35.,40.,40.+5./.9,50.]))
    assert b['batch_pred_mask'].sum()==6
    assert set(b['batch_value'][b['batch_pred_mask'].bool()].tolist())=={999.,888.,777.}
    assert g['regular_grid']['interpolation']=='linear'


@pytest.mark.parametrize('cls',[DAG,CrossLinear,XLinears])
@pytest.mark.parametrize('mode',['FullExo','HistExo','NoExo'])
def test_linear_label_isolation_and_future_x_availability(cls,mode):
    torch.manual_seed(3407)
    g,ds,b = dataset(mode)
    m = cls(g,d_model=8,d_ff=16,patch_len=2,n_heads=2,e_layers=1,dropout=0.).eval()
    before = m(**b)
    ds.packet['values'][2:,[0,2]] = float('nan')
    # Even after re-collation, future Y cannot affect regular inputs/predictions.
    changed = ds.collate_fn([ds[0]])
    torch.testing.assert_close(before,m(**changed))
    ds.packet['values'][2:,1] += 100
    after = m(**ds.collate_fn([ds[0]]))
    if mode == 'FullExo':
        assert not torch.allclose(before,after)
    else:
        torch.testing.assert_close(before,after,rtol=0,atol=0)
    before.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_undeclared_future_x_is_not_an_interpolation_endpoint():
    _,ds,b = dataset(known=[])
    torch.testing.assert_close(b['batch_backbone_regular_future'][0,:,0],torch.full((5,),20.))
    ds.packet['values'][2:,1] = -1e9
    changed = ds.collate_fn([ds[0]])
    torch.testing.assert_close(b['batch_backbone_regular_future'],changed['batch_backbone_regular_future'])


@pytest.mark.parametrize('name',['physionet','mimic','ushcn','activity'])
def test_linear_four_dataset_training_and_plan(tmp_path,name):
    make_data(tmp_path,name)
    out = tmp_path/'train'
    config = ROOT/f'config/TPatchQueryFusion/tpatch/{name}.yaml'
    source = yaml.safe_load(config.read_text())
    run = subprocess.run([sys.executable,'scripts/run_regular_baselines.py','--config',str(config),
        '--output',str(out),'--data-root',str(tmp_path),'--interpolation','linear',
        '--device','cpu','--epochs','1','--seq-len','8','--small-model',
        '--max-samples-per-split','2'],cwd=ROOT,capture_output=True,text=True,timeout=240)
    logs = '\n'.join(p.read_text()[-3500:] for p in out.glob('*/run.log'))
    assert run.returncode==0,run.stdout+run.stderr+logs
    for model in ('DAG','CrossLinear','XLinears'):
        path = out/model
        c = yaml.safe_load((path/'config.yaml').read_text())
        assert c['train_config']['batch_size']==source['train_config']['batch_size']
        assert c['train_config']['random_seed']==3407
        d = json.loads((path/'results/metrics.json').read_text())
        assert d['protocol']['regular_grid']['interpolation']=='linear'
        assert d['test']['forecast_window_count']==2
        assert (path/'checkpoints/model.pth').exists()
    # The documented CUDA command can be planned without CUDA or data access.
    plan = tmp_path/'cuda_plan'
    run = subprocess.run([sys.executable,'scripts/run_regular_baselines.py','--config',str(config),
        '--output',str(plan),'--interpolation','linear','--device','cuda:1','--plan-only'],
        cwd=ROOT,capture_output=True,text=True)
    assert run.returncode==0,run.stdout+run.stderr
    for p in plan.glob('*/config.yaml'):
        c = yaml.safe_load(p.read_text())
        assert c['train_config']['device']=='cuda:1'
        assert c['data_config']['dataset_params']['interpolation']=='linear'
        assert c['train_config']['batch_size']==source['train_config']['batch_size']


@pytest.mark.parametrize('cls',[DAG,CrossLinear,XLinears])
def test_prediction_grid_interpolates_to_original_y_times_before_mse(cls):
    """Known grid verifies exact timestamps, target IDs, loss and gradient weights."""
    from utils.tpatch_evaluation import variable_macro_loss
    g,ds,b = dataset()
    m = cls(g,d_model=8,d_ff=16,patch_len=2,n_heads=2,e_layers=1,dropout=0.)
    # Future grid times: 3,3.5,4,4.5,5; queries: 3,4,4.9 (not grid indices).
    grid = torch.tensor([[0.,100.],[1.,102.],[4.,108.],[9.,118.],[16.,132.]])
    class ToyCore(torch.nn.Module):
        def __init__(self,values,dag=False):
            super().__init__()
            self.values = torch.nn.Parameter(values.clone())
            self.dag = dag
        def forward(self,h,*args):
            out = self.values.unsqueeze(0).expand(len(h),-1,-1)
            return (out,0) if self.dag else out
    if cls is DAG:
        m.core = ToyCore(grid,dag=True)
    else:
        m.core = torch.nn.ModuleList([ToyCore(grid[:,j:j+1]) for j in range(2)])
    m.future_fusion = None
    pred = m(**b).squeeze(-1)
    mask = b['batch_pred_mask'].bool() & b['batch_pad_mask'].bool()
    id2 = mask & (b['batch_var_idx']==2)
    id0 = mask & (b['batch_var_idx']==0)
    expected2 = torch.tensor([0.,4.,14.6])
    expected0 = torch.tensor([100.,108.,129.2])
    torch.testing.assert_close(pred[id2],expected2)
    torch.testing.assert_close(pred[id0],expected0)
    truth = torch.tensor([999.,888.,777.])
    expected_mse = ((expected2-truth).square().mean()+(expected0-truth).square().mean())/2
    actual_mse = variable_macro_loss(pred,b['batch_value'],mask,b['batch_var_idx'],3)
    torch.testing.assert_close(actual_mse,expected_mse)
    # The 4.9 query lies 80% from 4.5 to 5.0. Both prediction endpoints get gradients.
    pred[id2][-1].backward()
    grad = m.core.values.grad[:,0] if cls is DAG else m.core[0].values.grad[:,0]
    torch.testing.assert_close(grad,torch.tensor([0.,0.,0.,.2,.8]))
    assert g['regular_grid']['prediction_interpolation']=='linear'

"""DAG output-MLP contract with irregular linear covariate alignment."""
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

from datasets.exogenous_alignment import linear_align
from test_tpatch_records import make_data
from test_native_future_backbones import CLASSES

ROOT = Path(__file__).resolve().parents[1]


def test_linear_interpolation_exact_duplicates_boundaries_and_empty():
    t = torch.tensor([3., 1., 1.])
    v = torch.tensor([30., 0., 20.])
    q = torch.tensor([0., 1., 2., 3., 4.])
    torch.testing.assert_close(linear_align(t, v, q), torch.tensor([10., 10., 20., 30., 30.]))
    torch.testing.assert_close(linear_align(t[:1], v[:1], q), torch.full_like(q, 30))
    assert (linear_align(t[:0], v[:0], q) == 0).all()
    assert linear_align(t, v, q[:0]).shape == (0,)


@pytest.mark.parametrize('dataset', ['activity', 'mimic', 'physionet', 'ushcn'])
@pytest.mark.parametrize('cls', CLASSES)
def test_packing_mlp_formula_future_isolation_and_gradients(tmp_path, dataset, cls):
    from data_processors import TPatchRecordProcessor
    from datasets import QueryFusionDataset, MTANQueryDataset
    from models.exogenous.mtan_adapter import MTANQueryFusion
    from utils.scaler import TPatchInputScaler
    make_data(tmp_path, dataset)
    g = {'device':'cpu'}
    data = TPatchRecordProcessor(g, dataset, data_root=tmp_path, max_samples_per_split=1).process()
    scaler = TPatchInputScaler(); scaler.fit(data['seen_data'])
    mtan = cls is MTANQueryFusion
    ds = (MTANQueryDataset if mtan else QueryFusionDataset)(
        scaler.transform(data['train_data']), type='train', global_args=g,
        patch_size=dict(activity=300, mimic=8, physionet=8, ushcn=2)[dataset],
        backbone_history='yx', include_future_x=False, future_alignment='linear',
        known_future_exogenous_var_ids='all')
    b = ds.collate_fn([ds[0]])
    params = dict(hid_dim=8, n_heads=1, fusion_mode='mlp')
    if mtan: params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
    else: params['n_layer'] = 1
    torch.manual_seed(3)
    m = cls(g, **params).eval()
    assert not m.future_x_causal and not ds.include_future_x
    q = b['batch_backbone_queries'][0]
    future = b['batch_node_type'][0] == 2
    assert future.any() and not b['batch_pred_mask'][0, future].any()
    prefix = 'batch_backbone_mtan_' if mtan else 'batch_backbone_'
    native_t = b[prefix+'times']
    if mtan: native_t = native_t[..., None].expand_as(b[prefix+'values'])
    observed = b[prefix+'mask'].bool()
    assert not (observed & (native_t >= b['batch_timestamp'][0, future].min())).any()
    # Independent NumPy interpolation on each known X variable.
    for col, vid in enumerate(sorted(ds.exogenous_var_ids)):
        take = b['batch_pad_mask'][0].bool() & (b['batch_var_idx'][0] == vid)
        take &= (b['batch_node_type'][0] == 0) | (b['batch_node_type'][0] == 2)
        t, v = b['batch_timestamp'][0, take].numpy(), b['batch_value'][0, take].numpy()
        times, inverse = np.unique(t, return_inverse=True)
        if len(t):
            vals = np.bincount(inverse, weights=v) / np.bincount(inverse)
            expected = np.interp(q.numpy(), times, vals)
        else: expected = np.zeros(len(q))
        np.testing.assert_allclose(b['batch_backbone_future_x'][0, :, col], expected, atol=2e-6, rtol=2e-6)
    changed = {k:v.clone() for k,v in b.items()}
    changed['batch_backbone_future_x'] += 2
    # Future X only changes the output fusion, never the backbone features.
    torch.testing.assert_close(m.encode_queries(b), m.encode_queries(changed))
    original = m(**b)
    assert not torch.allclose(original, m(**changed))
    changed = {k:v.clone() for k,v in b.items()}
    changed['batch_value'][changed['batch_pred_mask'].bool()] = float('nan')
    torch.testing.assert_close(m(**changed), original)
    features = m.encode_queries(b)
    base = m.decode(features)
    cat = torch.cat([base, b['batch_backbone_future_x']], -1)
    expected = m.fusion.linear2(torch.relu(m.fusion.linear1(cat)))
    slots = b['batch_backbone_query_slot']
    columns = m.target_column[b['batch_var_idx'].long()].clamp_min(0)
    expected = expected[torch.arange(len(base))[:,None], slots, columns]
    expected = torch.where(b['batch_pred_mask'].bool() & b['batch_pad_mask'].bool(), expected, 0)
    torch.testing.assert_close(original[...,0], expected)
    b['batch_backbone_future_x'].requires_grad_()
    loss = m(**b).square().mean()
    if mtan: loss += m.auxiliary_loss()
    loss.backward()
    assert b['batch_backbone_future_x'].grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.core.parameters())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert g['query_fusion_protocol']['future_alignment'] == 'linear'


def test_launcher_and_twelve_training_runs(tmp_path):
    out = tmp_path/'plan'
    run = subprocess.run(['bash','scripts/run_dag_mlp_linear.sh','all','records','--device','cuda:0'],
        cwd=ROOT, env={**os.environ,'PYTHON':sys.executable,'RUN_DIR':str(out),'DRY_RUN':'1'},
        text=True, capture_output=True)
    assert run.returncode == 0, run.stdout+run.stderr
    configs = list(out.glob('*/*/*/*/config.yaml'))
    assert len(configs) == 12
    for path in configs:
        c=yaml.safe_load(path.read_text()); p=c['data_config']['dataset_params']
        assert p['future_alignment']=='linear' and p['backbone_history']=='yx'
        assert not p['include_future_x']
        assert c['model_config']['model_params']['fusion_mode']=='mlp'
        assert not c['model_config']['model_params']['future_x_causal']
    for name in ('activity','mimic','physionet','ushcn'): make_data(tmp_path,name)
    out=tmp_path/'train'
    run=subprocess.run([sys.executable,'scripts/run_query_fusion.py','--output',str(out),
        '--data-root',str(tmp_path),'--backbones',*(c.__name__ for c in CLASSES),
        '--datasets','activity','mimic','physionet','ushcn','--variants','dag_mlp_linear',
        '--input-mode','FullExo','--small-model','--epochs','1','--batch-size','1',
        '--max-samples-per-split','1'],cwd=ROOT,text=True,capture_output=True,timeout=240)
    assert run.returncode==0,run.stdout+run.stderr+'\n'.join(p.read_text()[-1200:] for p in out.glob('*/*/*/*/run.log'))
    rows=json.loads((out/'summary.json').read_text())
    assert len(rows)==12 and all(r['exit_code']==0 for r in rows)
    protocols=list(out.glob('*/*/*/*/results/evaluation_protocol.json'))
    assert len(protocols)==12
    for path in protocols:
        p=json.loads(path.read_text())
        assert p['fusion']['future_alignment']=='linear'
        assert p['fusion']['backbone_future_x'] is False
        assert p['known_future_exogenous_var_ids']

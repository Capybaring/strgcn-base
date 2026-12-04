"""Future-X access and output-time isolation through real native backbones."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from models.exogenous.adapter import TPatchQueryFusion, HiPatchQueryFusion
from models.exogenous.mtan_adapter import MTANQueryFusion
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (TPatchQueryFusion, HiPatchQueryFusion, MTANQueryFusion)


def prepared(cls):
    torch.manual_seed(8)
    g = dict(num_of_vals=2, device='cpu', fusion_target_ids=[0],
             fusion_exogenous_ids=[1], fusion_backbone_ids=[0, 1],
             fusion_num_patches=2, query_fusion_protocol={}, native_future_x_input=True)
    params = dict(hid_dim=8, n_heads=1, fusion_mode='none', future_x_causal=True)
    if cls is MTANQueryFusion:
        params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
    else:
        params['n_layer'] = 1
    m = cls(g, **params).eval()
    b = dict(batch_value=torch.tensor([[100., 200.]]),
             batch_timestamp=torch.tensor([[.6, .9]]), batch_var_idx=torch.zeros(1, 2, dtype=torch.long),
             batch_node_type=torch.full((1, 2), 3), batch_pred_mask=torch.ones(1, 2),
             batch_pad_mask=torch.ones(1, 2), batch_backbone_queries=torch.tensor([[.6, .9]]),
             batch_backbone_query_slot=torch.tensor([[0, 1]]))
    if cls is MTANQueryFusion:
        v = torch.tensor([[[1., 0.], [0., 2.], [3., 0.], [0., 4.]]])
        t = torch.tensor([[.1, .2, .4, .7]])
        mask = v != 0
        prefix = 'batch_backbone_mtan_'
        late = (0, 3, 1)
    else:
        v = torch.zeros(1, 2, 2, 2)
        t = torch.zeros_like(v)
        v[0, 0, 0] = torch.tensor([1., 2.]); t[0, 0, 0] = torch.tensor([.1, .2])
        v[0, 0, 1, 0] = 3.; t[0, 0, 1, 0] = .4
        v[0, 1, 0, 1] = 4.; t[0, 1, 0, 1] = .7
        mask = v != 0
        prefix = 'batch_backbone_'
        late = (0, 1, 0, 1)
    b.update({prefix+'values': v, prefix+'times': t, prefix+'mask': mask})
    return m, b, prefix, late


@pytest.mark.parametrize('cls', CLASSES)
def test_late_x_is_blocked_but_becomes_useful_at_later_query(cls):
    m, b, prefix, late = prepared(cls)
    v = b[prefix+'values'].requires_grad_()
    original = m(**b)
    early_grad = torch.autograd.grad(original[0, 0].sum(), v, retain_graph=True)[0]
    late_grad = torch.autograd.grad(original[0, 1].sum(), v, retain_graph=True)[0]
    assert early_grad[late] == 0
    assert late_grad[late].abs() > 1e-10
    changed = {k: x.detach().clone() for k, x in b.items()}
    changed[prefix+'values'][late] += 100
    after = m(**changed)
    torch.testing.assert_close(after[:, 0], original[:, 0])
    assert not torch.allclose(after[:, 1], original[:, 1], atol=1e-7, rtol=1e-7)
    changed['batch_value'].fill_(float('nan'))
    torch.testing.assert_close(m(**changed), after)  # No future Y labels enter.
    loss = original.square().mean()
    if cls is MTANQueryFusion:
        loss += m.auxiliary_loss()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.core.parameters())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


@pytest.mark.parametrize('cls', CLASSES)
def test_matches_native_encoder_on_each_restricted_input_view(cls):
    m, b, prefix, late = prepared(cls)
    plain = copy.deepcopy(m)
    expected = m(**b)
    plain.future_x_causal = False
    for i, tau in enumerate(b['batch_backbone_queries'][0]):
        data = {k: v.detach().clone() for k, v in b.items()}
        mask = data[prefix+'mask'].clone()
        t = data[prefix+'times']
        mask[..., 1:] &= (t[..., None] if cls is MTANQueryFusion else t[..., 1:]) <= tau
        data[prefix+'mask'] = mask.to(data[prefix+'values'].dtype)
        data[prefix+'values'] = torch.where(mask, data[prefix+'values'], 0)
        data[prefix+'times'] = torch.where(mask.any(-1) if cls is MTANQueryFusion else mask, t, 0)
        torch.testing.assert_close(plain(**data)[:, i], expected[:, i])
    # Equal X prefixes are encoded together, without hiding Y or replacing heads.
    assert m.target_ids == [0] and m.exogenous_ids == [1]


@pytest.mark.parametrize('cls', CLASSES)
def test_prefix_reuse_and_ragged_query_batches(cls):
    from unittest.mock import patch
    m, b, prefix, late = prepared(cls)
    b['batch_backbone_queries'][0, 1] = .65  # Both queries have the same X prefix.
    method = 'encode' if cls is MTANQueryFusion else 'encode_queries'
    with patch.object(m.core, method, wraps=getattr(m.core, method)) as call:
        expected = m(**b)
        assert call.call_count == 1
    combined = {k: v.repeat(2, *([1]*(v.ndim-1))) for k, v in b.items()}
    combined['batch_pred_mask'][1, 0] = 0  # Second sample has only one real query.
    combined[prefix+'values'][1] *= 7
    actual = m(**combined)
    torch.testing.assert_close(actual[:1], expected)
    assert actual[1, 0] == 0
    single = {k: v[1:] for k, v in combined.items()}
    torch.testing.assert_close(actual[1:], m(**single))


def test_launcher_plans_twelve_y_only_full_exo_runs(tmp_path):
    out = tmp_path/'plan'
    run = subprocess.run(['bash', 'scripts/run_native_future_backbones.sh', 'all', 'records',
                          '--device', 'cuda:0'], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, 'PYTHON':sys.executable, 'RUN_DIR':str(out), 'DRY_RUN':'1'})
    assert run.returncode == 0, run.stdout+run.stderr
    configs = list(out.glob('*/*/*/*/config.yaml'))
    assert len(configs) == 12
    for path in configs:
        c = yaml.safe_load(path.read_text())
        assert c['model_config']['model_params']['future_x_causal']
        p = c['data_config']['dataset_params']
        assert p['backbone_history']=='yx' and p['include_future_x']
        assert p['known_future_exogenous_var_ids']=='all'


@pytest.mark.parametrize('dataset', ['activity', 'mimic', 'physionet', 'ushcn'])
@pytest.mark.parametrize('mtan', [False, True])
def test_future_x_is_packed_as_observations_but_never_targets(tmp_path, dataset, mtan):
    from data_processors import TPatchRecordProcessor
    from datasets import QueryFusionDataset, MTANQueryDataset
    make_data(tmp_path, dataset)
    g = {'device': 'cpu'}
    data = TPatchRecordProcessor(g, dataset, data_root=tmp_path, max_samples_per_split=1).process()
    ds = (MTANQueryDataset if mtan else QueryFusionDataset)(
        data['train_data'], type='train', global_args=g, backbone_history='yx',
        include_future_x=True, known_future_exogenous_var_ids='all',
        patch_size=dict(activity=300, mimic=8, physionet=8, ushcn=2)[dataset])
    b = ds.collate_fn([ds[0]])
    future = b['batch_node_type'] == 2
    assert future.any() and not b['batch_pred_mask'][future].any()
    prefix = 'batch_backbone_mtan_' if mtan else 'batch_backbone_'
    raw_t = b['batch_timestamp'][future].min()
    t = b[prefix+'times']
    if mtan:
        t = t[..., None].expand_as(b[prefix+'values'])
    observed = b[prefix+'mask'].bool()
    assert (observed[..., len(ds.packet['target_ids']):] &
            (t[..., len(ds.packet['target_ids']):] >= raw_t)).any()
    assert not (observed[..., :len(ds.packet['target_ids'])] &
                (t[..., :len(ds.packet['target_ids'])] >= raw_t)).any()


def test_twelve_native_future_training_runs(tmp_path):
    for name in ('activity', 'mimic', 'physionet', 'ushcn'):
        make_data(tmp_path, name)
    out = tmp_path/'train'
    run = subprocess.run([sys.executable, 'scripts/run_query_fusion.py', '--output', str(out),
        '--data-root', str(tmp_path), '--backbones', *(c.__name__ for c in CLASSES),
        '--datasets', 'activity', 'mimic', 'physionet', 'ushcn', '--variants', 'native_future',
        '--input-mode', 'FullExo', '--backbone-history', 'yx', '--small-model',
        '--epochs', '1', '--batch-size', '1', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert run.returncode == 0, run.stdout+run.stderr+'\n'.join(p.read_text()[-2000:] for p in out.glob('*/*/*/*/run.log'))
    rows = json.loads((out/'summary.json').read_text())
    assert len(rows)==12 and all(r['exit_code']==0 for r in rows)
    for path in out.glob('*/*/*/*/results/evaluation_protocol.json'):
        protocol=json.loads(path.read_text())
        assert protocol['known_future_exogenous_var_ids']
        assert protocol['fusion']['future_exogenous_input']

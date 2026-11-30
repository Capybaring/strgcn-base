"""Native X encoders, information isolation, matched plans and head parity."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from test_tpatch_records import make_data
from data_processors import TPatchRecordProcessor
from datasets import QueryFusionDataset, MTANQueryDataset
from models.exogenous.adapter import TPatchQueryFusion, HiPatchQueryFusion
from models.exogenous.mtan_adapter import MTANQueryFusion
from utils.scaler import TPatchInputScaler

ROOT = Path(__file__).resolve().parents[1]


def prepare(root, name, cls, inputs='FullExo'):
    torch.manual_seed(3407)
    make_data(root, name)
    g = dict(device='cpu')
    data = TPatchRecordProcessor(g, name, data_root=root, max_samples_per_split=2).process()
    scaler = TPatchInputScaler()
    scaler.fit(data['seen_data'])
    ds_cls = MTANQueryDataset if cls is MTANQueryFusion else QueryFusionDataset
    ds = ds_cls(scaler.transform(data['train_data']), type='train', global_args=g,
                patch_size=dict(activity=300, mimic=8, physionet=8, ushcn=2)[name],
                homogeneous_plugin=True, use_exogenous=inputs != 'NoExo',
                known_future_exogenous_var_ids=[] if inputs == 'HistExo' else 'all')
    params = dict(hid_dim=8, n_heads=1, plugin_hidden=8, plugin_heads=2,
                  fusion_mode='homogeneous')
    if cls is MTANQueryFusion:
        params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
    else:
        params.update(n_layer=1)
    return ds, cls(g, **params)


@pytest.mark.parametrize('cls', [TPatchQueryFusion, HiPatchQueryFusion, MTANQueryFusion])
@pytest.mark.parametrize('name', ['activity', 'mimic', 'physionet', 'ushcn'])
@pytest.mark.parametrize('inputs', ['FullExo', 'HistExo', 'NoExo'])
def test_native_encoder_head_isolation_and_gradients(tmp_path, cls, name, inputs):
    ds, model = prepare(tmp_path, name, cls, inputs)
    samples = [ds[0], ds[1]]
    b = ds.collate_fn(samples)
    raw_x = b['batch_pad_mask'].bool() & ((b['batch_node_type'] == 0) | (b['batch_node_type'] == 2))
    assert b['batch_homogeneous_mask'].sum() == raw_x.sum()
    assert b['batch_homogeneous_mtan_mask'].sum() == raw_x.sum()
    model.eval()
    features = model.encode_queries(b)
    if cls is MTANQueryFusion:
        z = model.core.encode(b['batch_backbone_mtan_values'], b['batch_backbone_mtan_times'],
                              b['batch_backbone_mtan_mask'], False)
        native = model.core.decoder(z, b['batch_backbone_queries'])[..., :len(model.target_ids)]
    else:
        native = model.core.forecasting(b['batch_backbone_queries'], b['batch_backbone_values'],
                    b['batch_backbone_times'], b['batch_backbone_mask'])[0, ..., :len(model.target_ids)]
    torch.testing.assert_close(model.decode(features), native)
    before = model(**b)
    from trainers.TPatchForecastTrainer import TPatchForecastTrainer
    trainer = object.__new__(TPatchForecastTrainer)
    trainer.model = model
    torch.testing.assert_close(trainer._predict(b), before.squeeze(-1))
    # Mutate query labels before collation: predictions and X remain unchanged.
    changed = []
    for sample, origin in samples:
        sample = sample.clone()
        changed.append((sample, origin))
    for j, (sample, _) in enumerate(changed):
        take = b['batch_pred_mask'][j, :len(sample)].bool()
        sample[take, 1] = 1e8
    altered = ds.collate_fn(changed)
    torch.testing.assert_close(before, model(**altered))
    for key in b:
        if key.startswith('batch_homogeneous_'):
            torch.testing.assert_close(b[key], altered[key])
    if inputs == 'NoExo':
        torch.testing.assert_close(model.fuse(features, b), features, rtol=0, atol=0)
    else:
        assert type(model.core) is type(model.fusion.core)
        assert not ({p.data_ptr() for p in model.core.parameters()} &
                    {p.data_ptr() for p in model.fusion.core.parameters()})
        xchanged = copy.deepcopy(b)
        for key in ('batch_homogeneous_values', 'batch_homogeneous_mtan_values'):
            xchanged[key] = xchanged[key] + 10
        assert not torch.equal(model.fuse(features, b), model.fuse(features, xchanged))
    model.train()
    pred = model(**b)
    loss = pred.square().mean()
    if cls is MTANQueryFusion:
        loss = loss + model.auxiliary_loss()
    loss.backward()
    assert torch.isfinite(pred).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if inputs != 'NoExo':
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.fusion.core.parameters())
        assert model.fusion.attention.in_proj_weight.grad.abs().sum() > 0


def test_comparison_script_matched_plans_and_device(tmp_path):
    for name in ('activity', 'mimic', 'physionet', 'ushcn'):
        make_data(tmp_path / 'data', name)
    output = tmp_path / 'runs'
    env = dict(os.environ, PYTHON=sys.executable, DRY_RUN='1', COMPARE='1',
               RUN_DIR=str(output), TPATCH_DATA_ROOT=str(tmp_path / 'data'))
    subprocess.run(['bash', 'scripts/run_homogeneous_query_fusion.sh', 'all', 'activity',
                    '--device', 'cuda:1'], cwd=ROOT, env=env, check=True)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['arguments']['device'] == 'cuda:1'
    for cls in ('TPatchQueryFusion', 'HiPatchQueryFusion', 'MTANQueryFusion'):
        configs = []
        for variant in ('voronoi', 'homogeneous'):
            c = yaml.safe_load((output / cls / 'activity/3407' / variant / 'config.yaml').read_text())
            original = yaml.safe_load((ROOT / 'config' / cls / 'tpatch/activity.yaml').read_text())
            assert c['train_config']['batch_size'] == original['train_config']['batch_size']
            assert c['train_config']['random_seed'] == 3407
            configs.append(c)
        a, b = configs
        assert a['train_config'] == b['train_config']
        b['data_config']['dataset_params'].pop('homogeneous_plugin')
        assert a['data_config'] == b['data_config']
        for c in configs:
            c.pop('model_config')
        assert a == b


@pytest.mark.parametrize('cls', [TPatchQueryFusion, HiPatchQueryFusion, MTANQueryFusion])
def test_mixed_empty_x_batch_and_padded_queries(tmp_path, cls):
    ds, model = prepare(tmp_path, 'activity', cls)
    b = ds.collate_fn([ds[0], ds[1]])
    model.eval()
    features = model.encode_queries(b)
    mixed = copy.deepcopy(b)
    mixed['batch_homogeneous_mask'][0] = 0
    mixed['batch_homogeneous_mtan_mask'][0] = 0
    fused = model.fuse(features, mixed)
    torch.testing.assert_close(fused[:1], features[:1], rtol=0, atol=0)
    torch.testing.assert_close(fused[1:], model.fuse(features, b)[1:])
    # A padded forecast slot must never become a key/value source.
    padded = copy.deepcopy(b)
    padded['batch_backbone_queries'] = torch.cat((b['batch_backbone_queries'],
                                                 torch.full((2, 1), 1e5)), dim=1)
    more_features = torch.cat((features, features[:, :1]), dim=1)
    torch.testing.assert_close(model.fuse(more_features, padded)[:, :-1], model.fuse(features, b))

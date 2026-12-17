import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_ghl import NAMES, TARGETS, EXOGENOUS, prepare
from scripts.run_regular_baselines import default_seq_len
from scripts.run_four_datasets import GRID, SEEDS
from data_processors import TPatchRecordProcessor, ExEnProcessedProcessor
from datasets.RegularGridDataset import RegularGridDataset
from test_tpatch_records import make_data


def test_ghl_original_fractional_duplicate_and_zero(tmp_path):
    t=np.array([0.,.5,.5,1.,2.]); values=np.arange(5*len(NAMES)).reshape(5,-1).astype(float)
    values[2,-1]=0.
    frame=pd.DataFrame(values,columns=NAMES);frame.insert(0,'Time',t)
    source=tmp_path/'normal.csv';frame.to_csv(source,index=False)
    archive=tmp_path/'GHL.npz';manifest=prepare(source,archive)
    assert manifest['duplicate_rows_merged']==1 and len(NAMES)==11 and len(EXOGENOUS)==5
    with np.load(archive) as z:
        np.testing.assert_array_equal(z['time'],[0.,.5,1.,2.]);assert z['mask'][1,-1] and z['values'][1,-1]==0.
        np.testing.assert_array_equal(z['values'][1],values[2])
    with pytest.raises(FileExistsError):prepare(source,archive)


def test_mimic_complete_roles_and_default_window(tmp_path):
    make_data(tmp_path,'mimic'); g={}; data=TPatchRecordProcessor(g,'mimic',data_root=tmp_path).process()
    p=data['train_data'];assert p['history_native']==12 and p['duration_native']==48
    assert len(p['target_ids'])==53 and len(p['exogenous_ids'])==43
    assert 52 in p['target_ids'] and 76 in p['exogenous_ids'] and 90 in p['exogenous_ids']
    ds=RegularGridDataset(p,type='train',global_args=g,seq_len=12,interpolation='linear')
    b=ds.collate_fn([ds[0]]); assert b['batch_backbone_regular_history'].shape[1]==12
    assert b['batch_backbone_regular_future'].shape[1]==37
    assert float(b['batch_backbone_regular_position'][b['batch_pred_mask'].bool()].max())==pytest.approx(36.)


@pytest.mark.parametrize('dataset,history,future',[('physionet',24,25),('mimic',12,37),('dist',30,11),('ghl',300,101)])
def test_protocol_grid(dataset,history,future):
    suffix=f'processed/{dataset.upper()}' if dataset in ('dist','ghl') else f'tpatch/{dataset}'
    config=yaml.safe_load((ROOT/'config/TPatchQueryFusion'/f'{suffix}.yaml').read_text())
    assert default_seq_len(config)==history==GRID[dataset]
    h,f={'physionet':(24,24),'mimic':(12,36),'dist':(1800,600),'ghl':(300,100)}[dataset]
    packet=dict(names=['Y','X'],target_ids=[0],exogenous_ids=[1], history_seconds=h,duration_seconds=h+f,windows=[(0,1,2,0.)], time=np.array([0.,h]), values=np.ones((2,2)),mask=np.ones((2,2),dtype=bool))
    g={};ds=RegularGridDataset(packet,type='train',global_args=g,seq_len=history)
    assert ds.pred_len==future
    assert tuple(SEEDS)==(2024,2025,2026,2027,2028)


def test_legacy_zero_rule_is_explicit_opt_in(tmp_path):
    p=tmp_path/'tiny.npz'; v=np.tile(np.array([0.,1.]),(31,1));v[1::2,0]=2
    np.savez(p,time=np.arange(31.),values=v,mask=np.ones_like(v,dtype=bool),names=['Y','X'])
    g={'exen_data_path':str(p)}; args=dict(history_len=2,forecast_len=2,target_names=['Y'])
    assert ExEnProcessedProcessor(g,**args).process()['train_data']['mask'][0,0]
    assert not ExEnProcessedProcessor(g,**args,zero_as_missing=True).process()['train_data']['mask'][0,0]


def test_five_seed_summary_preserves_missing_and_sample_std(tmp_path):
    from scripts.run_four_datasets import save_summary
    rows = []
    for seed, mse in [(2024, 1.), (2025, 3.), (2026, None)]:
        p = tmp_path/f'seed_{seed}'/'ghl'/'DAG'/'DAG'/'results'
        p.mkdir(parents=True)
        if mse is not None:
            (p/'metrics.json').write_text(json.dumps({'test': {'mse': mse, 'mae': mse/2}}))
        rows.append(dict(model='DAG', dataset='ghl', seed=seed, exit_code=0))
    save_summary(tmp_path, rows, SEEDS)
    summary = json.loads((tmp_path/'summary_mean_std.json').read_text())[0]
    assert summary['completed_seeds'] == [2024, 2025] and not summary['complete']
    assert summary['mse_mean'] == 2 and summary['mse_std'] == pytest.approx(2**.5)
    assert rows[-1]['status'] == 'failed'


@pytest.mark.parametrize('name,history,forecast,patch', [('DIST',1800,600,60), ('GHL',300,100,5)])
def test_all_industrial_model_configs_share_window_protocol(name,history,forecast,patch):
    paths=list((ROOT/'config').glob(f'*/processed/{name}.yaml'))
    assert paths
    for p in paths:
        config=yaml.safe_load(p.read_text())
        d=config['data_config']; params=d['data_processor_params']
        assert (params['history_len'],params['forecast_len']) == (history,forecast), p
        if 'patch_size' in d['dataset_params']:
            assert d['dataset_params']['patch_size'] == patch, p
        assert params.get('zero_as_missing',False) is False
        assert config['train_config']['batch_size'] == 1, p

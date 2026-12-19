from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from data_processors import PreparedLinearProcessor
from datasets import PreparedLinearDataset
from scripts.run_prepared_linear import build_config,REGULAR,IRREGULAR,summarize


def archive(tmp_path):
    folder=tmp_path/'dist';folder.mkdir()
    manifest=dict(dataset='dist',history=3.,forecast=4.,time_unit='seconds',history_grid_points=2)
    (folder/'manifest.json').write_text(json.dumps(manifest))
    np.savez(folder/'metadata.npz',names=['Y','X'],target_ids=[0],exogenous_ids=[1],static_ids=[],
             history_grid=[0.,1.5],future_grid=[3.,4.5,6.,7.],train_minimum=[0.,0.],train_maximum=[1.,1.])
    a=dict(sample_start=[0.],sample_record_id=[''],history_time=[0.,0.,2.,2.],history_value=[1.,2.,3.,4.],history_var_id=[0,1,0,1],history_offsets=[0,4],
           future_x_time=[3.,7.],future_x_value=[5.,6.],future_x_var_id=[1,1],future_x_offsets=[0,2],
           target_time=[3.5,6.5],target_value=[7.,8.],target_var_id=[0,0],target_offsets=[0,2],
           query_time=[3.5,6.5],query_offsets=[0,2],target_query_index=[0,1],
           regular_history=np.ones((1,2,2)),regular_history_status=np.ones((1,2,2)),
           regular_future_x=np.ones((1,4,1))*41,regular_future_x_status=np.ones((1,4,1)),
           aligned_future_x=[[71.],[73.]],aligned_future_x_status=[[2],[2]])
    for split in ('train','valid','test'):np.savez(folder/f'{split}.npz',**a)
    return tmp_path


@pytest.mark.parametrize('use_exogenous',[True,False])
@pytest.mark.parametrize('backbone',['regular','tpatch','hipatch','mtan','raw'])
def test_prepared_values_labels_and_short_final_interval(tmp_path,backbone,use_exogenous):
    root=archive(tmp_path);g={}
    packets=PreparedLinearProcessor(g,root,'dist').process()
    ds=PreparedLinearDataset(packets,'train',g,backbone=backbone,patch_size=1.,use_exogenous=use_exogenous)
    b=ds.collate_fn([0]);m=b['batch_pred_mask'].bool()
    torch.testing.assert_close(b['batch_value'][m],torch.tensor([7.,8.]))
    if backbone=='regular':
        assert b['batch_backbone_regular_future'].eq(41).all()
        assert b['batch_backbone_regular_future'].shape[-1] == int(use_exogenous)
        # Final grid interval is 6 to 7; 6.5 must have interpolation weight 0.5.
        assert float(b['batch_backbone_regular_weight'][m][-1])==pytest.approx(.5,abs=1e-6)
    elif backbone!='raw':
        assert b['batch_backbone_future_x'].shape[-1] == int(use_exogenous)
        if use_exogenous:
            torch.testing.assert_close(b['batch_backbone_future_x'][0,:,0],torch.tensor([71.,73.]))
        # These values deliberately differ from reinterpolating raw X.
    ds.a['target_value'][:]=1e6
    after=ds.collate_fn([0])
    for key in b:
        if key.startswith('batch_backbone_'):torch.testing.assert_close(b[key],after[key])


def test_clinical_scaler_required_and_frozen(tmp_path):
    root=archive(tmp_path);(root/'dist').rename(root/'mimic')
    manifest=json.loads((root/'mimic/manifest.json').read_text());manifest['dataset']='mimic'
    (root/'mimic/manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError,match='prepare_clinical_scalers'):
        PreparedLinearProcessor({},root,'mimic').process()
    np.savez(root/'mimic/clinical_seen_scaler.npz',minimum=[1.,2.],ranges=[2.,4.])
    g={};p=PreparedLinearProcessor(g,root,'mimic').process()
    ds=PreparedLinearDataset(p,'train',g,normalization='clinical_seen')
    np.testing.assert_array_equal(ds.minimum,[1.,2.]);np.testing.assert_array_equal(ds.scale,[2.,4.])
    np.testing.assert_array_equal(ds.normalized(np.array([0.]),[0],np.array([0])),[0.])


def test_runner_configuration_and_incomplete_summary(tmp_path):
    root=archive(tmp_path)
    args=SimpleNamespace(data_root=root,max_samples_per_split=None,aggregation='hierarchical_mean',small_model=True,batch_size=32,device='cpu',epochs=None)
    for model in REGULAR+IRREGULAR:
        c=build_config(args,model,'dist',2025,'FullExo')
        assert c['train_config']['random_seed']==2025 and c['train_config']['batch_size']==32
        assert c['data_config']['dataset_params']['normalization']=='train_minmax'
    summarize(tmp_path,[dict(model='DAG',dataset='dist',input_mode='FullExo',seed=2024,status='complete',mse=1.,mae=.2)], [2024,2025,2026,2027,2028])
    row=json.loads((tmp_path/'summary_mean_std.json').read_text())[0]
    assert not row['complete'] and row['completed_seeds']==[2024] and row['mse_mean']==1.

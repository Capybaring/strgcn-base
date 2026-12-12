"""The historic six baseline methods with only training seeds and run paths changed."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from test_tpatch_records import make_data

ROOT=Path(__file__).resolve().parents[1]


def test_all_72_plans_preserve_baseline_methods_and_hyperparameters(tmp_path):
    out=tmp_path/'plan'
    env=dict(os.environ,PYTHON=sys.executable,RUN_DIR=str(out),DRY_RUN='1',JOBS='3',GROUP='all',
             BATCH_SIZE='1',SEED='3407',TIME_DECAY='1',LAG_DCF='1')
    env.pop('EPOCHS',None)
    result=subprocess.run(['bash','scripts/run_six_baselines_multiseed.sh','records','--device','cuda:2'],
                          cwd=ROOT,env=env,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    rows=json.loads((out/'planned_runs.json').read_text())
    assert len(rows)==72 and {r['seed'] for r in rows}=={2025,2026,2027}
    assert len({r['path'] for r in rows})==72
    for row in rows:
        c=yaml.safe_load((Path(row['path'])/'config.yaml').read_text())
        source_name='TPatchQueryFusion' if row['family']=='regular' else row['model']
        source=yaml.safe_load((ROOT/f"config/{source_name}/tpatch/{row['dataset']}.yaml").read_text())
        assert c['train_config']['random_seed']==row['seed']
        assert c['train_config']['batch_size']==(192 if row['dataset']=='ushcn' else 32)
        assert c['train_config']['trainer_params']['max_epoch_num']==source['train_config']['trainer_params']['max_epoch_num']
        assert c['train_config']['optimizer_params']==source['train_config']['optimizer_params']
        assert c['train_config']['scheduler_params']==source['train_config']['scheduler_params']
        assert c['data_config']['data_processor_params']['split_seed']==42
        dp=c['data_config']['dataset_params']
        if row['family']=='regular':
            assert dp['interpolation']=='linear' and c['model_config']['model_params']['future_fusion']
        else:
            assert dp['backbone_history']=='yx' and dp['future_alignment']=='linear' and not dp['include_future_x']
            assert c['model_config']['model_params']['fusion_mode']=='mlp'
    assert json.loads((out/'manifest.json').read_text())['epochs_override'] is None


@pytest.mark.parametrize('group',['regular','irregular'])
def test_independent_group_entries(tmp_path,group):
    out=tmp_path/group
    result=subprocess.run([sys.executable,'scripts/run_six_baselines_multiseed.py','--output',str(out),
        '--group',group,'--datasets','ushcn','--plan-only','--jobs','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    rows=json.loads((out/'planned_runs.json').read_text())
    assert len(rows)==9 and all(r['family']==group and r['batch_size']==192 for r in rows)


def test_all_models_seeds_datasets_train_and_summarize(tmp_path):
    for dataset in ['activity','mimic','physionet','ushcn']:make_data(tmp_path/'data',dataset,n=5)
    out=tmp_path/'train'
    result=subprocess.run([sys.executable,'scripts/run_six_baselines_multiseed.py',
        '--output',str(out),'--data-root',str(tmp_path/'data'),'--device','cpu','--jobs','3',
        '--epochs','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=480)
    logs='\n'.join(p.read_text()[-1500:] for p in out.glob('seed_*/*/*.log'))
    assert result.returncode==0,result.stdout+result.stderr+logs
    rows=json.loads((out/'summary_all_seeds.json').read_text())
    assert len(rows)==72 and all(r['status']=='complete' for r in rows)
    assert all(r['batch_size']==(192 if r['dataset']=='ushcn' else 32) for r in rows)
    summaries=json.loads((out/'summary_mean_std.json').read_text())
    assert len(summaries)==24 and all(r['complete'] and r['completed_seeds']==[2025,2026,2027] for r in summaries)
    assert all(r['mse_std'] is not None and r['mae_std'] is not None for r in summaries)


def test_missing_data_is_not_reported_as_success(tmp_path):
    out=tmp_path/'missing'
    result=subprocess.run([sys.executable,'scripts/run_six_baselines_multiseed.py','--output',str(out),
        '--data-root',str(tmp_path/'no_data'),'--datasets','ushcn'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode!=0
    summary=json.loads((out/'summary_mean_std.json').read_text())
    assert len(summary)==6 and all(not r['complete'] and r['mse_mean'] is None for r in summary)


def test_summary_uses_sample_std_and_marks_missing_seed(tmp_path):
    spec=importlib.util.spec_from_file_location('six',ROOT/'scripts/run_six_baselines_multiseed.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[dict(model='DAG',dataset='ushcn',seed=s,status='complete',mse=v,mae=v/2)
          for s,v in [(2025,1.),(2026,3.),(2027,5.)]]
    module.save_summary(tmp_path,rows)
    result=json.loads((tmp_path/'summary_mean_std.json').read_text())[0]
    assert result['complete'] and result['mse_mean']==3. and result['mse_std']==2.
    assert result['mae_mean']==1.5 and result['mae_std']==1.
    rows[-1]['status']='missing'
    module.save_summary(tmp_path,rows)
    result=json.loads((tmp_path/'summary_mean_std.json').read_text())[0]
    assert not result['complete'] and result['completed_seeds']==[2025,2026]

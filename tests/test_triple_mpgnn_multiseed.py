"""Multi-seed launch isolation, fixed mean architecture and result aggregation."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('architecture', ['triple', 'causal_graph'])
@pytest.mark.parametrize('jobs', [1, 3])
def test_plans_all_seeds_and_datasets_despite_old_environment(tmp_path, jobs, architecture):
    out = tmp_path/'run'
    env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(out), JOBS=str(jobs), DRY_RUN='1',
               BATCH_SIZE='32', SEED='3407', LAYERS='3', FUSION_AGGREGATION='attention',
               LAG_DCF='1', TIME_DECAY='0', INPUT_MODE='FullExo', EPOCHS='50')
    result = subprocess.run(['bash',f'scripts/run_{architecture}_mpgnn_multiseed.sh','--device','cpu'],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['seeds'] == [2025,2026,2027] and manifest['jobs'] == jobs
    assert manifest['mpgnn_operator_count'] == (3 if architecture=='triple' else 1)
    assert manifest['feature_aggregation'] == ('mean' if architecture=='triple' else 'attention')
    assert manifest['feature_parameter_sharing'] == (architecture=='causal_graph')
    configs = list(out.glob('seed_*/FullExo/*/config.yaml'))
    assert len(configs) == 12
    for path in configs:
        config = yaml.safe_load(path.read_text())
        assert config['train_config']['random_seed'] == int(path.parents[2].name.split('_')[1])
        assert config['train_config']['batch_size'] == (192 if path.parent.name=='ushcn' else 32)
        assert config['train_config']['trainer_params']['max_epoch_num'] == 50
        assert config['data_config']['data_processor_params']['split_seed'] == 42
        model = config['model_config']['model_params']
        assert model['n_layer'] == 1
        if architecture=='triple': assert model['fusion_aggregation'] == 'mean'
        assert config['model_config']['model_name'] == ('TripleMPGNN' if architecture=='triple' else 'CausalGraphMPGNN')
        assert not model['use_dcf_lag'] and not model['use_time_decay']
    assert all((out/f'seed_{seed}.log').exists() for seed in [2025,2026,2027])
    assert len(json.loads((out/'seed_status.json').read_text())) == 3


@pytest.mark.parametrize('architecture', ['triple', 'causal_graph'])
def test_three_parallel_seeds_train_all_four_datasets(tmp_path, architecture):
    for dataset in ['activity','mimic','physionet','ushcn']:
        make_data(tmp_path/'data', dataset, n=5)
    out = tmp_path/'train'
    result = subprocess.run([sys.executable,f'scripts/run_{architecture}_mpgnn_multiseed.py',
        '--output',str(out),'--device','cpu','--data-root',str(tmp_path/'data'),
        '--jobs','3','--epochs','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    assert result.returncode == 0, result.stdout+result.stderr
    rows = json.loads((out/'summary_all_seeds.json').read_text())
    assert len(rows) == 12 and {r['seed'] for r in rows} == {2025,2026,2027}
    for row in rows:
        assert row['exit_code'] == 0 and row['mse'] is not None
        metrics = json.loads((out/f"seed_{row['seed']}"/'FullExo'/row['dataset']/'results/metrics.json').read_text())
        protocol = metrics['protocol']['graph_operator']
        assert not protocol['dcf_lag'] and not protocol['time_decay']
        if architecture=='triple':
            assert protocol['mpgnn_operator_count'] == 3 and protocol['fusion_aggregation'] == 'mean'
        else:
            assert protocol['feature_operator'].startswith('shared QKV causal attention')
            assert 'legal-edge mean' in protocol['fusion']
    aggregate = json.loads((out/'summary_mean_std.json').read_text())
    assert len(aggregate) == 4 and all(r['complete'] and r['mse_std'] is not None for r in aggregate)


def test_partial_results_are_explicit_and_use_sample_std(tmp_path):
    spec = importlib.util.spec_from_file_location('multi', ROOT/'scripts/run_triple_mpgnn_multiseed.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for seed,value in [(2025,1.),(2026,3.)]:
        path = tmp_path/f'seed_{seed}'; path.mkdir()
        (path/'summary.json').write_text(json.dumps([dict(dataset='ushcn',input_mode='FullExo',
            seed=seed,exit_code=0,mse=value,mae=value/2)]))
    result = module.summarize(tmp_path, ['ushcn'], 'FullExo')[0]
    assert not result['complete'] and result['completed_seeds'] == [2025,2026]
    assert result['mse_mean'] == 2. and result['mse_std'] == pytest.approx(2**.5)


@pytest.mark.parametrize('architecture', ['triple', 'causal_graph'])
def test_training_failure_is_reported_and_does_not_mark_complete(tmp_path, architecture):
    out = tmp_path/'failed'
    result = subprocess.run([sys.executable,f'scripts/run_{architecture}_mpgnn_multiseed.py',
        '--output',str(out),'--device','cpu','--datasets','ushcn','--data-root',str(tmp_path/'missing'),
        '--jobs','3','--epochs','1'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert result.returncode != 0
    statuses = json.loads((out/'seed_status.json').read_text())
    assert len(statuses) == 3 and all(r['exit_code'] != 0 for r in statuses)
    summary = json.loads((out/'summary_mean_std.json').read_text())[0]
    assert not summary['complete'] and summary['completed_seeds'] == [] and summary['mse_mean'] is None



def test_decay_entry_plans_three_seeds_four_datasets(tmp_path):
    out = tmp_path/'decay'
    env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(out), DRY_RUN='1',
        BATCH_SIZE='32', SEED='3407', TIME_DECAY='0', LAG_DCF='1', JOBS='3', INPUT_MODE='FullExo', EPOCHS='50')
    result = subprocess.run(['bash','scripts/run_causal_graph_mpgnn_decay_multiseed.sh','--device','cpu'],
                            cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode == 0,result.stdout+result.stderr
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['time_decay'] and manifest['time_decay_scope']=='feature attention only'
    assert manifest['seeds']==[2025,2026,2027] and not manifest['dcf_lag']
    paths = list(out.glob('seed_*/FullExo/*/config.yaml'))
    assert len(paths)==12
    for path in paths:
        c=yaml.safe_load(path.read_text())
        assert c['model_config']['model_params']['use_time_decay']
        assert not c['model_config']['model_params']['use_dcf_lag']
        assert c['train_config']['batch_size']==(192 if path.parent.name=='ushcn' else 32)
        assert c['train_config']['random_seed']==int(path.parents[2].name.split('_')[1])


@pytest.mark.parametrize('dataset',['activity','mimic','physionet','ushcn'])
def test_decay_three_seeds_complete_training(tmp_path,dataset):
    make_data(tmp_path/'data',dataset,n=5);out=tmp_path/'train'
    result=subprocess.run([sys.executable,'scripts/run_causal_graph_mpgnn_multiseed.py',
        '--output',str(out),'--device','cpu','--datasets',dataset,'--data-root',str(tmp_path/'data'),
        '--time-decay','--jobs','3','--epochs','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    for seed in [2025,2026,2027]:
        protocol=json.loads((out/f'seed_{seed}'/'FullExo'/dataset/'results/metrics.json').read_text())['protocol']['graph_operator']
        assert protocol['time_decay'] and not protocol['dcf_lag']
        assert 'additive time-decay' in protocol['architecture']
        assert 'legal-edge mean' in protocol['fusion']
    assert json.loads((out/'summary_mean_std.json').read_text())[0]['complete']

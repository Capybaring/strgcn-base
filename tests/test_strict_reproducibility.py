"""Fresh-process settings, independent RNG streams, repeated train/test artifacts."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from utils.reproducibility import loader_parameters, state_dict_fingerprint, strict_environment
from test_mimic_12h36h_exogenous import make_mimic

ROOT=Path(__file__).resolve().parents[1]


class WorkerRandomDataset(Dataset):
    def __len__(self):return 12
    def __getitem__(self,index):
        return index,random.random(),np.random.random(),float(torch.rand(()))


def python_collate(batch):
    # This test checks worker RNGs, not platform-specific tensor shared memory.
    return batch


def test_worker_python_numpy_torch_rngs_are_repeated_with_two_spawn_workers(monkeypatch):
    monkeypatch.setenv('PYTHONHASHSEED','2024')
    def run():
        loader=DataLoader(WorkerRandomDataset(),batch_size=3,num_workers=2,
            multiprocessing_context='spawn',collate_fn=python_collate,timeout=30,
            **loader_parameters({},2024,0,True))
        return list(loader)
    a=run()
    random.seed(11);np.random.seed(13);torch.manual_seed(17)
    assert a==run()


def test_validation_and_dropout_draws_do_not_change_training_batch_order():
    def run(noise):
        loader=DataLoader(range(35),batch_size=4,shuffle=True,**loader_parameters({},2024,0,True))
        before=[b.tolist() for b in loader]
        if noise:
            torch.rand(500)
            valid=DataLoader(range(35),batch_size=4,**loader_parameters({},2024,1,True))
            list(valid);list(valid)
            test=DataLoader(range(35),batch_size=4,**loader_parameters({},2024,2,True))
            list(test)
        return before,[b.tolist() for b in loader]
    assert run(False)==run(True)


def test_bootstrap_sets_hash_seed_before_python_and_torch_and_records_strict_flags(tmp_path):
    config=tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump(dict(train_config=dict(random_seed=2024,strict_reproducibility=True))))
    script=tmp_path/'bootstrap.py'
    script.write_text(f'''import sys,os,json
sys.path.insert(0,{str(ROOT)!r})
from utils.reproducibility import bootstrap_cli,configure,runtime_manifest
assert 'torch' not in sys.modules
seed=bootstrap_cli({str(config)!r})
assert 'torch' not in sys.modules
configure(seed,True)
report=runtime_manifest(seed,True,'cpu',{str(ROOT)!r})
report['hash_probe']=hash('repeatable-string')
print(json.dumps(report))
''')
    reports=[]
    for old_hash in ('17','18'):
        result=subprocess.run([sys.executable,str(script)],cwd=ROOT,
            env={**os.environ,'PYTHONHASHSEED':old_hash,'CUBLAS_WORKSPACE_CONFIG':'invalid',
                 'OMP_NUM_THREADS':'3','MKL_NUM_THREADS':'3'},capture_output=True,text=True,timeout=60)
        assert result.returncode==0,result.stdout+result.stderr
        reports.append(json.loads(result.stdout.strip().splitlines()[-1]))
    a,b=reports
    assert a['hash_probe']==b['hash_probe']
    assert a['deterministic_algorithms'] and not a['deterministic_warn_only']
    assert a['cudnn_deterministic'] and not a['cudnn_benchmark']
    assert a['environment']==dict(PYTHONHASHSEED='2024',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    assert a['cpu_threads']==a['interop_threads']==1
    assert a['sdpa']==dict(math=True,flash=False,memory_efficient=False,cudnn=False)
    assert a['source']['source_sha256']==b['source']['source_sha256']


def test_fingerprint_is_for_values_not_tensor_order_and_detects_parameter_changes():
    state=dict(b=torch.tensor(True),a=torch.tensor(1.),c=torch.arange(5),d=torch.zeros(2,dtype=torch.bfloat16))
    assert state_dict_fingerprint(state)==state_dict_fingerprint(dict(reversed(list(state.items()))))
    changed={k:v.clone() for k,v in state.items()};changed['a']+=.01
    assert state_dict_fingerprint(state)!=state_dict_fingerprint(changed)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_two_fresh_process_runs_repeat_full_training_validation_test_and_best_weights(tmp_path,device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable; strict CUDA repetition requires a CUDA machine')
    make_mimic(tmp_path/'data')
    for index in (1,2):
        out=tmp_path/f'run{index}'
        # Deliberately start the runner under different hash seeds. It must seed
        # each actual training subprocess, not just the runner itself.
        result=subprocess.run([sys.executable,'scripts/run_mimic_24h24h_relation_attention.py',
            '--data-root',str(tmp_path/'data'),'--output',str(out),'--device',device,
            '--seeds','2024','--epochs','3','--batch-size','2','--max-samples-per-split','3'],
            cwd=ROOT,env={**os.environ,'PYTHONHASHSEED':str(10+index)},
            capture_output=True,text=True,timeout=240)
        logs='\n'.join(p.read_text()[-3000:] for p in out.glob('seed_*/*/mimic/run.log'))
        assert result.returncode==0,result.stdout+result.stderr+logs
        manifest=json.loads((out/'manifest.json').read_text())
        assert manifest['strict_reproducibility']
    for mode in ('FullExo','NoExo'):
        a,b=[tmp_path/f'run{i}/seed_2024/{mode}/mimic' for i in (1,2)]
        ca,cb=[yaml.safe_load((p/'config.yaml').read_text()) for p in (a,b)]
        assert ca==cb and ca['train_config']['strict_reproducibility']
        assert ca['model_config']['model_params']['dropout']==.1  # Active training dropout.
        assert json.loads((a/'results/epoch_result.json').read_text())==json.loads((b/'results/epoch_result.json').read_text())
        ra,rb=[json.loads((p/'results/reproducibility.json').read_text()) for p in (a,b)]
        assert ra['deterministic_algorithms'] and not ra['deterministic_warn_only']
        assert ra['best_epoch']==rb['best_epoch']
        assert ra['best_validation_score']==rb['best_validation_score']
        assert ra['test_checkpoint']['tensor_sha256']==rb['test_checkpoint']['tensor_sha256']
        assert ra['source']['source_sha256']==rb['source']['source_sha256']
        ma,mb=[json.loads((p/'results/metrics.json').read_text()) for p in (a,b)]
        assert ma['best_validation']==mb['best_validation'] and ma['test']==mb['test']
        assert ma['protocol']['reproducibility']['enabled']
        sa,sb=[torch.load(p/'checkpoints/model.pth',map_location='cpu',weights_only=True) for p in (a,b)]
        assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa)
        for file in ('test_y_pred.npy','test_y_true.npy','test_y_mask.npy','test_var_idx.npy','test_window_id.npy'):
            np.testing.assert_array_equal(np.load(a/'results'/file),np.load(b/'results'/file))


def test_default_plan_is_strict_and_explicit_optout_keeps_model_configuration(tmp_path):
    configs=[]
    for strict in (True,False):
        out=tmp_path/str(strict)
        command=[sys.executable,'scripts/run_mimic_24h24h_relation_attention.py',
                 '--plan-only','--output',str(out),'--seeds','2024']
        if not strict:command+=['--no-strict-reproducibility']
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
        assert result.returncode==0,result.stdout+result.stderr
        manifest=json.loads((out/'manifest.json').read_text())
        assert manifest['strict_reproducibility']==strict
        c=yaml.safe_load((out/'seed_2024/FullExo/mimic/config.yaml').read_text())
        assert c['train_config']['strict_reproducibility']==strict
        configs.append(c['model_config'])
    assert configs[0]==configs[1]


def test_strict_failure_stops_the_queue_and_keeps_an_incomplete_summary(tmp_path):
    out=tmp_path/'failure'
    result=subprocess.run([sys.executable,'scripts/run_mimic_24h24h_relation_attention.py',
        '--data-root',str(tmp_path/'missing_data'),'--output',str(out),'--device','cpu',
        '--seeds','2024','2025','--epochs','1'],cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert result.returncode==1 and 'Strict run failed; stopping' in result.stderr
    rows=json.loads((out/'summary_all_seeds.json').read_text())
    assert len(rows)==1 and rows[0]['seed']==2024 and rows[0]['input_mode']=='FullExo'
    assert not (out/'seed_2024/NoExo').exists() and not (out/'seed_2025').exists()
    assert not any(r['complete'] for r in json.loads((out/'summary_mean_std.json').read_text()))


@pytest.mark.parametrize('strict',[True,False])
def test_direct_main_cli_overrides_config_and_bootstraps_actual_training_process(tmp_path,strict):
    make_mimic(tmp_path/'data')
    plan=tmp_path/'plan'
    command=[sys.executable,'scripts/run_mimic_24h24h_relation_attention.py',
        '--data-root',str(tmp_path/'data'),'--output',str(plan),'--plan-only',
        '--input-mode','NoExo','--seeds','2024','--epochs','1','--batch-size','2']
    # YAML is deliberately opposite to the direct main.py CLI override.
    if strict:command+=['--no-strict-reproducibility']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    config=plan/'seed_2024/NoExo/mimic/config.yaml'
    result=subprocess.run([sys.executable,'main.py','--config_path',str(config),'--device','cpu',
        '--model_save_dir_path',str(tmp_path/'weights'),'--result_save_dir_path',str(tmp_path/'results'),
        '--strict-reproducibility' if strict else '--no-strict-reproducibility'],cwd=ROOT,
        env={**os.environ,'PYTHONHASHSEED':'17','CUBLAS_WORKSPACE_CONFIG':'invalid'},
        capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    report=json.loads((tmp_path/'results/reproducibility.json').read_text())
    assert report['enabled']==strict and report['deterministic_algorithms']==strict
    if strict:
        assert report['environment']['PYTHONHASHSEED']=='2024'
        assert report['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        assert report['test_checkpoint']['tensor_sha256']

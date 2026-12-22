"""OOM skips are explicit, do not mask other errors, and survive nested queues."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import pytest

from utils.experiment_failures import OOM_EXIT_CODE,QUEUE_MARKER,annotate_run,is_memory_error,queue_exit_code,read_failure

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('message',[
    'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.0 GiB',
    'torch.cuda.OutOfMemoryError: CUDA out of memory',
    'RuntimeError: CUDA error: out of memory',
    "RuntimeError: DefaultCPUAllocator: can't allocate memory: you tried to allocate 500 bytes",
    'MemoryError', 'RuntimeError: MPS backend out of memory',
    'RuntimeError: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)',
])
def test_memory_errors_are_identified_without_gpu(tmp_path,message):
    log=tmp_path/'run.log';log.write_text(message)
    info=read_failure(1,log)
    assert info['oom'] and info['kind']=='out_of_memory'
    row=annotate_run(dict(exit_code=1,mse=None,mae=None),log)
    assert row['status']=='oom' and row['exit_code']==1
    assert queue_exit_code([row])==0


@pytest.mark.parametrize('code,message',[(1,'ValueError: incorrect shape'),(130,'KeyboardInterrupt'),(-9,'Killed'),(137,'Killed')])
def test_non_memory_errors_and_unexplained_kills_are_not_hidden(tmp_path,code,message):
    log=tmp_path/'run.log';log.write_text(message)
    row=annotate_run(dict(exit_code=code),log)
    assert not row['oom'] and queue_exit_code([row])!=0


def test_successful_run_is_not_marked_oom_just_from_text(tmp_path):
    log=tmp_path/'run.log';log.write_text('Handled torch.OutOfMemoryError earlier; evaluation finished')
    assert not read_failure(0,log)['oom']
    assert is_memory_error(MemoryError('allocation failed'))
    assert not is_memory_error(ValueError('shape mismatch'))


def test_nested_queue_footer_is_authoritative_and_preserves_mixed_errors(tmp_path,capsys):
    log=tmp_path/'nested.log'
    assert queue_exit_code([dict(exit_code=86,status='oom',oom=True)])==0
    log.write_text(capsys.readouterr().out)
    assert read_failure(0,log)['oom']
    row=annotate_run(dict(exit_code=0,status='complete'),log)
    assert row['status']=='oom' and row['exit_code']==0
    assert queue_exit_code([row])==0
    capsys.readouterr()
    assert queue_exit_code([row,dict(exit_code=1,status='failed')])==1
    log.write_text('RuntimeError: CUDA out of memory\n'+capsys.readouterr().out)
    assert not read_failure(1,log)['oom']


def test_main_records_oom_and_does_not_swallow_regular_failures(tmp_path,monkeypatch):
    import main
    args=argparse.Namespace(distributed=False,result_save_dir_path=str(tmp_path),config_path='test.yaml')
    def oom(args):raise MemoryError('synthetic memory exhaustion')
    monkeypatch.setattr(main,'main',oom)
    assert main.run_cli(args)==86
    failure=json.loads((tmp_path/'failure.json').read_text())
    assert failure['status']=='oom' and failure['exception_type']=='MemoryError'
    def ordinary(args):raise ValueError('configuration is invalid')
    monkeypatch.setattr(main,'main',ordinary)
    with pytest.raises(ValueError):main.run_cli(args)
    def interrupt(args):raise KeyboardInterrupt()
    monkeypatch.setattr(main,'main',interrupt)
    with pytest.raises(KeyboardInterrupt):main.run_cli(args)


def fake_training(monkeypatch,*,first_code=86,first_message='torch.OutOfMemoryError: CUDA out of memory'):
    actual=subprocess.run;calls=[]
    def run(command,*a,**kw):
        if isinstance(command,list) and 'main.py' in command:
            calls.append(command)
            if len(calls)==1:
                kw['stdout'].write(first_message+'\n');kw['stdout'].flush()
                return subprocess.CompletedProcess(command,first_code)
            destination=Path(command[command.index('--result_save_dir_path')+1]);destination.mkdir(parents=True)
            (destination/'metrics.json').write_text(json.dumps(dict(test=dict(mse=.1,mae=.2),parameter_count=1,training_history=[],epoch_train_seconds=[])))
            return subprocess.CompletedProcess(command,0)
        return actual(command,*a,**kw)
    monkeypatch.setattr(subprocess,'run',run)
    return calls


@pytest.mark.parametrize('regular',[False,True])
def test_shared_queues_continue_across_models_datasets_and_seeds(tmp_path,monkeypatch,regular):
    from scripts.run_shared_query_backbones import main
    from scripts.run_regular_shared_query import build_config
    calls=fake_training(monkeypatch)
    out=tmp_path/'queue'
    models=['DAG','CrossLinear'] if regular else ['tpatchgnn','mtan']
    rc=main(['--output',str(out),'--models',*models,'--datasets','mimic','dist','--seeds','2024','2025'],regular=regular,config_builder=build_config if regular else None)
    assert rc==0 and len(calls)==8
    rows=json.loads((out/'runs.json').read_text())
    assert len(rows)==8 and rows[0]['status']=='oom' and rows[0]['exit_code']==86
    assert all(r['status']=='complete' for r in rows[1:])
    summaries=json.loads((out/'summary_mean_std.json').read_text())
    missing=next(r for r in summaries if r['dataset']=='mimic' and r['model']==models[0])
    assert not missing['complete'] and missing['completed_seeds']==[2025] and missing['mse_mean'] is None


def test_shared_queue_keeps_non_oom_fail_fast(tmp_path,monkeypatch):
    from scripts.run_shared_query_backbones import main
    calls=fake_training(monkeypatch,first_code=1,first_message='ValueError: missing variable')
    assert main(['--output',str(tmp_path/'out'),'--models','mtan','--datasets','mimic','--seeds','2024','2025'])==1
    assert len(calls)==1


@pytest.mark.parametrize('hours',[(12,36),(24,24)])
def test_own_model_strict_queues_continue_after_oom(tmp_path,monkeypatch,hours):
    from scripts.run_mimic_12h36h_three_attention import main
    calls=fake_training(monkeypatch)
    out=tmp_path/'own'
    monkeypatch.setattr(sys,'argv',['runner','--output',str(out),'--input-mode','both','--seeds','2024','2025'])
    assert main(aggregation='hierarchical_mean',history_hours=hours[0],forecast_hours=hours[1])==0
    assert len(calls)==4
    rows=json.loads((out/'summary_all_seeds.json').read_text())
    assert rows[0]['status']=='oom' and rows[0]['mse'] is None
    summary=json.loads((out/'summary_mean_std.json').read_text())
    assert not summary[0]['complete'] and summary[0]['mse_mean']==pytest.approx(.1)  # Successful seeds only; OOM has no metric.
    assert summary[1]['complete']


def test_old_regular_queue_and_its_outer_exit_code_continue_after_oom(tmp_path,monkeypatch):
    from scripts.run_regular_baselines import main
    calls=fake_training(monkeypatch)
    monkeypatch.setattr(sys,'argv',['runner','--config','config/TPatchQueryFusion/tpatch/physionet.yaml',
        '--models','DAG','CrossLinear','--output',str(tmp_path/'old')])
    assert main()==0 and len(calls)==2
    manifest=json.loads((tmp_path/'old/manifest.json').read_text())
    assert manifest['runs'][0]['status']=='oom' and manifest['runs'][1]['status']=='complete'


def test_old_query_fusion_csv_accepts_oom_and_success_rows(tmp_path,monkeypatch):
    from scripts.run_query_fusion import main
    calls=fake_training(monkeypatch)
    monkeypatch.setattr(sys,'argv',['runner','--output',str(tmp_path/'old'),
        '--data-root',str(tmp_path/'data'),'--backbone-history','yx',
        '--backbones','TPatchQueryFusion','HiPatchQueryFusion','--datasets','mimic','--seeds','2024','--variants','dag_mlp_linear'])
    assert main()==0 and len(calls)==2
    rows=json.loads((tmp_path/'old/summary.json').read_text())
    assert rows[0]['status']=='oom' and rows[1]['status']=='complete'
    assert 'failure_kind' in (tmp_path/'old/summary.csv').read_text().splitlines()[0]


def test_direct_shell_helper_only_continues_on_reserved_oom_code(tmp_path):
    marker=tmp_path/'continued'
    command=f'set -e; source scripts/oom_policy.sh; run_allow_oom {sys.executable} -c "raise SystemExit(86)"; touch "{marker}"'
    result=subprocess.run(['bash','-c',command],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0 and marker.exists()
    marker.unlink()
    command=command.replace('SystemExit(86)','SystemExit(1)')
    result=subprocess.run(['bash','-c',command],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==1 and not marker.exists()


def test_outer_four_dataset_summary_keeps_nested_oom_missing_results_explicit(tmp_path):
    from scripts.run_four_datasets import save_summary
    log=tmp_path/'DAG.log'
    log.write_text(QUEUE_MARKER+json.dumps(dict(oom_runs=1,failed_non_oom=0,returncode=0)))
    row=annotate_run(dict(model='DAG',dataset='mimic',seed=2024,exit_code=0),log)
    save_summary(tmp_path,[row],[2024,2025])
    assert row['status']=='oom' and queue_exit_code([row])==0
    summary=json.loads((tmp_path/'summary_mean_std.json').read_text())[0]
    assert not summary['complete'] and summary['mse_mean'] is None


def test_shared_queue_stops_child_interrupt_even_if_it_is_not_an_ordinary_error(tmp_path,monkeypatch):
    from scripts.run_shared_query_backbones import main
    calls=fake_training(monkeypatch,first_code=130,first_message='KeyboardInterrupt')
    assert main(['--output',str(tmp_path/'out'),'--models','mtan','--datasets','mimic','--seeds','2024','2025'])==130
    assert len(calls)==1


def test_normal_exception_is_not_oom_just_because_its_message_names_that_type(tmp_path):
    error=ValueError('unsupported error class torch.OutOfMemoryError')
    assert not is_memory_error(error)
    log=tmp_path/'not_oom.log';log.write_text('torch.OutOfMemoryError: CUDA out of memory\n\nValueError: bad configuration after recovery')
    assert not read_failure(1,log)['oom']
    log.write_text('ValueError: unsupported error class torch.OutOfMemoryError')
    assert not read_failure(1,log)['oom']


def test_legacy_collector_does_not_promote_partial_metrics_after_oom(tmp_path):
    from scripts.run_six_baselines_multiseed import collect
    run=tmp_path/'seed_2025/regular/mimic/DAG'
    (run/'results').mkdir(parents=True)
    (run/'results/metrics.json').write_text(json.dumps(dict(test=dict(mse=.1,mae=.2))))
    (run/'results/failure.json').write_text(json.dumps(dict(exit_code=86,status='oom')))
    rows=collect(tmp_path,['mimic'],'regular')
    row=next(r for r in rows if r['seed']==2025 and r['model']=='DAG')
    assert row['status']=='oom' and row['mse'] is None and row['exit_code']==86


def test_main_successful_fresh_attempt_clears_stale_oom_metadata(tmp_path,monkeypatch):
    import main
    (tmp_path/'failure.json').write_text('{"status":"oom","exit_code":86}')
    monkeypatch.setattr(main,'main',lambda args:None)
    args=argparse.Namespace(distributed=False,result_save_dir_path=str(tmp_path),config_path='test.yaml')
    assert main.run_cli(args)==0 and not (tmp_path/'failure.json').exists()


def test_oom_in_successful_nested_queue_is_still_recorded_incomplete(capsys):
    assert queue_exit_code([dict(exit_code=0,oom=True)])==0
    footer=json.loads(capsys.readouterr().out.split(QUEUE_MARKER)[-1])
    assert footer['oom_runs']==1 and not footer['complete']


def test_direct_shell_footer_propagates_oom_to_outer_queues(tmp_path):
    result=subprocess.run(['bash','-c',f'set -e; source scripts/oom_policy.sh; run_allow_oom {sys.executable} -c "raise SystemExit(86)"; finish_oom_queue'],
        cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0
    log=tmp_path/'shell.log';log.write_text(result.stdout)
    assert read_failure(0,log)['oom']

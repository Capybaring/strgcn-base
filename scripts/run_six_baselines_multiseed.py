#!/usr/bin/env python3
"""Original regular-linear and dag_mlp_linear baselines, seeds 2025/2026/2027."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
SEEDS = (2025, 2026, 2027)
REGULAR = ('DAG', 'CrossLinear', 'XLinears')
IRREGULAR = ('TPatchQueryFusion', 'HiPatchQueryFusion', 'MTANQueryFusion')


def collect(output, datasets, group, plan_only=False):
    rows = []
    for seed in SEEDS:
        for dataset in datasets:
            for family, models in [('regular', REGULAR), ('irregular', IRREGULAR)]:
                if group not in ('all', family): continue
                base = output/f'seed_{seed}'/family/dataset
                for model in models:
                    run = base/model if family=='regular' else base/model/dataset/str(seed)/'dag_mlp_linear'
                    row = dict(model=model, family=family, dataset=dataset, seed=seed,
                               variant='linear' if family=='regular' else 'dag_mlp_linear',
                               path=str(run), status='missing', mse=None, mae=None)
                    cfg = run/'config.yaml'
                    if cfg.exists():
                        if plan_only: row['status']='planned'
                        import yaml
                        config = yaml.safe_load(cfg.read_text())
                        row.update(batch_size=config['train_config']['batch_size'],
                                   epochs_limit=config['train_config']['trainer_params']['max_epoch_num'])
                    if not plan_only and (run/'results/metrics.json').exists():
                        metrics = json.loads((run/'results/metrics.json').read_text())
                        row.update(status='complete', mse=metrics['test']['mse'], mae=metrics['test']['mae'])
                    if not plan_only:
                        failure=run/'results/failure.json'
                        row['exit_code']=(json.loads(failure.read_text()).get('exit_code',86) if failure.is_file() else
                            0 if row['status']=='complete' else 1)
                        annotate_run(row,run/'run.log')
                    rows.append(row)
    return rows


def save_summary(output, rows):
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    groups = sorted({(r['model'],r['dataset']) for r in rows})
    summary = []
    for model,dataset in groups:
        selected = [r for r in rows if r['model']==model and r['dataset']==dataset and r['status']=='complete']
        row = dict(model=model, dataset=dataset, completed_seeds=[r['seed'] for r in selected],
                   complete=len(selected)==len(SEEDS))
        for metric in ('mse','mae'):
            values = [r[metric] for r in selected]
            row[metric+'_mean'] = statistics.mean(values) if values else None
            row[metric+'_std'] = statistics.stdev(values) if len(values)>1 else None
        summary.append(row)
    (output/'summary_mean_std.json').write_text(json.dumps(summary, indent=2))
    with (output/'summary_mean_std.csv').open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--data-root',type=Path,default=ROOT/'data/tpatch-data')
    p.add_argument('--datasets',nargs='+',choices=['activity','mimic','physionet','ushcn'],
                   default=['activity','mimic','physionet','ushcn'])
    p.add_argument('--group',choices=['all','regular','irregular'],default='all')
    p.add_argument('--device',default='cpu')
    p.add_argument('--jobs',type=int,choices=[1,2,3],default=1)
    p.add_argument('--epochs',type=int,help='Omit to preserve original per-model epoch limits')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--small-model',action='store_true')
    p.add_argument('--max-samples-per-split',type=int)
    a=p.parse_args()
    if len(set(a.datasets))!=len(a.datasets):p.error('Duplicate datasets')
    if any(v is not None and v<1 for v in [a.epochs,a.max_samples_per_split]):p.error('Limits must be positive')
    out=(a.output or ROOT/'results'/f'six_baselines_original_seeds_2025_2026_2027_{a.group}'/
         f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(seeds=list(SEEDS),group=a.group,datasets=a.datasets,jobs=a.jobs,device=a.device,
        regular_models=list(REGULAR),irregular_models=list(IRREGULAR),
        original_regular_entry='scripts/run_regular_linear_all.sh',
        original_irregular_entry='scripts/run_dag_mlp_linear.sh',
        reference_irregular_commit='e4034e6',input_mode='FullExo',split_seed=42,
        epochs_override=a.epochs,hyperparameters='original source configs; only training seed and run paths change',
        batch_sizes={d:192 if d=='ushcn' else 32 for d in a.datasets},plan_only=a.plan_only,
        diagnostic=bool(a.small_model or a.max_samples_per_split or (a.epochs is not None and a.epochs<30)),
        std_definition='sample standard deviation (ddof=1); missing runs remain explicit',
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lock,processes,stopping=threading.Lock(),[],threading.Event()

    def run_seed(seed):
        codes=[]
        for dataset in a.datasets:
            for family in ('regular','irregular'):
                if a.group not in ('all',family):continue
                base=out/f'seed_{seed}'/family/dataset
                base.parent.mkdir(parents=True,exist_ok=True)
                if family=='regular':
                    command=[sys.executable,'-u','scripts/run_regular_baselines.py',
                        '--config',str(ROOT/f'config/TPatchQueryFusion/tpatch/{dataset}.yaml'),
                        '--models',*REGULAR,'--interpolation','linear','--mode','FullExo','--seed',str(seed)]
                else:
                    command=[sys.executable,'-u','scripts/run_query_fusion.py',
                        '--backbones',*IRREGULAR,'--datasets',dataset,'--seeds',str(seed),
                        '--variants','dag_mlp_linear','--input-mode','FullExo','--backbone-history','yx']
                command+=['--output',str(base),'--data-root',str(a.data_root.resolve()),
                          '--device',a.device,'--batch-size',str(192 if dataset=='ushcn' else 32)]
                if a.epochs is not None:command+=['--epochs',str(a.epochs)]
                if a.max_samples_per_split:command+=['--max-samples-per-split',str(a.max_samples_per_split)]
                for flag in ('plan_only','small_model'):
                    if getattr(a,flag):command+=['--'+flag.replace('_','-')]
                if a.small_model and family=='regular':command+=['--seq-len','8']
                log_path=base.parent/f'{dataset}.log'
                print(f'[seed={seed}] {family}/{dataset}: {log_path}',flush=True)
                with log_path.open('w') as log:
                    with lock:
                        if stopping.is_set():return dict(seed=seed,exit_code=130)
                        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                            start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                        processes.append(process)
                    code=process.wait()
                codes.append(annotate_run(dict(exit_code=code,seed=seed,dataset=dataset),log_path))
        code=queue_exit_code(codes)
        return dict(seed=seed,exit_code=code,oom=not code and any(r.get('oom') for r in codes))

    executor=ThreadPoolExecutor(max_workers=a.jobs);futures=[];statuses=[]
    try:
        for seed in SEEDS:futures.append(executor.submit(run_seed,seed))
        for future in as_completed(futures):
            statuses.append(future.result())
            (out/'seed_status.json').write_text(json.dumps(sorted(statuses,key=lambda r:r['seed']),indent=2))
    except BaseException:
        stopping.set()
        for future in futures:future.cancel()
        with lock:
            for process in processes:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        raise
    finally:executor.shutdown(wait=True,cancel_futures=True)
    rows=collect(out,a.datasets,a.group,a.plan_only)
    if a.plan_only:(out/'planned_runs.json').write_text(json.dumps(rows,indent=2))
    else:save_summary(out,rows)
    print(f'Six-baseline outputs: {out}',flush=True)
    return queue_exit_code(rows,additional=statuses)


if __name__=='__main__':raise SystemExit(main())

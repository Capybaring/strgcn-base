#!/usr/bin/env python3
"""Five-seed experiments using the four-dataset OP/PV forecasting protocol."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
DATASETS = ('physionet', 'mimic', 'dist', 'ghl')
SEEDS = (2024, 2025, 2026, 2027, 2028)
REGULAR = ('DAG', 'CrossLinear', 'XLinears')
IRREGULAR = ('TPatchQueryFusion', 'HiPatchQueryFusion', 'MTANQueryFusion')
GRID = {'physionet': 24, 'mimic': 12, 'dist': 40, 'ghl': 60}


def source_config(model, dataset):
    suffix = f'processed/{dataset.upper()}.yaml' if dataset in ('dist','ghl') else f'tpatch/{dataset}.yaml'
    return ROOT/'config'/model/suffix


def run_main(a, model, dataset, seed, run):
    # Existing model configs are not mutated. Industrial datasets share a valid
    # generic processed graph data/scaler template if no specific config exists.
    f = source_config(model,dataset)
    if f.exists():
        config = yaml.safe_load(f.read_text())
    elif dataset in ('dist','ghl'):
        c = source_config(model,'physionet')
        config = yaml.safe_load(c.read_text())
        ref = yaml.safe_load(source_config('DecayMPGNN',dataset).read_text())
        config['global_config'] = ref['global_config']
        config['data_config'] = ref['data_config']
        config['train_config']['batch_size'] = ref['train_config']['batch_size']
        # Preserve the fraction-of-history time scale of the TTCN/rolling encoder.
        params = config['model_config']['model_params']
        durations = ref['data_config']['data_processor_params']
        history, forecast = durations['history_len'], durations['forecast_len']
        hfrac = history / (history + forecast)
        for key in ('ttcn_window_size', 'rolling_window_size'):
            if key in params:
                params[key] = params[key] * hfrac / .5
    else:
        raise FileNotFoundError(f)
    if dataset == 'mimic':
        config['data_config']['data_processor_params'].update(dataset='mimic')
    if dataset in ('dist','ghl'):
        config['global_config']['exen_data_path']=str((a.dist_data if dataset=='dist' else a.ghl_data).resolve())
    else:
        config['global_config']['tpatch_data_root']=str(a.data_root.resolve())
    if dataset == 'dist' and getattr(a, 'dist_selected_blocks', None) is not None:
        config['data_config']['data_processor_params']['selected_blocks'] = a.dist_selected_blocks
    dp=config['data_config']['dataset_params']
    dp['known_future_exogenous_var_ids']='all' if a.mode=='FullExo' else []
    dp['use_exogenous']=a.mode!='NoExo'
    if model == 'TemporalTripleMPGNN' and getattr(a,'aggregation',None) is not None:
        params = config['model_config']['model_params']
        params.update(within_aggregation=a.aggregation, fusion_aggregation=a.aggregation,
                      checkpoint_aggregation=True, include_future_x=a.mode=='FullExo')
    tc=config['train_config']; tc.update(random_seed=seed,device=a.device,load_checkpoint=False)
    if dataset in ('dist','ghl'):
        tc['batch_size'] = getattr(a,'industrial_batch_size',8)
    if a.epochs is not None: tc['trainer_params']['max_epoch_num']=a.epochs
    if a.max_samples_per_split:
        config['data_config']['data_processor_params']['max_windows_per_split' if dataset in ('dist','ghl') else 'max_samples_per_split']=a.max_samples_per_split
    run.mkdir(parents=True,exist_ok=False)
    cfg=run/'config.yaml'; cfg.write_text(yaml.safe_dump(config,sort_keys=False))
    cmd=[sys.executable,'-u','main.py','--config_path',str(cfg),'--model_save_dir_path',str(run/'checkpoints'),'--result_save_dir_path',str(run/'results'),'--device',a.device]
    if a.plan_only: return dict(model=model,dataset=dataset,seed=seed,command=cmd,exit_code=0,planned=True)
    with (run/'run.log').open('w') as log:
        rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
    return annotate_run(dict(model=model,dataset=dataset,seed=seed,command=cmd,exit_code=rc),run/'run.log')


def save_summary(out, rows, seeds):
    for row in rows:
        dest = out / f"seed_{row['seed']}" / row['dataset'] / row['model']
        path = dest / 'results' / 'metrics.json'
        if row['model'] in REGULAR:
            path = dest / row['model'] / 'results' / 'metrics.json'
        elif row['model'] in IRREGULAR:
            path = dest / row['model'] / row['dataset'] / str(row['seed']) / 'dag_mlp_linear' / 'results' / 'metrics.json'
        row.update(mse=None, mae=None, status='oom' if row.get('oom') else 'failed')
        if row['exit_code'] == 0 and not row.get('oom') and path.is_file():
            metrics = json.loads(path.read_text())['test']
            row.update(mse=metrics['mse'], mae=metrics['mae'], status='complete')
    summary = []
    for model, dataset in sorted({(r['model'], r['dataset']) for r in rows}):
        good = [r for r in rows if r['model']==model and r['dataset']==dataset and r['status']=='complete']
        item = dict(model=model, dataset=dataset, expected_seeds=list(seeds),
                    completed_seeds=[r['seed'] for r in good], complete=len(good)==len(seeds))
        for metric in ('mse','mae'):
            values = [r[metric] for r in good]
            item[metric+'_mean'] = statistics.mean(values) if values else None
            item[metric+'_std'] = statistics.stdev(values) if len(values)>1 else None
        summary.append(item)
    (out/'summary_mean_std.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'summary_mean_std.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'data/tpatch-data')
    p.add_argument('--dist-data',type=Path,default=ROOT/'data/processed/DIST.npz')
    p.add_argument('--ghl-data',type=Path,default=ROOT/'data/processed/GHL.npz')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    p.add_argument('--models',nargs='+',default=list(REGULAR+IRREGULAR),help='Six baseline model names or existing config model names')
    p.add_argument('--aggregation',choices=['mean','attention','hierarchical_mean'],
                   help='Explicit three-route TemporalTripleMPGNN aggregation; omit for legacy defaults')
    p.add_argument('--industrial-batch-size',type=int,default=8,
                   help='Batch size for DIST and GHL only; record datasets retain their source batch sizes')
    p.add_argument('--device',default='cpu'); p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--mode',choices=['FullExo','HistExo','NoExo'],default='FullExo')
    p.add_argument('--epochs',type=int); p.add_argument('--max-samples-per-split',type=int)
    p.add_argument('--plan-only',action='store_true'); p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.jobs<1 or len(set(a.seeds))!=len(a.seeds) or len(set(a.datasets))!=len(a.datasets) or len(set(a.models))!=len(a.models):
        p.error('Positive jobs and unique seeds/datasets/models required')
    if any(v is not None and v<1 for v in (a.epochs,a.max_samples_per_split,a.industrial_batch_size)):
        p.error('Limits must be positive')
    if a.mode!='FullExo' and any(m in IRREGULAR for m in a.models):
        p.error('Matched irregular dag_mlp_linear baselines require FullExo')
    if a.aggregation is not None and 'TemporalTripleMPGNN' not in a.models:
        p.error('--aggregation requires TemporalTripleMPGNN in --models')
    out=(a.output or ROOT/'results'/'four_dataset_protocol'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(dict(seeds=a.seeds,datasets=a.datasets,models=a.models,
        grid=GRID,mode=a.mode,aggregation=a.aggregation,industrial_batch_size=a.industrial_batch_size,jobs=a.jobs,planned=a.plan_only),indent=2)+'\n')
    def one_seed(seed):
        rows=[]
        for d in a.datasets:
            run=out/f'seed_{seed}'/d; run.mkdir(parents=True,exist_ok=False)
            for model in a.models:
                dest=run/model
                if model in REGULAR:
                    cmd=[sys.executable,'-u','scripts/run_regular_baselines.py','--config',str(source_config('TPatchQueryFusion',d)),
                         '--models',model,'--seed',str(seed),'--seq-len',str(GRID[d]),'--interpolation','linear','--mode',a.mode,'--output',str(dest),'--device',a.device,'--data-root',str(a.data_root.resolve())]
                    if d in ('dist','ghl'): cmd+=['--data',str((a.dist_data if d=='dist' else a.ghl_data).resolve())]
                elif model in IRREGULAR and a.mode=='FullExo':
                    cmd=[sys.executable,'-u','scripts/run_query_fusion.py','--backbones',model,'--datasets',d,'--seeds',str(seed),
                         '--variants','dag_mlp_linear','--input-mode',a.mode,'--backbone-history','yx','--output',str(dest),'--device',a.device,
                         '--data-root',str(a.data_root.resolve()),'--dist-data',str(a.dist_data.resolve()),'--ghl-data',str(a.ghl_data.resolve())]
                elif model in IRREGULAR:
                    raise ValueError('Use FullExo for matched dag_mlp_linear irregular baselines; NoExo requires separate matched ablation design')
                else:
                    rows.append(run_main(a,model,d,seed,dest));continue
                if d in ('dist','ghl'):cmd+=['--batch-size',str(a.industrial_batch_size)]
                if a.epochs is not None:cmd+=['--epochs',str(a.epochs)]
                if a.max_samples_per_split:cmd+=['--max-samples-per-split',str(a.max_samples_per_split)]
                if a.plan_only:cmd+=['--plan-only']
                with (run/f'{model}.log').open('w') as log:
                    rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
                row=dict(model=model,dataset=d,seed=seed,command=cmd,exit_code=rc,planned=a.plan_only)
                if not a.plan_only:annotate_run(row,run/f'{model}.log')
                rows.append(row)
                print(f'{d}/{model}/{seed}: {rc}',flush=True)
        return rows
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        rows=[r for batch in pool.map(one_seed,a.seeds) for r in batch]
    if not a.plan_only: save_summary(out, rows, a.seeds)
    (out/'runs.json').write_text(json.dumps(rows,indent=2)+'\n')
    return queue_exit_code(rows)


if __name__=='__main__':
    raise SystemExit(main())

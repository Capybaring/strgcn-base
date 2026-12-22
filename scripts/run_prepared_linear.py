#!/usr/bin/env python3
"""Run existing model cores on frozen offline linear-interpolation archives."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
REGULAR=('DAG','CrossLinear','XLinears')
IRREGULAR=('TPatchQueryFusion','HiPatchQueryFusion','MTANQueryFusion')
MODELS=REGULAR+IRREGULAR+('TemporalTripleMPGNN',)


def build_config(args, model, dataset, seed, mode):
    directory=args.data_root/dataset
    manifest=json.loads((directory/'manifest.json').read_text())
    template='TPatchQueryFusion' if model in REGULAR else model
    suffix=f'processed/{dataset.upper()}' if dataset in ('dist','ghl') and template!='TemporalTripleMPGNN' else f'tpatch/{dataset if dataset in ("mimic","physionet") else "physionet"}'
    config=yaml.safe_load((ROOT/f'config/{template}/{suffix}.yaml').read_text())
    dc=config['data_config'];patch=dc.get('dataset_params',{}).get('patch_size',1.)
    backbone='regular' if model in REGULAR else dict(TPatchQueryFusion='tpatch',HiPatchQueryFusion='hipatch',MTANQueryFusion='mtan').get(model,'raw')
    config['global_config']={'task_name':'prediction'}
    dc.update(data_processor_name='PreparedLinearProcessor',data_processor_params=dict(data_root=str(args.data_root.resolve()),dataset=dataset,max_samples_per_split=args.max_samples_per_split),
              scaler_name=None,scaler_params={},dataset_name='PreparedLinearDataset',
              dataset_params=dict(backbone=backbone,patch_size=patch,use_exogenous=mode=='FullExo',normalization='clinical_seen' if dataset in ('mimic','physionet') else 'train_minmax'),
              dataloader_params=dict(shuffle=True,drop_last=False,num_workers=0,pin_memory=False))
    if model in REGULAR:
        config['model_config']=dict(model_name=model,model_params=dict(future_fusion=True,patch_len=min(16,max(1,manifest['history_grid_points']//2))))
    elif model in IRREGULAR:
        params=config['model_config']['model_params']
        params.update(fusion_mode='mlp',future_x_causal=False)
    else:
        params=config['model_config']['model_params']
        params.update(within_aggregation=args.aggregation,fusion_aggregation=args.aggregation,
                      checkpoint_aggregation=True,include_future_x=mode=='FullExo')
    if args.small_model:
        params=config['model_config']['model_params']
        if model in REGULAR:params.update(d_model=8,d_ff=16,n_heads=2,e_layers=1,dropout=0.)
        elif model=='MTANQueryFusion':params.update(hid_dim=8,latent_dim=4,gen_hidden=8,te_dim=8,num_ref_points=8)
        elif model in IRREGULAR:params.update(hid_dim=8,n_layer=1)
        else:params.update(hid_dim=8,n_layer=1,dropout=0.)
    tc=config['train_config'];tc.update(batch_size=args.batch_size,device=args.device,random_seed=seed,load_checkpoint=False)
    if args.epochs is not None:tc['trainer_params']['max_epoch_num']=args.epochs
    tc['trainer_params'].update(enable_autocast=False,do_inverse_scaling=False)
    return config


def summarize(out, rows, seeds):
    summary=[]
    for model,dataset,mode in sorted({(r['model'],r['dataset'],r['input_mode']) for r in rows}):
        good=[r for r in rows if (r['model'],r['dataset'],r['input_mode'])==(model,dataset,mode) and r.get('status')=='complete']
        item=dict(model=model,dataset=dataset,input_mode=mode,expected_seeds=seeds,completed_seeds=[r['seed'] for r in good],complete=len(good)==len(seeds))
        for key in ['mse','mae']:
            x=[r[key] for r in good];item[key+'_mean']=statistics.mean(x) if x else None;item[key+'_std']=statistics.stdev(x) if len(x)>1 else None
        summary.append(item)
    (out/'runs.json').write_text(json.dumps(rows,indent=2)+'\n')
    (out/'summary_mean_std.json').write_text(json.dumps(summary,indent=2)+'\n')
    if summary:
        with (out/'summary_mean_std.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--datasets',nargs='+',choices=['physionet','mimic','dist','ghl'],default=['physionet','mimic','dist','ghl'])
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(REGULAR+IRREGULAR))
    p.add_argument('--seeds',nargs='+',type=int,default=[2024,2025,2026,2027,2028])
    p.add_argument('--input-modes',nargs='+',choices=['FullExo','NoExo'],default=['FullExo'])
    p.add_argument('--aggregation',choices=['hierarchical_mean','mean','attention'],default='hierarchical_mean')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--device',default='cpu')
    p.add_argument('--epochs',type=int)
    p.add_argument('--max-samples-per-split',type=int)
    p.add_argument('--small-model',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if any(len(v)!=len(set(v)) for v in (args.datasets,args.models,args.seeds,args.input_modes)):
        p.error('Dataset, model, seed and mode selections must be unique')
    if any(v is not None and v<1 for v in (args.batch_size,args.epochs,args.max_samples_per_split)) or any(v<0 for v in args.seeds):p.error('Invalid numeric limits or seeds')
    for d in args.datasets:
        for file in ['manifest.json','metadata.npz','train.npz','valid.npz','test.npz']:
            if not (args.data_root/d/file).is_file():p.error(f'Missing prepared data file: {args.data_root/d/file}')
    out=(args.output or ROOT/'results/prepared_linear'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(dict(data_root=str(args.data_root.resolve()),datasets=args.datasets,models=args.models,seeds=args.seeds,input_modes=args.input_modes,batch_size=args.batch_size,
        total_runs=len(args.datasets)*len(args.models)*len(args.seeds)*len(args.input_modes),normalization='clinical: original seen-record MinMax; industrial: train-only MinMax',aggregation=args.aggregation,plan_only=args.plan_only,
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs),execution='sequential'),indent=2)+'\n')
    rows=[]
    for seed in args.seeds:
        for d in args.datasets:
            for mode in args.input_modes:
                for model in args.models:
                    run=out/f'seed_{seed}'/d/mode/model;run.mkdir(parents=True)
                    config=build_config(args,model,d,seed,mode)
                    path=run/'config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
                    cmd=[sys.executable,'-u','main.py','--config_path',str(path),'--device',args.device,'--model_save_dir_path',str(run/'checkpoints'),'--result_save_dir_path',str(run/'results')]
                    row=dict(model=model,dataset=d,input_mode=mode,seed=seed,exit_code=0,status='planned',mse=None,mae=None,run_dir=str(run))
                    if not args.plan_only:
                        with (run/'run.log').open('w') as f:row['exit_code']=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
                        row['status']='failed';metrics=run/'results/metrics.json'
                        if row['exit_code']==0 and metrics.is_file():
                            test=json.loads(metrics.read_text())['test'];row.update(status='complete',mse=test['mse'],mae=test['mae'])
                    if not args.plan_only:annotate_run(row,run/'run.log')
                    rows.append(row)
                    summarize(out,rows,args.seeds)
                    print(f'{seed}/{d}/{mode}/{model}: {row["status"]}',flush=True)
    print(f'Results: {out}',flush=True)
    return queue_exit_code(rows)


if __name__=='__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""Four raw-data backbones, one query head and training protocol; FullExo only."""
import argparse
import csv
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
sys.path.insert(0,str(ROOT))
from utils.reproducibility import strict_environment

MODELS=('tpatchgnn','hipatch','mtan','temporal_triple')
REGULAR_MODELS=('DAG','CrossLinear','XLinears')
DATASETS=('physionet','mimic','dist','ghl')
NATIVE_NAMES=dict(tpatchgnn='TPatchQueryFusion',hipatch='HiPatchQueryFusion',mtan='MTANQueryFusion')
TASKS=dict(physionet=(24,24),mimic=(24,24),dist=(600,150),ghl=(60,15))


def read_config(model,dataset):
    suffix=f'tpatch/{dataset}' if dataset in ('mimic','physionet') else f'processed/{dataset.upper()}'
    return yaml.safe_load((ROOT/f'config/{model}/{suffix}.yaml').read_text())


@lru_cache(maxsize=None)
def native_kl_weight(dataset):
    return float(read_config(NATIVE_NAMES['mtan'],dataset)['model_config']['model_params'].get('kl_weight',.001))


def build_config(args, model, dataset, seed):
    history,forecast=getattr(args,'tasks',TASKS)[dataset]
    config=read_config('TemporalTripleMPGNN',dataset if dataset in ('mimic','physionet') else 'physionet')
    if dataset in ('dist','ghl'):
        source=read_config('DecayMPGNN',dataset)
        config['global_config']=source['global_config']
        config['data_config']=source['data_config']
        config['global_config']['exen_data_path']=str((args.dist_data if dataset=='dist' else args.ghl_data).resolve())
        dp=config['data_config']['data_processor_params']
        dp.update(history_len=history,forecast_len=forecast)
        if dataset=='dist':
            dp['selected_blocks']=args.dist_selected_blocks
    else:
        config['global_config']['tpatch_data_root']=str(args.data_root.resolve())
        dp=config['data_config']['data_processor_params']
        dp.update(data_root=str(args.data_root.resolve()),split_seed=42)
        if dataset=='mimic':dp.update(history_hours=24.,forecast_hours=24.)
    dc=config['data_config']
    dc['dataset_params'].update(use_exogenous=True,known_future_exogenous_var_ids='all')
    dc['dataloader_params']=dict(shuffle=True,drop_last=False,num_workers=0,pin_memory=False)
    if args.max_samples_per_split is not None:
        dc['data_processor_params']['max_samples_per_split' if dataset in ('mimic','physionet') else 'max_windows_per_split']=args.max_samples_per_split
    params=config['model_config']['model_params']
    params.update(hid_dim=8 if args.small_model else 32,num_heads=2 if args.small_model else 4,
        include_future_x=True,receiver_chunk_size=args.chunk_size,
        attention_score_budget=args.score_budget,checkpoint_messages=False)
    if model=='temporal_triple':
        params.update(within_aggregation='hierarchical_mean',fusion_aggregation='hierarchical_mean',
            query_aggregation='node_attention',checkpoint_aggregation=True)
    else:
        native=read_config(NATIVE_NAMES[model],dataset)
        allowed=(('hid_dim','latent_dim','gen_hidden','te_dim','num_ref_points','n_heads') if model=='mtan' else
            ('hid_dim','n_layer','n_heads','te_dim','node_dim','hop','alpha','res'))
        native_params={key:value for key,value in native['model_config']['model_params'].items() if key in allowed}
        if args.small_model:
            native_params.update(hid_dim=8,te_dim=8,n_heads=1)
            if model=='mtan':native_params.update(latent_dim=4,gen_hidden=8,num_ref_points=8)
            else:native_params.update(n_layer=1,node_dim=4)
        patch=native['data_config']['dataset_params']['patch_size']
        config['model_config']['model_name']='BackboneQueryForecast'
        params.update(backbone=model,backbone_params=native_params,patch_fraction=patch/(history+forecast))
        if model=='mtan':params['kl_weight']=native_kl_weight(dataset)
    tc=config['train_config']
    tc.update(batch_size=args.batch_size,random_seed=seed,device=args.device,load_checkpoint=False,
        strict_reproducibility=True,shared_query_head_seed=seed,
        optimizer_name='Adam',optimizer_params=dict(lr=.003,weight_decay=0.),
        scheduler_name='StepLR',scheduler_params=dict(step_size=10,gamma=.5))
    tc['trainer_params']=dict(max_epoch_num=args.epochs,enable_early_stop=True,early_stop_patience=5,
        eval_metric_key='mse',eval_metric_min_is_best=True,enable_autocast=False,do_inverse_scaling=False)
    return config


def summarize(out,rows,args):
    summary=[]
    for dataset in args.datasets:
        history,forecast=getattr(args,'tasks',TASKS)[dataset]
        for model in args.models:
            good=[r for r in rows if r['dataset']==dataset and r['model']==model and r['status']=='complete']
            complete={r['seed'] for r in good}==set(args.seeds)
            aggregation = 'node_attention'
            if getattr(args,'post_head',False):
                aggregation = 'native_dag' if model == 'DAG' else 'future_only_post_head_attention'
            row=dict(model=model,dataset=dataset,input_mode='FullExo',history=history,forecast=forecast,
                expected_seeds=args.seeds,completed_seeds=[r['seed'] for r in good],complete=complete,
                query_aggregation=aggregation,
                query_relation_reuse=False,
                native_kl_weight=native_kl_weight(dataset) if model=='mtan' else 0.)
            for metric in ('mse','mae'):
                values=[r[metric] for r in good]
                # Never report a partial-seed average as the formal result.
                row[metric+'_mean']=statistics.mean(values) if complete else None
                row[metric+'_std']=statistics.stdev(values) if complete and len(values)>1 else None
            summary.append(row)
    (out/'runs.json').write_text(json.dumps(rows,indent=2)+'\n')
    (out/'summary_mean_std.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'summary_mean_std.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader();writer.writerows(summary)


def main(argv=None,*,regular=False,post_head=False,config_builder=None):
    models=REGULAR_MODELS+MODELS[:3] if post_head else REGULAR_MODELS if regular else MODELS
    config_builder=config_builder or build_config
    description = ('Native FullExo DAG and five baselines with future-only residual attention' if post_head
                   else 'Regular backbones with shared query heads; FullExo only' if regular else __doc__)
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--data-root',type=Path,default=ROOT/'data/tpatch-data')
    p.add_argument('--dist-data',type=Path,default=ROOT/'data/processed/DIST.npz')
    p.add_argument('--ghl-data',type=Path,default=ROOT/('data/prepared_linear/GHL_random_drop.npz' if regular else 'data/processed/GHL_random_drop.npz'))
    p.add_argument('--dist-selected-blocks',nargs='+',type=int,default=[0,2,4,5,7,9])
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--models',nargs='+',choices=models,default=list(models))
    p.add_argument('--seeds',nargs='+',type=int,default=[2024,2025,2026,2027,2028])
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--chunk-size',type=int,default=256)
    p.add_argument('--score-budget',type=int,default=4194304)
    p.add_argument('--max-samples-per-split',type=int)
    p.add_argument('--small-model',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--output',type=Path)
    if regular or post_head:
        p.add_argument('--seq-len',type=int,help='Optional input-grid override; default is train-fitted mean dynamic observation count')
        p.add_argument('--grid-cache-dir',type=Path,default=ROOT/'cache/shared_query_regular')
    if post_head:
        for dataset in ('dist','ghl'):
            p.add_argument(f'--{dataset}-window',type=int,nargs=2,metavar=('HISTORY_S','FORECAST_S'),
                help=f'{dataset.upper()} history and forecast durations in seconds')
    args=p.parse_args(argv)
    args.post_head=post_head
    args.tasks=dict(TASKS)
    if post_head:
        for dataset in ('dist','ghl'):
            window=getattr(args,f'{dataset}_window')
            if window is not None:
                if min(window)<1:p.error(f'--{dataset}-window durations must be positive')
                args.tasks[dataset]=tuple(window)
    for name in ('models','datasets','seeds','dist_selected_blocks'):
        value=getattr(args,name)
        if len(value)!=len(set(value)):p.error(f'{name} must be unique')
    if any(not 0<=s<2**32 for s in args.seeds):p.error('Seeds must be in [0,2**32)')
    if any(not 0<=b<10 for b in args.dist_selected_blocks):p.error('DIST block IDs must be in 0..9')
    if any(v is not None and v<1 for v in (args.batch_size,args.epochs,args.chunk_size,args.score_budget,args.max_samples_per_split)):
        p.error('Numeric limits must be positive')
    if (regular or post_head) and args.seq_len is not None and args.seq_len<2:p.error('--seq-len must be >=2')
    directory='post_head_baselines' if post_head else 'shared_query_regular' if regular else 'shared_query_backbones'
    out=(args.output or ROOT/'results'/directory/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    out.mkdir(parents=True,exist_ok=False)
    manifest=dict(protocol='shared_query_regular_v1_native_aux' if regular else 'shared_query_backbones_v2_native_kl',models=args.models,datasets=args.datasets,seeds=args.seeds,
        input_mode='FullExo',tasks={d:args.tasks[d] for d in args.datasets},batch_size=args.batch_size,
        epochs=args.epochs,total_runs=len(args.models)*len(args.datasets)*len(args.seeds),
        oom_policy='record and skip OOM; continue; no automatic batch-size change',
        strict_reproducibility=True,shared_head_initialization='same seed and parameters for variable/type embeddings, query-Y, query-X and readout',
        backbone_information_paths='indirect paths allowed; only direct query edges have source_time <= query_time',
        labels='original observed future Y only; no interpolation',loss='common variable-macro masked MSE; DAG retains native beta*(TC L1+CC L1)' if regular else 'common variable-macro masked MSE; mTAN additionally retains native KL',
        mtan_kl_weight_by_dataset={d:native_kl_weight(d) for d in args.datasets} if 'mtan' in args.models else {},
        normalization='medical: existing train+valid seen-record MinMax; industrial: training-only MinMax',
        training=dict(optimizer='Adam',lr=.003,weight_decay=0.,scheduler='StepLR(10,.5)',early_stop_patience=5),
        dist_selected_blocks=args.dist_selected_blocks,ghl_input=str(args.ghl_data.resolve()),
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs!=50),plan_only=args.plan_only,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)))
    if regular or post_head:
        manifest.update(input_interpolation='linear; historical data only for history; supplied known X for future; endpoint hold; empty zero',
            grid_fit='training nonempty sample-dynamic-variable mean, rounded, minimum 2; same interval for future',
            seq_len_override=args.seq_len,prediction_interpolation='none; direct Y queries',
            grid_preparation='all splits before training; persistent cache shared across models/seeds',
            native_auxiliary_losses={'DAG':'native beta*(temporal L1 + covariate-history L1)'} if 'DAG' in args.models else {})
    if post_head:
        manifest.update(protocol='native_dag_future_only_post_head_exogenous_attention_v2',
            shared_head_initialization='same seed for the five residual attention modules',
            backbone_information_paths=('DAG: native historical Y/X and gridded known future X; '
                'other baselines: historical Y/X with raw known future X read after the native head'),
            prediction_interpolation='regular native predictions only, to original Y query times',
            correction='five adapted baselines only: raw known future X, scaled dot-product, source_time <= query_time, linear residual',
            loss='common variable-macro masked MSE; DAG and mTAN retain their native auxiliary losses')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]
    for seed in args.seeds:
        for dataset in args.datasets:
            for model in args.models:
                run=out/f'seed_{seed}'/dataset/model
                run.mkdir(parents=True)
                config=config_builder(args,model,dataset,seed)
                path=run/'config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
                row=dict(model=model,dataset=dataset,seed=seed,status='planned',exit_code=0,mse=None,mae=None,run_dir=str(run))
                if not args.plan_only:
                    cmd=[sys.executable,'-u','main.py','--config_path',str(path),'--device',args.device,
                        '--model_save_dir_path',str(run/'checkpoints'),'--result_save_dir_path',str(run/'results')]
                    started=time.perf_counter()
                    with (run/'run.log').open('w') as stream:
                        row['exit_code']=subprocess.run(cmd,cwd=ROOT,env=strict_environment(seed,os.environ),stdout=stream,stderr=subprocess.STDOUT).returncode
                    row.update(wall_seconds=time.perf_counter()-started,status='failed')
                    metrics=run/'results/metrics.json'
                    if row['exit_code']==0 and metrics.is_file():
                        test=json.loads(metrics.read_text())['test']
                        row.update(status='complete',mse=test['mse'],mae=test['mae'])
                if not args.plan_only:annotate_run(row,run/'run.log')
                rows.append(row);summarize(out,rows,args)
                print(f'{seed}/{dataset}/{model}: {row["status"]}',flush=True)
                if row['status'] in ('failed','interrupted'):
                    print(f'Strict experiment stopped; inspect {run/"run.log"}',file=sys.stderr)
                    return queue_exit_code(rows)
    print(f'Results: {out}')
    return queue_exit_code(rows)


if __name__=='__main__':
    raise SystemExit(main())

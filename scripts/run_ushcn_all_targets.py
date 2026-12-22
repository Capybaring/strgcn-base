#!/usr/bin/env python3
"""USHCN only: five targets, history only, six native baselines + TemporalTripleMPGNN."""
import argparse
import copy
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
REGULAR = ('DAG', 'CrossLinear', 'XLinears')
IRREGULAR = ('TPatchQueryFusion', 'HiPatchQueryFusion', 'MTANQueryFusion')
MODELS = (*REGULAR, *IRREGULAR, 'TemporalTripleMPGNN')
VARIABLES = ['SNOW', 'SNWD', 'PRCP', 'TMAX', 'TMIN']


def build_config(model, seed, args):
    source = 'TPatchQueryFusion' if model in REGULAR else model
    c = yaml.safe_load((ROOT/f'config/{source}/tpatch/ushcn.yaml').read_text())
    c = copy.deepcopy(c)
    c['global_config']['tpatch_data_root'] = str(args.data_root.resolve())
    d, t = c['data_config'], c['train_config']
    d['data_processor_params'].update(dataset='ushcn', split_seed=42,
        all_variables_as_targets=True, data_root=str(args.data_root.resolve()))
    d['dataset_params'].update(use_exogenous=False, known_future_exogenous_var_ids=[])
    if args.max_samples_per_split:
        d['data_processor_params']['max_samples_per_split'] = args.max_samples_per_split
    if model in REGULAR:
        d['dataset_name'] = 'RegularGridDataset'
        d['dataset_params'] = dict(seq_len=8 if args.small_model else args.seq_len,
            interpolation='linear', use_exogenous=False, known_future_exogenous_var_ids=[])
        c['model_config'] = dict(model_name=model, model_params=dict(future_fusion=False))
        if args.small_model:
            c['model_config']['model_params'].update(d_model=8, d_ff=16, n_heads=2,
                e_layers=1, patch_len=4, dropout=0.)
    elif model in IRREGULAR:
        # Five historical variables enter the unchanged native backbone. No
        # future-X plugin or extra output fusion MLP is meaningful without X.
        d['dataset_params'].update(backbone_history='y', include_future_x=False)
        params = c['model_config']['model_params']
        params.update(fusion_mode='none', future_x_causal=False)
        if args.small_model:
            params.update(hid_dim=8, n_heads=1, plugin_hidden=8, plugin_heads=2)
            if model == 'MTANQueryFusion':
                params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
            else:
                params['n_layer'] = 1
    else:
        params = c['model_config']['model_params']
        params.update(include_future_x=False, use_dcf_lag=False, use_time_decay=False)
        if args.small_model:
            params.update(hid_dim=8, num_heads=2, dropout=0.)
    t.update(random_seed=seed, device=args.device, batch_size=192)
    if args.epochs is not None:
        t['trainer_params']['max_epoch_num'] = args.epochs
    if args.profile_steps:
        t['trainer_params']['profile_steps'] = args.profile_steps
    return c


def write_summary(output, rows, seeds, models):
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    summary = []
    for model in models:
        good = [r for r in rows if r['model'] == model and r['exit_code'] == 0]
        row = dict(model=model, dataset='ushcn', protocol='all_five_targets_history_only',
            expected_seeds=seeds, completed_seeds=[r['seed'] for r in good],
            complete=len(good) == len(seeds))
        for metric in ('mse', 'mae'):
            values = [r[metric] for r in good]
            row[metric+'_mean'] = statistics.mean(values) if values else None
            row[metric+'_std'] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    (output/'summary_mean_std.json').write_text(json.dumps(summary, indent=2))
    with (output/'summary_mean_std.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seeds', type=int, nargs='+', default=[2025, 2026, 2027])
    p.add_argument('--models', choices=MODELS, nargs='+', default=list(MODELS))
    p.add_argument('--seq-len', type=int, default=48,
                   help='Regular baselines only: history grid points over 24 months (default 48)')
    p.add_argument('--epochs', type=int, help='Otherwise baselines=30, proposed model=50; original early stopping')
    p.add_argument('--profile-steps', type=int, default=0)
    p.add_argument('--max-samples-per-split', type=int)
    p.add_argument('--small-model', action='store_true')
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        p.error('Duplicate seeds/models')
    if args.seq_len < 2:
        p.error('--seq-len must be >= 2')
    if args.profile_steps < 0 or any(v is not None and v < 1 for v in (args.epochs, args.max_samples_per_split)):
        p.error('Epochs/sample limits must be positive and profile steps nonnegative')
    out = (args.output or ROOT/'results'/'ushcn_all_targets_history_only'/
           f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(dataset='ushcn', target_ids=list(range(5)), target_names=VARIABLES,
        exogenous_ids=[], known_future_exogenous_var_ids=[], all_variables_as_targets=True,
        models=args.models, seeds=args.seeds, batch_size=192, split_seed=42,
        regular_seq_len=8 if args.small_model else args.seq_len,
        regular_history_months=24, regular_forecast_months=1,
        native_regularization='retained (including mTAN KL)', role_file_unchanged=True,
        diagnostic=bool(args.small_model or args.max_samples_per_split or
                        (args.epochs is not None and args.epochs < 30)),
        plan_only=args.plan_only, execution='sequential models and seeds',
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    for seed in args.seeds:
        for model in args.models:
            run = out/f'seed_{seed}'/model
            run.mkdir(parents=True)
            config = run/'config.yaml'
            config.write_text(yaml.safe_dump(build_config(model, seed, args), sort_keys=False))
            if args.plan_only:
                continue
            command = [sys.executable, '-u', 'main.py', '--config_path', str(config),
                '--device', args.device, '--model_save_dir_path', str(run/'checkpoints'),
                '--result_save_dir_path', str(run/'results')]
            print(f'[{seed}] {model}: {run / "run.log"}', flush=True)
            start = time.perf_counter()
            with (run/'run.log').open('w') as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            row = dict(model=model, dataset='ushcn', seed=seed, exit_code=completed.returncode,
                       wall_seconds=time.perf_counter()-start, mse=None, mae=None)
            if completed.returncode == 0:
                metrics = json.loads((run/'results/metrics.json').read_text())
                row.update(mse=metrics['test']['mse'], mae=metrics['test']['mae'])
            annotate_run(row,run/'run.log')
            rows.append(row)
            write_summary(out, rows, args.seeds, args.models)
            print(f'[{seed}] {model} finished: exit={completed.returncode}', flush=True)
    print(f'USHCN all-variable outputs: {out}', flush=True)
    return queue_exit_code(rows)


if __name__ == '__main__':
    raise SystemExit(main())

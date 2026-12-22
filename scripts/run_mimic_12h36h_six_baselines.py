#!/usr/bin/env python3
"""Six existing baselines on MIMIC 12h -> 36h; isolated configs and summaries."""
import argparse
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
MODELS = (*REGULAR, *IRREGULAR)


def build_config(model, seed, mode, args):
    source = 'TPatchQueryFusion' if model in REGULAR else model
    c = yaml.safe_load((ROOT/f'config/{source}/tpatch/mimic.yaml').read_text())
    c['global_config']['tpatch_data_root'] = str(args.data_root.resolve())
    d, t = c['data_config'], c['train_config']
    d['data_processor_params'].update(dataset='mimic', split_seed=42,
        data_root=str(args.data_root.resolve()), history_hours=12., forecast_hours=36.)
    if args.max_samples_per_split is not None:
        d['data_processor_params']['max_samples_per_split'] = args.max_samples_per_split
    full = mode == 'FullExo'
    if model in REGULAR:
        # Same linear-grid adapter and official cores as run_regular_baselines.py.
        d['dataset_name'] = 'RegularGridDataset'
        d['dataset_params'] = dict(seq_len=8 if args.small_model else args.seq_len,
            interpolation='linear', cache_grid=True, use_exogenous=full,
            known_future_exogenous_var_ids='all' if full else [])
        d['dataloader_params']['drop_last'] = False
        c['model_config'] = dict(model_name=model, model_params=dict(future_fusion=True))
        if args.seq_len < 16:
            c['model_config']['model_params']['patch_len'] = max(1, args.seq_len // 2)
        if args.small_model:
            c['model_config']['model_params'].update(d_model=8, d_ff=16, n_heads=2,
                e_layers=1, patch_len=4, dropout=0.)
        t.update(trainer_name='TPatchForecastTrainer', metrics=['mse', 'mae', 'rmse'], load_checkpoint=False)
        t['trainer_params'] = dict(max_epoch_num=t['trainer_params']['max_epoch_num'],
            enable_early_stop=True, early_stop_patience=t['trainer_params'].get('early_stop_patience', 5),
            eval_metric_key='mse', eval_metric_min_is_best=True, enable_autocast=False, do_inverse_scaling=False)
    else:
        # Preserve dag_mlp_linear: historical Y/X backbone + output-time MLP.
        # Source configs already use the 12-hour protocol: t-Patch keeps 3 patches, Hi-Patch 2.
        # mTAND inherits this packing helper but its native encoder has no patches.
        dp = d['dataset_params']
        dp.update(backbone_history='yx',
            include_future_x=False, future_alignment='linear', use_exogenous=full,
            known_future_exogenous_var_ids='all' if full else [])
        params = c['model_config']['model_params']
        params.update(fusion_mode='mlp', future_x_causal=False)
        if args.small_model:
            params.update(hid_dim=8, n_heads=1, plugin_hidden=8, plugin_heads=2)
            if model == 'MTANQueryFusion':
                params.update(latent_dim=4, gen_hidden=8, te_dim=8, num_ref_points=8)
            else:
                params['n_layer'] = 1
    t.update(random_seed=seed, device=args.device, batch_size=32)
    if args.epochs is not None:
        t['trainer_params']['max_epoch_num'] = args.epochs
    return c


def write_summary(output, rows, seeds, models, modes):
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    summary = []
    for model in models:
        for mode in modes:
            good = [r for r in rows if r['model'] == model and r['input_mode'] == mode and r['exit_code'] == 0]
            row = dict(model=model, dataset='mimic', input_mode=mode, history_hours=12, forecast_hours=36,
                variant='linear' if model in REGULAR else 'dag_mlp_linear' if mode == 'FullExo' else 'history_only_mlp',
                expected_seeds=list(seeds), completed_seeds=[r['seed'] for r in good], complete=len(good) == len(seeds))
            for metric in ('mse', 'mae'):
                values = [r[metric] for r in good]
                row[metric+'_mean'] = statistics.mean(values) if values else None
                row[metric+'_std'] = statistics.stdev(values) if len(values) > 1 else None
            summary.append(row)
    (output/'summary_mean_std.json').write_text(json.dumps(summary, indent=2))
    with (output/'summary_mean_std.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seeds', type=int, nargs='+', default=[2024, 2025, 2026, 2027, 2028])
    parser.add_argument('--models', choices=MODELS, nargs='+', default=list(MODELS))
    parser.add_argument('--input-mode', choices=['FullExo', 'NoExo'], default='FullExo')
    parser.add_argument('--compare-exogenous', action='store_true', help='Run both FullExo and NoExo')
    parser.add_argument('--seq-len', type=int, default=12, help='Regular baselines: hourly history grid points')
    parser.add_argument('--epochs', type=int, help='Otherwise retain original baseline limit (30)')
    parser.add_argument('--max-samples-per-split', type=int)
    parser.add_argument('--small-model', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 for s in args.seeds) or len(args.models) != len(set(args.models)):
        parser.error('Seeds/models must be distinct; seeds must be nonnegative')
    if args.seq_len < 2 or any(v is not None and v < 1 for v in (args.epochs, args.max_samples_per_split)):
        parser.error('seq-len must be >=2; epoch/sample limits must be positive')
    modes = ['FullExo', 'NoExo'] if args.compare_exogenous else [args.input_mode]
    tag = 'compare_exogenous' if args.compare_exogenous else args.input_mode
    output = (args.output or ROOT/'results'/f'mimic_12h36h_six_baselines_{tag}'/
        f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(dataset='mimic', history_hours=12, forecast_hours=36, total_hours=48,
        history_interval='[0,12)', forecast_interval='[12,48]', input_modes=modes,
        models=args.models, seeds=args.seeds, total_runs=len(args.models)*len(args.seeds)*len(modes),
        regular_models=list(REGULAR), irregular_models=list(IRREGULAR), batch_size=32, split_seed=42,
        regular_seq_len=8 if args.small_model else args.seq_len, regular_interpolation='linear',
        regular_grid_cache='precompute before training; shared task-content-keyed archives',
        patch_sizes_hours={'TPatchQueryFusion':4, 'HiPatchQueryFusion':6, 'MTANQueryFusion':4},
        patch_rule='12-hour source spans preserve original patch counts; mTAND uses patches only for packing',
        native_regularization='retained, including mTAND KL', original_model_code_unchanged=True,
        role_file_unchanged=True, effective_target_count=53, effective_exogenous_count=43,
        epochs_override=args.epochs, early_stopping=True, execution='sequential seeds, input modes and models',
        std_definition='sample standard deviation across successful seeds (ddof=1); check complete',
        diagnostic=bool(args.small_model or args.max_samples_per_split or (args.epochs is not None and args.epochs < 30)),
        plan_only=args.plan_only,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows, planned = [], []
    for seed in args.seeds:
        for mode in modes:
            for model in args.models:
                run = output/f'seed_{seed}'/mode/model
                run.mkdir(parents=True)
                config = run/'config.yaml'
                config.write_text(yaml.safe_dump(build_config(model, seed, mode, args), sort_keys=False))
                if args.plan_only:
                    planned.append(dict(model=model, seed=seed, input_mode=mode, config=str(config)))
                    continue
                command = [sys.executable, '-u', 'main.py', '--config_path', str(config),
                    '--device', args.device, '--model_save_dir_path', str(run/'checkpoints'),
                    '--result_save_dir_path', str(run/'results')]
                print(f'[seed={seed}, {mode}, {model}] starting; log={run / "run.log"}', flush=True)
                started = time.perf_counter()
                with (run/'run.log').open('w') as log:
                    completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
                row = dict(model=model, dataset='mimic', seed=seed, input_mode=mode,
                    exit_code=completed.returncode, wall_seconds=time.perf_counter()-started, mse=None, mae=None)
                if completed.returncode == 0:
                    metrics = json.loads((run/'results/metrics.json').read_text())
                    row.update(mse=metrics['test']['mse'], mae=metrics['test']['mae'])
                annotate_run(row,run/'run.log')
                rows.append(row)
                write_summary(output, rows, args.seeds, args.models, modes)
                print(f'[seed={seed}, {mode}, {model}] finished: exit_code={completed.returncode}', flush=True)
    if args.plan_only:
        (output/'planned_runs.json').write_text(json.dumps(planned, indent=2))
    print(f'MIMIC 12h -> 36h six-baseline outputs: {output}', flush=True)
    return queue_exit_code(rows)


if __name__ == '__main__':
    raise SystemExit(main())

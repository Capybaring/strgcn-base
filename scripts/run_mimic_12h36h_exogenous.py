#!/usr/bin/env python3
"""MIMIC 12h -> 36h: unchanged three-mean TemporalTripleMPGNN, FullExo vs NoExo."""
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
MODES = ('FullExo', 'NoExo')
TEMPLATE = ROOT/'config/TemporalTripleMPGNN/tpatch/mimic.yaml'


def build_config(seed, mode, args):
    config = yaml.safe_load(TEMPLATE.read_text())
    config['global_config']['tpatch_data_root'] = str(args.data_root.resolve())
    data = config['data_config']
    data['data_processor_params'].update(dataset='mimic', split_seed=42,
        data_root=str(args.data_root.resolve()), history_hours=12., forecast_hours=36.)
    data['dataset_params'].update(use_exogenous=mode == 'FullExo',
        known_future_exogenous_var_ids='all' if mode == 'FullExo' else [])
    if args.max_samples_per_split is not None:
        data['data_processor_params']['max_samples_per_split'] = args.max_samples_per_split
    # The original model has no aggregation switch and always uses means.
    # Omit the optional branch's argument so this entry works on that model too.
    params = config['model_config']['model_params']
    params.pop('fusion_aggregation', None)
    params['include_future_x'] = mode == 'FullExo'
    if args.small_model:
        params.update(hid_dim=8, num_heads=2, dropout=0.)
    train = config['train_config']
    train.update(random_seed=seed, device=args.device)
    train['trainer_params'].update(max_epoch_num=args.epochs, profile_steps=args.profile_steps)
    return config


def write_summary(output, rows, seeds):
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    summary = []
    for mode in MODES:
        good = [r for r in rows if r['input_mode'] == mode and r['exit_code'] == 0]
        row = dict(model='TemporalTripleMPGNN', dataset='mimic', input_mode=mode,
            history_hours=12, forecast_hours=36, fusion_aggregation='mean',
            expected_seeds=list(seeds), completed_seeds=[r['seed'] for r in good],
            complete=len(good) == len(seeds))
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
    parser.add_argument('--seeds', type=int, nargs='+', default=[2025, 2026, 2027])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--profile-steps', type=int, default=0)
    parser.add_argument('--max-samples-per-split', type=int)
    parser.add_argument('--small-model', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(seed < 0 for seed in args.seeds):
        parser.error('Seeds must be distinct nonnegative integers')
    if args.epochs < 1 or args.profile_steps < 0 or (
        args.max_samples_per_split is not None and args.max_samples_per_split < 1
    ):
        parser.error('Epoch/sample limits must be positive; profile steps must be nonnegative')
    output = (args.output or ROOT/'results'/'mimic_12h36h_temporal_triple_mean_exogenous'/
        f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = yaml.safe_load(TEMPLATE.read_text())
    manifest = dict(model='TemporalTripleMPGNN', dataset='mimic',
        architecture='original three mean MPGNNs; unchanged temporal attention and queries',
        fusion_aggregation='mean', history_hours=12, forecast_hours=36, total_hours=48,
        history_interval='[0,12)', forecast_interval='[12,48]', time_scale_hours=48,
        input_modes=list(MODES), seeds=args.seeds, split_seed=42,
        batch_size=source['train_config']['batch_size'], epochs=args.epochs,
        early_stopping=source['train_config']['trainer_params']['enable_early_stop'],
        role_file='config/tpatch/roles/mimic.indices.json', role_file_unchanged=True,
        comparison='same endogenous targets; FullExo supplies historical and known-future X; NoExo removes all X',
        execution='sequential seeds, FullExo then NoExo per seed',
        std_definition='sample standard deviation across successful seeds (ddof=1); check complete',
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs < 50),
        plan_only=args.plan_only,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    for seed in args.seeds:
        for mode in MODES:
            run = output/f'seed_{seed}'/mode/'mimic'
            run.mkdir(parents=True)
            config = run/'config.yaml'
            config.write_text(yaml.safe_dump(build_config(seed, mode, args), sort_keys=False))
            if args.plan_only:
                continue
            command = [sys.executable, '-u', 'main.py', '--config_path', str(config),
                '--device', args.device, '--model_save_dir_path', str(run/'checkpoints'),
                '--result_save_dir_path', str(run/'results')]
            print(f'[seed={seed}, {mode}] starting; log={run / "run.log"}', flush=True)
            started = time.perf_counter()
            with (run/'run.log').open('w') as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
            row = dict(model='TemporalTripleMPGNN', dataset='mimic', seed=seed,
                input_mode=mode, exit_code=completed.returncode,
                wall_seconds=time.perf_counter()-started, mse=None, mae=None)
            if completed.returncode == 0:
                metrics = json.loads((run/'results/metrics.json').read_text())
                row.update(mse=metrics['test']['mse'], mae=metrics['test']['mae'])
            annotate_run(row,run/'run.log')
            rows.append(row)
            write_summary(output, rows, args.seeds)
            print(f'[seed={seed}, {mode}] finished: exit_code={completed.returncode}', flush=True)
    print(f'MIMIC 12h -> 36h comparison outputs: {output}', flush=True)
    return queue_exit_code(rows)


if __name__ == '__main__':
    raise SystemExit(main())

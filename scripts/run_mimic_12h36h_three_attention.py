#!/usr/bin/env python3
"""TemporalTripleMPGNN with attention in all three MPGNNs; MIMIC 12h -> 36h only."""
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
sys.path.insert(0, str(ROOT))
from scripts.run_mimic_12h36h_exogenous import build_config as build_mean_config


def build_config(seed, args):
    config = build_mean_config(seed, 'FullExo', args)
    params = config['model_config']['model_params']
    params.update(within_aggregation='attention', fusion_aggregation='attention',
        checkpoint_aggregation=not args.no_aggregation_checkpoint)
    if args.chunk_size is not None:
        params['receiver_chunk_size'] = args.chunk_size
    if args.score_budget is not None:
        params['attention_score_budget'] = args.score_budget
    return config


def write_summary(output, rows, seeds):
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    good = [r for r in rows if r['exit_code'] == 0]
    result = dict(model='TemporalTripleMPGNN', dataset='mimic', input_mode='FullExo',
        history_hours=12, forecast_hours=36, within_role_aggregation='attention',
        fusion_aggregation='attention', expected_seeds=list(seeds),
        completed_seeds=[r['seed'] for r in good], complete=len(good) == len(seeds))
    for metric in ('mse', 'mae'):
        values = [r[metric] for r in good]
        result[metric+'_mean'] = statistics.mean(values) if values else None
        result[metric+'_std'] = statistics.stdev(values) if len(values) > 1 else None
    (output/'summary_mean_std.json').write_text(json.dumps([result], indent=2))
    with (output/'summary_mean_std.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2025, 2026, 2027])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--profile-steps', type=int, default=0)
    parser.add_argument('--chunk-size', type=int, help='Optional receiver chunk size for memory control')
    parser.add_argument('--score-budget', type=int, help='Optional per-chunk score/mask element budget')
    parser.add_argument('--no-aggregation-checkpoint', action='store_true')
    parser.add_argument('--max-samples-per-split', type=int)
    parser.add_argument('--small-model', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(s < 0 for s in args.seeds):
        parser.error('Seeds must be distinct nonnegative integers')
    if args.profile_steps < 0 or any(v is not None and v < 1 for v in (
        args.epochs, args.chunk_size, args.score_budget, args.max_samples_per_split
    )):
        parser.error('Epochs, chunk/budget and sample limits must be positive; profile steps nonnegative')
    output = (args.output or ROOT/'results'/'mimic_12h36h_temporal_triple_attention_FullExo'/
        f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    example = build_config(args.seeds[0], args)
    manifest = dict(model='TemporalTripleMPGNN', architecture_version='temporal_triple_attention_mpgnn_v1',
        dataset='mimic', input_mode='FullExo', history_hours=12, forecast_hours=36,
        history_interval='[0,12)', forecast_interval='[12,48]', time_scale_hours=48,
        within_role_aggregation='attention', fusion_aggregation='attention', attention_mpgnn_count=3,
        attention='single head per MPGNN; Q/K learn weights over unchanged MLP messages; no new V/out/FFN',
        initialization='zero Q and independent random K per branch; legal-neighbor uniform at initialization',
        seeds=args.seeds, total_runs=len(args.seeds), split_seed=42,
        batch_size=example['train_config']['batch_size'], epochs=args.epochs, early_stopping=True,
        receiver_chunk_size=example['model_config']['model_params']['receiver_chunk_size'],
        attention_score_budget=example['model_config']['model_params']['attention_score_budget'],
        checkpoint_aggregation=not args.no_aggregation_checkpoint,
        causal_protocol='X-X/Y-Y source_time <= receiver_time; only historical X -> historical Y; queries read time-visible X',
        role_file_unchanged=True, effective_target_count=52, effective_exogenous_count=42,
        execution='one model, sequential seeds; no baseline queue or NoExo comparison', plan_only=args.plan_only,
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs < 50),
        std_definition='sample standard deviation across successful seeds (ddof=1); check complete',
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    for seed in args.seeds:
        run = output/f'seed_{seed}'/'FullExo'/'mimic'
        run.mkdir(parents=True)
        config = run/'config.yaml'
        config.write_text(yaml.safe_dump(build_config(seed, args), sort_keys=False))
        if args.plan_only:
            continue
        command = [sys.executable, '-u', 'main.py', '--config_path', str(config), '--device', args.device,
            '--model_save_dir_path', str(run/'checkpoints'), '--result_save_dir_path', str(run/'results')]
        print(f'[seed={seed}] three-attention MPGNN starting; log={run / "run.log"}', flush=True)
        started = time.perf_counter()
        with (run/'run.log').open('w') as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
        row = dict(model='TemporalTripleMPGNN', dataset='mimic', input_mode='FullExo', seed=seed,
            exit_code=completed.returncode, wall_seconds=time.perf_counter()-started, mse=None, mae=None)
        if completed.returncode == 0:
            metrics = json.loads((run/'results/metrics.json').read_text())
            row.update(mse=metrics['test']['mse'], mae=metrics['test']['mae'])
        rows.append(row)
        write_summary(output, rows, args.seeds)
        print(f'[seed={seed}] finished: exit_code={completed.returncode}', flush=True)
    print(f'MIMIC three-attention MPGNN outputs: {output}', flush=True)
    return int(any(r['exit_code'] for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())

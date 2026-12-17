#!/usr/bin/env python3
"""Shared MIMIC 12h -> 36h runner for attention or hierarchical gated means."""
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


def build_config(seed, args, aggregation='attention', mode='FullExo'):
    config = build_mean_config(seed, mode, args)
    params = config['model_config']['model_params']
    params.update(within_aggregation=aggregation, fusion_aggregation=aggregation,
        checkpoint_aggregation=not args.no_aggregation_checkpoint)
    if args.chunk_size is not None:
        params['receiver_chunk_size'] = args.chunk_size
    if args.score_budget is not None:
        params['attention_score_budget'] = args.score_budget
    return config


def write_summary(output, rows, seeds, aggregation='attention', modes=None):
    modes = modes or ['FullExo']
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    summary = []
    for mode in modes:
        good = [r for r in rows if r['exit_code'] == 0 and r.get('input_mode', 'FullExo') == mode]
        result = dict(model='TemporalTripleMPGNN', dataset='mimic', input_mode=mode,
            history_hours=12, forecast_hours=36, within_role_aggregation=aggregation,
            fusion_aggregation=aggregation, expected_seeds=list(seeds),
            completed_seeds=[r['seed'] for r in good], complete=len(good) == len(seeds))
        for metric in ('mse', 'mae'):
            values = [r[metric] for r in good]
            result[metric+'_mean'] = statistics.mean(values) if values else None
            result[metric+'_std'] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(result)
    (output/'summary_mean_std.json').write_text(json.dumps(summary, indent=2))
    with (output/'summary_mean_std.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary[0] if len(summary) == 1 else summary


def main(aggregation='attention'):
    if aggregation not in ('attention', 'hierarchical_mean'):
        raise ValueError('Unsupported fixed experiment aggregation')
    parser = argparse.ArgumentParser(description=f'MIMIC 12h -> 36h, three {aggregation} MPGNNs, FullExo/NoExo, three seeds')
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2025, 2026, 2027])
    parser.add_argument('--input-mode', choices=['FullExo', 'NoExo'], default='FullExo')
    parser.add_argument('--compare-exogenous', action='store_true', help='Run paired FullExo/NoExo for every seed')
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
    modes = ['FullExo', 'NoExo'] if args.compare_exogenous else [args.input_mode]
    tag = 'compare_exogenous' if args.compare_exogenous else args.input_mode
    output = (args.output or ROOT/'results'/f'mimic_12h36h_temporal_triple_{aggregation}_{tag}'/
        f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    example = build_config(args.seeds[0], args, aggregation, modes[0])
    manifest = dict(model='TemporalTripleMPGNN', architecture_version=f'temporal_triple_{aggregation}_mpgnn_v1',
        dataset='mimic', input_mode=tag, input_modes=modes, history_hours=12, forecast_hours=36,
        history_interval='[0,12)', forecast_interval='[12,48]', time_scale_hours=48,
        within_role_aggregation=aggregation, fusion_aggregation=aggregation,
        attention_mpgnn_count=3 if aggregation == 'attention' else 0,
        hierarchical_mean_mpgnn_count=3 if aggregation == 'hierarchical_mean' else 0,
        aggregation_definition=('single-head softmax over unchanged MLP messages' if aggregation == 'attention' else
            'variable sigmoid gate; state and time-gap node sigmoid gate; mean within variables then across nonempty variables; no gate-sum normalization'),
        initialization=('zero Q, independent K; uniform attention' if aggregation == 'attention' else
            'zero variable/node Q, zero biases/time weights; both sigmoid gates start at 0.5'),
        seeds=args.seeds, total_runs=len(args.seeds)*len(modes), split_seed=42,
        batch_size=example['train_config']['batch_size'], epochs=args.epochs, early_stopping=True,
        receiver_chunk_size=example['model_config']['model_params']['receiver_chunk_size'],
        attention_score_budget=example['model_config']['model_params']['attention_score_budget'],
        checkpoint_aggregation=not args.no_aggregation_checkpoint,
        causal_protocol='X-X/Y-Y source_time <= receiver_time; only historical X -> historical Y; queries read time-visible X',
        role_file_unchanged=True, effective_target_count=52, effective_exogenous_count=42,
        exogenous_input_count_by_mode={mode:42 if mode == 'FullExo' else 0 for mode in modes},
        execution='one model, sequential seeds and input modes; no baseline queue', plan_only=args.plan_only,
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs < 50),
        std_definition='sample standard deviation across successful seeds (ddof=1); check complete',
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    for seed in args.seeds:
        for mode in modes:
            run = output/f'seed_{seed}'/mode/'mimic'
            run.mkdir(parents=True)
            config = run/'config.yaml'
            config.write_text(yaml.safe_dump(build_config(seed, args, aggregation, mode), sort_keys=False))
            if args.plan_only:
                continue
            command = [sys.executable, '-u', 'main.py', '--config_path', str(config), '--device', args.device,
                '--model_save_dir_path', str(run/'checkpoints'), '--result_save_dir_path', str(run/'results')]
            print(f'[seed={seed}, {mode}] three-{aggregation} MPGNN starting; log={run / "run.log"}', flush=True)
            started = time.perf_counter()
            with (run/'run.log').open('w') as log:
                completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
            row = dict(model='TemporalTripleMPGNN', dataset='mimic', input_mode=mode, seed=seed,
                exit_code=completed.returncode, wall_seconds=time.perf_counter()-started, mse=None, mae=None)
            if completed.returncode == 0:
                metrics = json.loads((run/'results/metrics.json').read_text())
                row.update(mse=metrics['test']['mse'], mae=metrics['test']['mae'])
            rows.append(row)
            write_summary(output, rows, args.seeds, aggregation, modes)
            print(f'[seed={seed}, {mode}] finished: exit_code={completed.returncode}', flush=True)
    print(f'MIMIC three-{aggregation} MPGNN outputs: {output}', flush=True)
    return int(any(r['exit_code'] for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())

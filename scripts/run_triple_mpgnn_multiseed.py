#!/usr/bin/env python3
"""Shared multi-seed orchestration; default is the three-mean-MPGNN baseline.

The CausalGraphMPGNN entry reuses process isolation and summaries while selecting
the original dual-role causal-attention features and mean MPGNN fusion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import csv
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
SEEDS = (2025, 2026, 2027)


def summarize(output, datasets, mode):
    """Report all seeds and sample standard deviations; never hide missing runs."""
    rows = []
    for seed in SEEDS:
        path = output/f'seed_{seed}'/'summary.json'
        if path.exists():
            rows.extend(dict(row, seed=seed) for row in json.loads(path.read_text()))
    (output/'summary_all_seeds.json').write_text(json.dumps(rows, indent=2))
    aggregate = []
    for dataset in datasets:
        good = [r for r in rows if r['dataset'] == dataset and r['input_mode'] == mode and r['exit_code'] == 0]
        result = dict(dataset=dataset, input_mode=mode, expected_seeds=list(SEEDS),
                      completed_seeds=[r['seed'] for r in good], complete=len(good)==len(SEEDS))
        for metric in ('mse', 'mae'):
            values = [r[metric] for r in good if r.get(metric) is not None]
            result[metric+'_mean'] = statistics.mean(values) if values else None
            result[metric+'_std'] = statistics.stdev(values) if len(values)>1 else None
        aggregate.append(result)
    (output/'summary_mean_std.json').write_text(json.dumps(aggregate, indent=2))
    with (output/'summary_mean_std.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate[0]))
        writer.writeheader(); writer.writerows(aggregate)
    return aggregate


def main(model_name='TripleMPGNN'):
    if model_name not in ('TripleMPGNN', 'CausalGraphMPGNN', 'TTCNMPGNN', 'TemporalAttentionMPGNN', 'TemporalTripleMPGNN', 'TemporalJointMPGNN'):
        raise ValueError('Unsupported multi-seed model')
    triple = model_name == 'TripleMPGNN'
    ttcn = model_name == 'TTCNMPGNN'
    temporal = model_name in ('TemporalAttentionMPGNN','TemporalTripleMPGNN', 'TemporalJointMPGNN')
    temporal_joint = model_name == 'TemporalJointMPGNN'
    temporal_triple = model_name == 'TemporalTripleMPGNN'
    runner = 'run_triple_mpgnn.py' if triple else 'run_causal_graph_mpgnn.py'
    tag = 'triple_mpgnn_mean' if triple else 'causal_graph_mpgnn_no_time_decay_mean'
    if ttcn:
        runner, tag = 'run_ttcn_mpgnn.py', 'ttcn_mpgnn_mean'
    if temporal:
        runner, tag = 'run_temporal_attention_mpgnn.py', 'temporal_attention_late_variable_mpgnn_mean'
    if temporal_triple:
        runner, tag = 'run_temporal_triple_mpgnn.py', 'temporal_attention_triple_mpgnn_mean'
    if temporal_joint:
        runner, tag = 'run_temporal_joint_mpgnn.py', 'temporal_attention_joint_mpgnn_mean'
    p = argparse.ArgumentParser(description=f'{model_name}: mean fusion, DCF off, seeds {SEEDS}')
    p.add_argument('--output', type=Path)
    p.add_argument('--datasets', nargs='+', default=['activity', 'mimic', 'physionet', 'ushcn'],
                   choices=['activity', 'mimic', 'physionet', 'ushcn'])
    p.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    p.add_argument('--device', default='cpu')
    p.add_argument('--input-mode', choices=['FullExo', 'HistExo', 'NoExo'], default='FullExo')
    p.add_argument('--jobs', type=int, choices=[1, 2, 3], default=1 if temporal else 3,
                   help='Concurrent seed processes on the selected device; 1 runs sequentially')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--profile-steps', type=int, default=0)
    p.add_argument('--fusion-aggregation', choices=['mean','attention'], default='mean',
                   help='TemporalTripleMPGNN only: replace X-to-Y mean by attention')
    p.add_argument('--checkpoint', action='store_true')
    p.add_argument('--time-decay', action='store_true',
                   help='CausalGraphMPGNN only: additive per-head time-decay bias in feature attention')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--small-model', action='store_true')
    p.add_argument('--max-samples-per-split', type=int)
    args = p.parse_args()
    if args.fusion_aggregation == 'attention':
        if not temporal_triple:
            p.error('Multi-seed attention fusion requires TemporalTripleMPGNN')
        tag = 'temporal_attention_triple_mpgnn_attention_fusion'
    if args.time_decay:
        if model_name != 'CausalGraphMPGNN':
            p.error('TripleMPGNN has no feature attention; time decay requires CausalGraphMPGNN')
        tag = 'causal_graph_mpgnn_time_decay_bias_mean'
    if args.epochs < 1 or args.profile_steps < 0 or (args.max_samples_per_split is not None and args.max_samples_per_split < 1):
        p.error('Epoch/sample limits must be positive; profile steps must be nonnegative')
    if len(args.datasets) != len(set(args.datasets)):
        p.error('Duplicate datasets')
    output = (args.output or ROOT/'results'/f'{tag}_seeds_2025_2026_2027_{args.input_mode}'/
              f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model=model_name, mpgnn_operator_count=3 if (triple or temporal_triple) else 1, fusion_aggregation=args.fusion_aggregation,
        feature_aggregation='mean' if triple else 'ttcn' if ttcn else 'variable_temporal_attention' if temporal else 'attention', feature_stream_count=2,
        feature_parameter_sharing=not (triple or ttcn or temporal),
        within_role_mpgnn=temporal_triple, role_aware_mpgnn=not temporal_joint, query_attention_blocks=2,
        time_decay=args.time_decay, time_decay_scope='feature attention only' if args.time_decay else None,
        time_decay_formula='logit -= softplus(rate_head) * normalized_time_gap; static-source age=0' if args.time_decay else None,
        dcf_lag=False, seeds=list(SEEDS),
        jobs=args.jobs, device=args.device, datasets=args.datasets, input_mode=args.input_mode,
        batch_sizes={d:192 if d=='ushcn' else 32 for d in args.datasets},
        split_seed=42, epochs=args.epochs, early_stopping=True, plan_only=args.plan_only,
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs<50),
        std_definition='sample standard deviation across successful seeds (ddof=1); check complete',
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    lock, processes, stopping = threading.Lock(), [], threading.Event()

    def run(seed):
        run_dir = output/f'seed_{seed}'
        command = [sys.executable, '-u', 'scripts/'+runner, '--output', str(run_dir),
            '--datasets', *args.datasets, '--data-root', str(args.data_root.resolve()),
            '--device', args.device, '--input-mode', args.input_mode, '--seed', str(seed),
            '--layers', '1', '--no-dcf-lag',
            '--epochs', str(args.epochs), '--profile-steps', str(args.profile_steps)]
        if triple or temporal_triple:
            command.extend(['--fusion-aggregation', args.fusion_aggregation])
        for flag in ('checkpoint', 'plan_only', 'small_model', 'time_decay'):
            if getattr(args, flag): command.append('--'+flag.replace('_','-'))
        if args.max_samples_per_split:
            command.extend(['--max-samples-per-split', str(args.max_samples_per_split)])
        started = time.perf_counter()
        print(f'[seed={seed}] starting; log={output / f"seed_{seed}.log"}', flush=True)
        with (output/f'seed_{seed}.log').open('w') as log:
            with lock:
                if stopping.is_set():
                    return dict(seed=seed, exit_code=130, wall_seconds=time.perf_counter()-started)
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, env={**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'})
                processes.append(process)
            code = process.wait()
        result = annotate_run(dict(seed=seed, exit_code=code, wall_seconds=time.perf_counter()-started),output/f'seed_{seed}.log')
        print(f'[seed={seed}] finished: exit_code={code}', flush=True)
        return result

    executor = ThreadPoolExecutor(max_workers=args.jobs)
    results, futures = [], []
    try:
        for seed in SEEDS:
            futures.append(executor.submit(run, seed))
        for future in as_completed(futures):
            results.append(future.result())
            (output/'seed_status.json').write_text(json.dumps(sorted(results, key=lambda r:r['seed']), indent=2))
    except BaseException:
        # Include training grandchildren: stopping the launcher must stop its GPU jobs.
        stopping.set()
        for future in futures: future.cancel()
        with lock:
            for process in processes:
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: pass
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    aggregate = summarize(output, args.datasets, args.input_mode) if not args.plan_only else []
    print(f'{model_name} multi-seed outputs: {output}', flush=True)
    return queue_exit_code(results)


if __name__ == '__main__':
    raise SystemExit(main())

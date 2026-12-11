#!/usr/bin/env python3
"""Run three mean-aggregation MPGNNs at seeds 2025/2026/2027, with isolated outputs."""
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--datasets', nargs='+', default=['activity', 'mimic', 'physionet', 'ushcn'],
                   choices=['activity', 'mimic', 'physionet', 'ushcn'])
    p.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    p.add_argument('--device', default='cpu')
    p.add_argument('--input-mode', choices=['FullExo', 'HistExo', 'NoExo'], default='FullExo')
    p.add_argument('--jobs', type=int, choices=[1, 2, 3], default=3,
                   help='Concurrent seed processes on the selected device; 1 runs sequentially')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--profile-steps', type=int, default=0)
    p.add_argument('--checkpoint', action='store_true')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--small-model', action='store_true')
    p.add_argument('--max-samples-per-split', type=int)
    args = p.parse_args()
    if args.epochs < 1 or args.profile_steps < 0 or (args.max_samples_per_split is not None and args.max_samples_per_split < 1):
        p.error('Epoch/sample limits must be positive; profile steps must be nonnegative')
    if len(args.datasets) != len(set(args.datasets)):
        p.error('Duplicate datasets')
    output = (args.output or ROOT/'results'/f'triple_mpgnn_mean_seeds_2025_2026_2027_{args.input_mode}'/
              f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model='TripleMPGNN', mpgnn_operator_count=3, fusion_aggregation='mean',
        feature_aggregation='mean', time_decay=False, dcf_lag=False, seeds=list(SEEDS),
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
        command = [sys.executable, '-u', 'scripts/run_triple_mpgnn.py', '--output', str(run_dir),
            '--datasets', *args.datasets, '--data-root', str(args.data_root.resolve()),
            '--device', args.device, '--input-mode', args.input_mode, '--seed', str(seed),
            '--fusion-aggregation', 'mean', '--layers', '1', '--no-dcf-lag',
            '--epochs', str(args.epochs), '--profile-steps', str(args.profile_steps)]
        for flag in ('checkpoint', 'plan_only', 'small_model'):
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
        result = dict(seed=seed, exit_code=code, wall_seconds=time.perf_counter()-started)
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
    print(f'TripleMPGNN multi-seed outputs: {output}', flush=True)
    return int(any(r['exit_code'] for r in results) or any(not r['complete'] for r in aggregate))


if __name__ == '__main__':
    raise SystemExit(main())

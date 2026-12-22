#!/usr/bin/env python3
"""One sequential queue: new model (4 datasets), then 6 baselines (no Activity).

Always jobs=1, fixed seeds 2025/2026/2027; defaults to visible device cuda:2.
Baseline hyperparameters/epoch limits retain their existing configuration.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    p.add_argument('--device', default='cuda:2')
    p.add_argument('--epochs', type=int, default=50, help='New model epoch limit only')
    p.add_argument('--baseline-epochs', type=int, help='Optional override; default preserves original configs')
    p.add_argument('--profile-steps', type=int, default=0, help='New model training-batch timing')
    p.add_argument('--checkpoint', action='store_true', help='New model attention checkpointing')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--small-model', action='store_true')
    p.add_argument('--max-samples-per-split', type=int)
    a = p.parse_args()
    if a.epochs < 1 or a.profile_steps < 0 or any(
        v is not None and v < 1 for v in (a.baseline_epochs, a.max_samples_per_split)):
        p.error('Epoch/sample limits must be positive; profile-steps nonnegative')
    output = (a.output or ROOT/'results/temporal_then_six_sequential'/
              f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    common = ['--device', a.device, '--jobs', '1', '--data-root', str(a.data_root.resolve())]
    for flag in ('plan_only', 'small_model'):
        if getattr(a, flag):
            common.append('--'+flag.replace('_', '-'))
    if a.max_samples_per_split:
        common += ['--max-samples-per-split', str(a.max_samples_per_split)]
    stages = [
        ('new_model', [sys.executable, '-u', 'scripts/run_temporal_attention_mpgnn_multiseed.py',
            '--output', str(output/'new_model'), '--datasets', 'activity', 'mimic', 'physionet', 'ushcn',
            '--input-mode', 'FullExo', '--epochs', str(a.epochs), '--profile-steps', str(a.profile_steps), *common]),
        ('six_baselines_remaining', [sys.executable, '-u', 'scripts/run_six_baselines_multiseed.py',
            '--output', str(output/'six_baselines_remaining'),
            '--datasets', 'mimic', 'physionet', 'ushcn', '--group', 'all', *common]),
    ]
    if a.checkpoint:
        stages[0][1].append('--checkpoint')
    if a.baseline_epochs is not None:
        stages[1][1] += ['--epochs', str(a.baseline_epochs)]
    manifest = dict(device=a.device, jobs=1, seeds=[2025, 2026, 2027], input_mode='FullExo',
        new_model_datasets=['activity', 'mimic', 'physionet', 'ushcn'],
        baseline_datasets=['mimic', 'physionet', 'ushcn'], skipped_baseline_datasets=['activity'],
        expected_runs=dict(new_model=12, six_baselines_remaining=54),
        new_model_epochs=a.epochs, baseline_epochs_override=a.baseline_epochs,
        plan_only=a.plan_only, stages=[dict(name=name, command=command) for name,command in stages],
        commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    statuses = []
    print(f'Sequential queue: {output}', flush=True)
    for name, command in stages:
        status = dict(stage=name, state='running', started=datetime.now().isoformat())
        statuses.append(status)
        (output/'stage_status.json').write_text(json.dumps(statuses, indent=2))
        print(f'Starting {name}; jobs=1; device={a.device}', flush=True)
        with (output/f'{name}.log').open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
            try:
                code = process.wait()
            except BaseException:
                # Notify launcher so its own cleanup also stops detached GPU
                # training grandchildren rather than leaving orphan jobs.
                try:
                    os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                process.wait()
                status.update(state='interrupted', finished=datetime.now().isoformat())
                (output/'stage_status.json').write_text(json.dumps(statuses, indent=2))
                raise
        status.update(state=('planned' if a.plan_only else 'complete') if code==0 else 'failed',
                      exit_code=code, finished=datetime.now().isoformat())
        annotate_run(status,output/f'{name}.log')
        (output/'stage_status.json').write_text(json.dumps(statuses, indent=2))
        if code and not status['oom']:
            print(f'{name} failed ({code}); stopped before next stage. See {output/f"{name}.log"}', flush=True)
            return queue_exit_code(statuses)
        print(f'Finished {name}', flush=True)
    print(f'All stages finished: {output}', flush=True)
    return queue_exit_code(statuses)


if __name__ == '__main__':
    raise SystemExit(main())

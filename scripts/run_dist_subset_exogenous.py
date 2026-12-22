#!/usr/bin/env python3
"""Paired five-seed DIST FullExo/NoExo with six of ten time blocks."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
sys.path.insert(0, str(ROOT))
from scripts.run_four_datasets import run_main, save_summary

DEFAULT_BLOCKS = [0, 2, 4, 5, 7, 9]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dist-data', type=Path, default=ROOT/'data/processed/DIST.npz')
    p.add_argument('--selected-blocks', type=int, nargs='+', default=DEFAULT_BLOCKS,
                   help='Zero-based block IDs, selected after forming ten time blocks')
    p.add_argument('--seeds', type=int, nargs='+', default=[2024, 2025, 2026, 2027, 2028])
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--aggregation', choices=['hierarchical_mean', 'mean', 'attention'], default='hierarchical_mean')
    p.add_argument('--epochs', type=int, help='Otherwise retain model default of 50 epochs and early stopping')
    p.add_argument('--max-samples-per-split', type=int, help='Diagnostic limit, not for formal experiments')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--output', type=Path)
    a = p.parse_args(argv)
    if (not a.selected_blocks or len(set(a.selected_blocks)) != len(a.selected_blocks)
            or any(i < 0 or i > 9 for i in a.selected_blocks)):
        p.error('Select distinct block IDs in 0..9')
    if len(set(a.seeds)) != len(a.seeds) or any(i < 0 for i in a.seeds):
        p.error('Select distinct nonnegative seeds')
    if any(i is not None and i < 1 for i in (a.batch_size, a.epochs, a.max_samples_per_split)):
        p.error('Batch, epochs and diagnostic limits must be positive')
    a.dist_selected_blocks = sorted(a.selected_blocks)
    a.industrial_batch_size = a.batch_size
    out = (a.output or ROOT/'results/dist_subset_exogenous'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    modes = ['FullExo', 'NoExo']
    manifest = dict(model='TemporalTripleMPGNN', dataset='dist', seeds=a.seeds,
                    input_modes=modes, total_runs=len(a.seeds)*2, split_blocks=10,
                    selected_blocks=a.dist_selected_blocks, block_index_base=0,
                    history_seconds=600, forecast_seconds=150, aggregation=a.aggregation,
                    batch_size=a.batch_size, plan_only=a.plan_only,
                    diagnostic=bool(a.max_samples_per_split or (a.epochs is not None and a.epochs < 50)),
                    selection='fixed time-spread blocks before filtering; same windows and targets for both modes',
                    normalization='training windows in selected blocks only',
                    execution='sequential seeds and input modes; no baseline or GHL',
                    std_definition='sample standard deviation, ddof=1')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows = []
    for seed in a.seeds:
        for mode in modes:
            a.mode = mode
            dest = out/mode/f'seed_{seed}'/'dist'/'TemporalTripleMPGNN'
            row = run_main(a, 'TemporalTripleMPGNN', 'dist', seed, dest)
            row['input_mode'] = mode
            cfg = yaml.safe_load((dest/'config.yaml').read_text())
            dp = cfg['data_config']['data_processor_params']
            assert (dp['history_len'], dp['forecast_len'], dp['split_blocks']) == (600, 150, 10)
            rows.append(row)
            print(f'{seed}/{mode}: {row["exit_code"]}', flush=True)
            (out/'runs.json').write_text(json.dumps(rows, indent=2)+'\n')
    if not a.plan_only:
        summary = []
        for mode in modes:
            save_summary(out/mode, [r for r in rows if r['input_mode'] == mode], a.seeds)
            for item in json.loads((out/mode/'summary_mean_std.json').read_text()):
                item.update(input_mode=mode, aggregation=a.aggregation, selected_blocks=a.dist_selected_blocks)
                summary.append(item)
        (out/'summary_mean_std.json').write_text(json.dumps(summary, indent=2)+'\n')
        with (out/'summary_mean_std.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
        (out/'runs.json').write_text(json.dumps(rows, indent=2)+'\n')
    print(f'Results: {out}', flush=True)
    return queue_exit_code(rows)


if __name__ == '__main__':
    raise SystemExit(main())

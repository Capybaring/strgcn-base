#!/usr/bin/env python3
"""Run separate variable time graphs, conditioned relation attention and prefix MPGNN."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=['activity', 'mimic', 'physionet', 'ushcn'])
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    parser.add_argument('--processed-root', type=Path, default=ROOT/'data/processed')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--input-mode', choices=['FullExo', 'HistExo', 'NoExo'], default='FullExo')
    parser.add_argument('--compare-exogenous', action='store_true')
    parser.add_argument('--temporal-graph', action=argparse.BooleanOptionalAction, default=True,
                        help='Same-variable time graphs condition relation Q/K (default on)')
    parser.add_argument('--time-value-gate', action=argparse.BooleanOptionalAction, default=False,
                        help='Legacy post-softmax gate; requires --no-temporal-graph')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--chunk-size', type=int, default=256)
    parser.add_argument('--small-model', action='store_true')
    parser.add_argument('--max-samples-per-split', type=int)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--profile-steps', type=int, default=0,
                        help='Print synchronized timing for the first N training batches')
    parser.add_argument('--checkpoint', action='store_true', help='Enable attention recomputation to save memory')
    parser.add_argument('--no-checkpoint', action='store_true',
                        help='Trade more memory for less backward recomputation')
    args = parser.parse_args()
    if args.temporal_graph and args.time_value_gate:
        parser.error('Temporal graphs replace time-value gates; select only one')
    if args.profile_steps < 0:
        parser.error('profile-steps must be nonnegative')
    for value in (args.epochs, args.layers, args.chunk_size, args.batch_size, args.max_samples_per_split):
        if value is not None and value < 1:
            parser.error('Epochs, layers, chunks, batch size and sample limit must be positive')
    configs = {p.stem.lower(): p for p in (ROOT/'config/CausalGraphMPGNN').glob('*/*.yaml')}
    if len(set(d.lower() for d in args.datasets)) != len(args.datasets):
        parser.error('Duplicate datasets')
    if any(d.lower() not in configs for d in args.datasets):
        parser.error('Supported datasets: ' + ', '.join(sorted(configs)))
    modes = ['FullExo', 'NoExo'] if args.compare_exogenous else [args.input_mode]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model='CausalGraphMPGNN', architecture_version='causal_graph_mpgnn_v1_8_temporal_relation_graphs',
        execution_version='variable_segment_time_graph_qk_prefix_mpgnn_v1', temporal_graph=args.temporal_graph,
        temporal_graph_pooling='whole-variable-segment mean; no prefix summaries' if args.temporal_graph else None,
        temporal_features_in='feature Q/K only' if args.temporal_graph else None,
        strict_prefix_causal=not args.temporal_graph, time_decay=args.time_value_gate,
        time_decay_location='attention_message' if args.time_value_gate else 'none', time_value_gate=args.time_value_gate,
        arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs < 50),
        run_order=[dict(input_mode=m, dataset=d) for m in modes for d in args.datasets],
        relation_estimator=None,
        causal_protocol='direct attention/fusion/query time masks retained; whole-segment time summaries may carry later observations' if args.temporal_graph else 'within-role causal attention; time-constrained historical X->Y prefix fusion; historical/known-future X query',
        static_metadata='baseline IDs from dataset packet',
        loss='existing masked/variable-macro MSE, no auxiliary terms')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    for mode in modes:
        for dataset in args.datasets:
            template = configs[dataset.lower()]
            config = yaml.safe_load(template.read_text())
            records = template.parent.name == 'tpatch'
            data = config['data_config']
            if records:
                config['global_config']['tpatch_data_root'] = str(args.data_root.resolve())
                data['data_processor_params']['data_root'] = str(args.data_root.resolve())
            else:
                config['global_config']['exen_data_path'] = str(args.processed_root.resolve() / (template.stem+'.npz'))
            data['dataset_params'].update(use_exogenous=mode != 'NoExo',
                known_future_exogenous_var_ids='all' if mode == 'FullExo' else [])
            if args.max_samples_per_split:
                data['data_processor_params']['max_samples_per_split' if records else 'max_windows_per_split'] = args.max_samples_per_split
            params = config['model_config']['model_params']
            params.update(n_layer=args.layers, receiver_chunk_size=args.chunk_size, include_future_x=mode == 'FullExo',
                          use_time_value_gate=args.time_value_gate, use_temporal_graph=args.temporal_graph)
            params['checkpoint_messages'] = args.checkpoint and not args.no_checkpoint
            if args.small_model:
                params.update(hid_dim=8, num_heads=2, dropout=0.)
            train = config['train_config']
            train['random_seed'] = args.seed
            train['trainer_params']['max_epoch_num'] = args.epochs
            train['trainer_params']['profile_steps'] = args.profile_steps
            if args.batch_size:
                train['batch_size'] = args.batch_size
            run = output/mode/dataset
            run.mkdir(parents=True)
            path = run/'config.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            if args.plan_only:
                continue
            command = [sys.executable, '-u', 'main.py', '--config_path', str(path), '--device', args.device,
                       '--model_save_dir_path', str(run/'checkpoints'), '--result_save_dir_path', str(run/'results')]
            started = time.perf_counter()
            with (run/'run.log').open('w') as log, subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                    env={**os.environ, 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}) as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            row = dict(dataset=dataset, input_mode=mode, exit_code=code, wall_seconds=time.perf_counter()-started,
                       seed=args.seed, mse=None, mae=None, parameters=None)
            if not code:
                metrics = json.loads((run/'results/metrics.json').read_text())
                row.update(mse=metrics['test'].get('mse'), mae=metrics['test'].get('mae'),
                           parameters=metrics.get('parameter_count', metrics['protocol']['graph_operator']['parameter_count']))
            rows.append(row)
            (output/'summary.json').write_text(json.dumps(rows, indent=2))
            with (output/'summary.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
    print(f'CausalGraphMPGNN outputs: {output}', flush=True)
    return int(any(row['exit_code'] for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())

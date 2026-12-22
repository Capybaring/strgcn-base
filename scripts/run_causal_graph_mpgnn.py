#!/usr/bin/env python3
"""Run no-decay graph attention and classical DCF lag-assisted X-to-Y MPGNN."""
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
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code


def main(model_name='CausalGraphMPGNN'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', default=['activity', 'mimic', 'physionet', 'ushcn'])
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    parser.add_argument('--processed-root', type=Path, default=ROOT/'data/processed')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--input-mode', choices=['FullExo', 'HistExo', 'NoExo'], default='FullExo')
    parser.add_argument('--compare-exogenous', action='store_true')
    parser.add_argument('--time-decay', action='store_true',
                        help='Enable decay for the baseline; default is the no-time-decay ablation')
    parser.add_argument('--dcf-lag', action=argparse.BooleanOptionalAction, default=model_name=='CausalGraphMPGNN')
    parser.add_argument('--dcf-bins', type=int, default=17)
    parser.add_argument('--dcf-max-lag-fraction', type=float, default=.5)
    parser.add_argument('--dcf-min-pairs', type=int, default=5)
    parser.add_argument('--dcf-min-observations', type=int, default=3)
    parser.add_argument('--lag-strength', type=float, default=.5)
    parser.add_argument('--lag-bandwidth-bins', type=float, default=1.)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--fusion-aggregation', choices=['mean', 'attention'], default='mean',
                        help='TripleMPGNN/TemporalTripleMPGNN X-to-Y fusion only; X-X/Y-Y remain mean')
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
    if model_name in ('TTCNMPGNN','TemporalAttentionMPGNN','TemporalTripleMPGNN','TemporalJointMPGNN') and (args.dcf_lag or args.time_decay):
        parser.error('TTCN/temporal attention experiments require DCF and time decay off')
    if args.fusion_aggregation == 'attention' and (model_name not in ('TripleMPGNN', 'TemporalTripleMPGNN') or args.dcf_lag):
        parser.error('Attention aggregation requires TripleMPGNN or TemporalTripleMPGNN with DCF disabled')
    if model_name in ('TripleMPGNN','TTCNMPGNN') and args.time_decay:
        parser.error('TripleMPGNN has no time-decay operator')
    if args.dcf_bins < 2 or args.dcf_min_pairs < 1 or args.dcf_min_observations < 2:
        parser.error('DCF needs >=2 bins, >=1 pair/bin and >=2 observations/variable')
    if not 0 < args.dcf_max_lag_fraction <= 1 or not 0 <= args.lag_strength <= 1 or args.lag_bandwidth_bins <= 0:
        parser.error('Invalid DCF maximum lag fraction, fusion strength or bandwidth')
    if args.profile_steps < 0:
        parser.error('profile-steps must be nonnegative')
    for value in (args.epochs, args.layers, args.chunk_size, args.batch_size, args.max_samples_per_split):
        if value is not None and value < 1:
            parser.error('Epochs, layers, chunks, batch size and sample limit must be positive')
    configs = {p.stem.lower(): p for p in (ROOT/'config'/model_name).glob('*/*.yaml')}
    if len(set(d.lower() for d in args.datasets)) != len(args.datasets):
        parser.error('Duplicate datasets')
    if any(d.lower() not in configs for d in args.datasets):
        parser.error('Supported datasets: ' + ', '.join(sorted(configs)))
    modes = ['FullExo', 'NoExo'] if args.compare_exogenous else [args.input_mode]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model=model_name, architecture_version='triple_mpgnn_v1' if model_name=='TripleMPGNN' else 'causal_graph_mpgnn_v1_9_classical_dcf_lag',
        execution_version='dual_role_prefix_feature_mpgnn_and_directed_fusion_v1' if model_name=='TripleMPGNN' else 'classical_dcf_peak_scalar_lag_weighted_mpgnn_v1', time_decay=args.time_decay,
        dcf_lag=args.dcf_lag, strict_prefix_causal=not args.dcf_lag,
        dcf_config=dict(bins=args.dcf_bins, max_lag_fraction=args.dcf_max_lag_fraction,
            min_pairs=args.dcf_min_pairs, min_observations=args.dcf_min_observations,
            lag_strength=args.lag_strength, lag_bandwidth_bins=args.lag_bandwidth_bins),
        arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        diagnostic=bool(args.small_model or args.max_samples_per_split or args.epochs < 50),
        run_order=[dict(input_mode=m, dataset=d) for m in modes for d in args.datasets],
        relation_estimator='historical raw-value global-normalized DCF absolute peak; one variable-pair lag matrix/sample' if args.dcf_lag else None,
        causal_protocol='direct edge masks retained; lag estimated from complete history at forecast origin, not per-receiver prefixes' if args.dcf_lag else ('within-role causal MPGNN; time-constrained historical X->Y prefix fusion; historical/known-future X query attention' if model_name=='TripleMPGNN' else 'within-role causal attention; time-constrained historical X->Y prefix fusion; historical/known-future X query'),
        static_metadata='baseline IDs from dataset packet',
        loss='existing masked/variable-macro MSE, no auxiliary terms')
    if model_name == 'TripleMPGNN':
        manifest['fusion_aggregation'] = args.fusion_aggregation
        if args.fusion_aggregation == 'attention':
            manifest.update(architecture_version='triple_mpgnn_attention_aggregation_v1',
                execution_version='prefix_mean_features_chunked_attention_weighted_fusion_v1',
                causal_protocol='within-role causal mean MPGNN; time-constrained historical X->Y attention-weighted MPGNN; unchanged historical/known-future X query')
    if model_name == 'CausalGraphMPGNN' and args.time_decay and not args.dcf_lag:
        manifest.update(architecture_version='causal_graph_mpgnn_additive_time_decay_bias_v1',
            execution_version='causal_attention_logit_decay_prefix_mean_fusion_v1',
            time_decay_scope='feature attention only; no decay in fusion or queries')
    if model_name == 'TemporalAttentionMPGNN':
        manifest.update(architecture_version='variable_temporal_attention_late_identity_mpgnn_v1',
            execution_version='per_variable_causal_sdpa_concat_variable_prefix_mean_fusion',
            causal_protocol='same-variable causal temporal attention; late variable concatenation; historical X->Y prefix mean; unchanged queries')
    if model_name == 'TemporalTripleMPGNN':
        manifest.update(architecture_version='temporal_attention_triple_mean_mpgnn_v1',
            execution_version='per_variable_causal_sdpa_then_parallel_role_prefix_means_then_directed_fusion',
            mpgnn_operator_count=3,
            causal_protocol='per-variable causal attention; parallel causal X-X/Y-Y MPGNN; historical X->Y; unchanged queries')
    if model_name == 'TemporalTripleMPGNN':
        manifest['fusion_aggregation'] = args.fusion_aggregation
        if args.fusion_aggregation == 'attention':
            manifest.update(architecture_version='temporal_triple_mpgnn_attention_fusion_v1',
                execution_version='unchanged_temporal_and_within_role_means_chunked_sdpa_fusion',
                causal_protocol='unchanged per-variable attention and X-X/Y-Y means; historical X->Y attention-weighted MLP messages; unchanged queries')
    if model_name == 'TemporalJointMPGNN':
        manifest.update(architecture_version='temporal_attention_joint_mean_mpgnn_v1',
            execution_version='per_variable_causal_sdpa_then_joint_role_agnostic_prefix_mean',
            mpgnn_operator_count=1, role_aware_mpgnn=False,
            causal_protocol='per-variable causal attention; one all-variable causal mean MPGNN without role embeddings; unchanged queries')
    if model_name == 'TTCNMPGNN':
        manifest.update(architecture_version='causal_point_ttcn_mean_mpgnn_v1',
            execution_version='length_bucket_prefix_ttcn_v1',
            causal_protocol='per-variable local causal TTCN; historical X->Y mean MPGNN; unchanged queries')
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
                          use_time_decay=args.time_decay, use_dcf_lag=args.dcf_lag,
                          dcf_bins=args.dcf_bins, dcf_max_lag_fraction=args.dcf_max_lag_fraction,
                          dcf_min_pairs=args.dcf_min_pairs, dcf_min_observations=args.dcf_min_observations,
                          lag_strength=args.lag_strength, lag_bandwidth_bins=args.lag_bandwidth_bins)
            params['checkpoint_messages'] = args.checkpoint and not args.no_checkpoint
            if model_name in ('TripleMPGNN', 'TemporalTripleMPGNN'):
                params['fusion_aggregation'] = args.fusion_aggregation
            if model_name == 'TemporalTripleMPGNN' and args.fusion_aggregation == 'attention':
                params['checkpoint_aggregation'] = not args.no_checkpoint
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
            annotate_run(row,run/'run.log')
            rows.append(row)
            (output/'summary.json').write_text(json.dumps(rows, indent=2))
            with (output/'summary.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
    print(f'{model_name} outputs: {output}', flush=True)
    return queue_exit_code(rows)


if __name__ == '__main__':
    raise SystemExit(main())

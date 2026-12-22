#!/usr/bin/env python3
"""Top-K joint graph forecasts with forecast-origin known future X."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code
DATASETS = ("activity", "mimic", "physionet", "ushcn", "dist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/tpatch-data")
    parser.add_argument(
        "--dist-data", type=Path, default=ROOT / "data/processed/DIST.npz"
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=1,
        help="Historical graph encoder layers; one query decoder follows",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-exogenous", action="store_true")
    parser.add_argument("--input-mode", choices=("FullExo", "HistExo", "NoExo"), default="FullExo")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--no-association", action="store_true",
                        help="Remove variable summaries, S and Top-K; plain graph and observation decoder")
    parser.add_argument("--revin", action="store_true", help="Historical masked mean/std RevIN")
    parser.add_argument("--revin-eps", type=float, default=1e-5)
    parser.add_argument("--memory-level", choices=("variable", "observation"), default="variable")
    parser.add_argument("--decoder-mode", choices=("associated", "observation"), default="associated",
                        help="observation: no graph-output pooling, decoder association bias or decoder Top-K mask")
    parser.add_argument("--no-observation-optimization", action="store_true",
                        help="Reproduce the unoptimized observation decoder execution for timing comparisons")
    parser.add_argument("--association-encoder", choices=("mlp_mean", "tcn"), default="mlp_mean")
    parser.add_argument("--tcn-layers", type=int, default=8)
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument("--no-variable-bias", action="store_true")
    parser.add_argument('--staged-time-gap', action='store_true', help='Two role-directed graph layers with concatenated edge time gaps')
    parser.add_argument('--edge-hidden-dim', type=int, default=8)
    parser.add_argument('--edge-chunk-size', type=int, default=64)
    parser.add_argument('--edge-score-mode', choices=('pair_mlp', 'dot_linear'), default='pair_mlp')
    parser.add_argument("--compare-exogenous", action="store_true",
                        help="Run all FullExo datasets first, then all NoExo datasets")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--small-model", action="store_true")
    parser.add_argument("--max-samples-per-split", type=int)
    parser.add_argument("--stream-logs", action="store_true")
    args = parser.parse_args()
    if args.staged_time_gap:
        args.no_association = args.no_variable_bias = True
        args.decoder_mode, args.layers = 'observation', 2
    if args.edge_hidden_dim < 1 or args.edge_chunk_size < 1:
        parser.error('Edge dimension and chunk size must be positive')
    if args.no_association:
        args.decoder_mode = 'observation'
    if args.decoder_mode == 'observation':
        args.memory_level = 'observation'
    if (
        args.layers < 1
        or args.epochs < 1
        or (args.batch_size is not None and args.batch_size < 1)
        or args.top_k < 1 or args.tcn_layers < 1 or args.tcn_kernel_size < 1
    ):
        parser.error("Layers, epochs, batch size and top-k must be positive")
    if args.max_samples_per_split is not None and args.max_samples_per_split < 1:
        parser.error("Sample limit must be positive")
    if not math.isfinite(args.revin_eps) or args.revin_eps <= 0:
        parser.error("RevIN eps must be finite and positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.compare_exogenous and args.no_exogenous:
        parser.error('--compare-exogenous cannot be combined with --no-exogenous')
    use_exogenous = not args.no_exogenous and args.input_mode != 'NoExo'
    future_x = use_exogenous and args.input_mode == 'FullExo'
    manifest = {
        "model": "JointGraphTransformer",
        "architecture_version": (('staged_time_gap_qkv_v2' if args.edge_score_mode == 'dot_linear' else 'staged_time_gap_v1') if args.staged_time_gap else
                                 'graph_only_observation_v1' if args.no_association else
                                 'tcn_s_only_fast_v1' if args.association_encoder == 'tcn'
                                 and args.no_variable_bias and args.decoder_mode == 'observation'
                                 and not args.no_observation_optimization else
                                 'selected_graph_v4' if args.decoder_mode == 'associated' else
                                 'selected_graph_v4_observation_decoder'),
        "memory_level": args.memory_level,
        "decoder_mode": args.decoder_mode,
        "decoder_association": args.decoder_mode == 'associated',
        "optimized_observation": args.decoder_mode == 'observation' and not args.no_observation_optimization,
        "decoder_layers": 1,
        "future_exogenous": None if args.compare_exogenous else future_x,
        "selection_top_k": None if args.no_association else args.top_k,
        "association_encoder": None if args.no_association else args.association_encoder,
        "use_association": not args.no_association,
        "staged_time_gap": args.staged_time_gap,
        "edge_score_mode": args.edge_score_mode if args.staged_time_gap else None,
        "use_variable_bias": not args.no_variable_bias,
        "run_order": [dict(input_mode=mode, dataset=ds)
                      for mode in (('FullExo', 'NoExo') if args.compare_exogenous else (args.input_mode,))
                      for ds in args.datasets],
        "execution_order": (['FullExo', 'NoExo'] if args.compare_exogenous else [args.input_mode]),
        "future_exogenous_by_mode": ({'FullExo': True, 'NoExo': False} if args.compare_exogenous else None),
        "revin": args.revin,
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "diagnostic": bool(
            args.small_model or args.max_samples_per_split or args.epochs < 30
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    input_modes = ('FullExo', 'NoExo') if args.compare_exogenous else (args.input_mode,)
    for input_mode in input_modes:
        use_exogenous = not args.no_exogenous and input_mode != 'NoExo'
        future_x = use_exogenous and input_mode == 'FullExo'
        for dataset in args.datasets:
            folder = (
                "processed/DIST.yaml" if dataset == "dist" else f"tpatch/{dataset}.yaml"
            )
            config = yaml.safe_load(
                (ROOT / "config/JointGraphTransformer" / folder).read_text()
            )
            config["global_config"][
                "exen_data_path" if dataset == "dist" else "tpatch_data_root"
            ] = str(
                args.dist_data.resolve() if dataset == "dist" else args.data_root.resolve()
            )
            dp = config["data_config"]["dataset_params"]
            dp.update(
                known_future_exogenous_var_ids='all' if future_x else [], use_exogenous=use_exogenous
            )
            processor = config["data_config"]["data_processor_params"]
            if dataset != "dist":
                processor["data_root"] = str(args.data_root.resolve())
            if args.max_samples_per_split is not None:
                processor[
                    "max_windows_per_split"
                    if dataset == "dist"
                    else "max_samples_per_split"
                ] = args.max_samples_per_split
            params = config["model_config"]["model_params"]
            params["n_layer"] = args.layers
            params.update(use_revin=args.revin, revin_eps=args.revin_eps, memory_level=args.memory_level,
                          selection_top_k=None if args.no_association else args.top_k, include_future_x=future_x, use_time_bias=False,
                          decoder_association=args.decoder_mode == 'associated',
                          optimize_observation=not args.no_observation_optimization,
                          association_encoder=args.association_encoder, tcn_layers=args.tcn_layers,
                          tcn_kernel_size=args.tcn_kernel_size, use_variable_bias=not args.no_variable_bias)
            if args.no_association:
                params['use_association'] = False
            if args.staged_time_gap:
                params.update(staged_time_gap=True, edge_hidden_dim=args.edge_hidden_dim,
                              edge_chunk_size=args.edge_chunk_size, time_embedding_type='transformer',
                              edge_score_mode=args.edge_score_mode)
            if args.small_model:
                params.update(hid_dim=8, node_dim=4, num_heads=2, dropout=0.0)
            config["train_config"]["random_seed"] = args.seed
            config["train_config"]["trainer_params"]["max_epoch_num"] = args.epochs
            if args.batch_size is not None:
                config["train_config"]["batch_size"] = args.batch_size
            run = (out / input_mode / dataset) if args.compare_exogenous else out / dataset
            run.mkdir(parents=True)
            path = run / "config.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            if args.plan_only:
                continue
            command = [
                sys.executable,
                "-u",
                "main.py",
                "--config_path",
                str(path),
                "--device",
                args.device,
                "--model_save_dir_path",
                str(run / "checkpoints"),
                "--result_save_dir_path",
                str(run / "results"),
            ]
            started = time.perf_counter()
            with (
                (run / "run.log").open("w") as log,
                subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                ) as process,
            ):
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if args.stream_logs:
                        print(line, end="", flush=True)
                code = process.wait()
            row = {
                "dataset": dataset,
                "input_mode": input_mode,
                "association_encoder": None if args.no_association else args.association_encoder,
                "use_association": not args.no_association,
                "staged_time_gap": args.staged_time_gap,
                "edge_score_mode": args.edge_score_mode if args.staged_time_gap else None,
                "use_variable_bias": not args.no_variable_bias,
                "seed": args.seed,
                "layers": args.layers,
                "revin": args.revin,
                "memory_level": args.memory_level,
                "decoder_mode": args.decoder_mode,
                "optimized_observation": args.decoder_mode == 'observation' and not args.no_observation_optimization,
                "selection_top_k": None if args.no_association else args.top_k,
                "future_exogenous": future_x,
                "exit_code": code,
                "wall_seconds": time.perf_counter() - started,
            }
            if code == 0:
                metrics = json.loads((run / "results/metrics.json").read_text())
                row.update(
                    mse=metrics["test"]["mse"],
                    mae=metrics["test"]["mae"],
                    parameters=metrics.get("parameter_count"),
                    epochs=len(metrics["training_history"]),
                )
            annotate_run(row,run / "run.log")
            rows.append(row)
            (out / "summary.json").write_text(json.dumps(rows, indent=2))
            print(json.dumps(row), flush=True)
    if rows:
        with (out / "summary.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "dataset",
                    "input_mode",
                    "association_encoder",
                    "use_association",
                    "staged_time_gap",
                    "edge_score_mode",
                    "use_variable_bias",
                    "seed",
                    "layers",
                    "revin",
                    "memory_level",
                    "decoder_mode",
                    "optimized_observation",
                    "selection_top_k",
                    "future_exogenous",
                    "exit_code",
                    "wall_seconds",
                    "mse",
                    "mae",
                    "parameters",
                    "epochs", "status", "failure_kind", "oom", "log_path",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
    return queue_exit_code(rows)


if __name__ == "__main__":
    raise SystemExit(main())

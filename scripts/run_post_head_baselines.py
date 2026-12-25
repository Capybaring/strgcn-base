#!/usr/bin/env python3
"""Native FullExo DAG and five baselines with future-only residual attention."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_regular_shared_query import build_config as regular_config
from scripts.run_shared_query_backbones import (
    NATIVE_NAMES, REGULAR_MODELS, build_config as raw_config, main, read_config,
)


def build_config(args, model, dataset, seed):
    if model in REGULAR_MODELS:
        config = regular_config(args, model, dataset, seed)
        native = config['model_config']['model_params']['backbone_params']
        native.update(patch_len=None, future_fusion=False)
        config['model_config'].update(model_name=model, model_params=native)
    else:
        config = raw_config(args, model, dataset, seed)
        name = NATIVE_NAMES[model]
        native_data = read_config(name, dataset)['data_config']
        config['data_config']['dataset_name'] = native_data['dataset_name']
        config['data_config']['dataset_params'].update(
            patch_size=native_data['dataset_params']['patch_size'],
            backbone_history='yx', include_future_x=False,
        )
        previous_parameters = config['model_config']['model_params']
        native = dict(previous_parameters['backbone_params'], fusion_mode='none')
        if model == 'mtan':
            native['kl_weight'] = previous_parameters['kl_weight']
        config['model_config'].update(model_name=name, model_params=native)

    if model != 'DAG':
        config['model_config']['post_head_exogenous'] = dict(
            attention_dim=8 if args.small_model else 32,
            chunk_size=args.chunk_size, score_budget=args.score_budget,
        )
    config['train_config'].pop('shared_query_head_seed')
    return config


if __name__ == '__main__':
    raise SystemExit(main(post_head=True, config_builder=build_config))

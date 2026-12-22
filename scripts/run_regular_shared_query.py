#!/usr/bin/env python3
"""Three regular backbones, shared queries, four datasets, five seeds, FullExo."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_shared_query_backbones import build_config as raw_config, main as run


def build_config(args,model,dataset,seed):
    config=raw_config(args,'temporal_triple',dataset,seed)
    dc=config['data_config']
    dc['dataset_name']='SharedQueryRegularDataset'
    dc['dataset_params'].update(seq_len=args.seq_len,interpolation='linear',cache_grid=True,
        grid_cache_dir=str(args.grid_cache_dir.resolve()))
    params=config['model_config']['model_params']
    for key in ('within_aggregation','fusion_aggregation','query_aggregation','checkpoint_aggregation'):
        params.pop(key,None)
    native=dict(d_model=8,d_ff=16,n_heads=2,e_layers=1,dropout=0.) if args.small_model else dict(d_model=64,d_ff=128,n_heads=4,e_layers=2,dropout=.1)
    params.update(method=model,backbone_params=native)
    config['model_config']['model_name']='RegularBackboneQueryForecast'
    return config


if __name__=='__main__':
    raise SystemExit(run(regular=True,config_builder=build_config))

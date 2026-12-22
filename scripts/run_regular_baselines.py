#!/usr/bin/env python3
"""Run regular-grid baselines using an existing dataset/split configuration."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.experiment_failures import annotate_run, queue_exit_code


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True, help='Existing query-fusion or processed YAML')
    p.add_argument('--output', type=Path, required=True, help='New directory; existing paths are refused')
    p.add_argument('--models', nargs='+', choices=['DAG','CrossLinear','XLinears'], default=['DAG','CrossLinear','XLinears'])
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--batch-size', type=int, help='Only override batch size when explicitly supplied')
    p.add_argument('--epochs', type=int, help='Otherwise retain source config epochs')
    p.add_argument('--seq-len', type=int, help='Override protocol grid; medical hourly, DIST every 15 seconds, GHL every second')
    p.add_argument('--interpolation', choices=['locf','linear'], default=None,
                   help='Regular-grid input filling: causal LOCF or window-local linear interpolation')
    p.add_argument('--grid-cache', action=argparse.BooleanOptionalAction, default=True,
                   help='Precompute all splits before training and reuse shared disk archives')
    p.add_argument('--grid-cache-dir', type=Path, help='Shared preprocessing cache directory')
    p.add_argument('--mode', choices=['FullExo','HistExo','NoExo'], default='FullExo')
    p.add_argument('--native-history-only', action='store_true', help='Disable future MLP for CrossLinear/XLinears; requires HistExo or NoExo')
    p.add_argument('--data', type=Path, help='Override processed NPZ')
    p.add_argument('--data-root', type=Path, help='Override t-Patch record root')
    p.add_argument('--max-samples-per-split', type=int, help='Diagnostic window limit')
    p.add_argument('--small-model', action='store_true', help='Diagnostic dimensions only; batch size unchanged')
    p.add_argument('--plan-only', action='store_true')
    return p


def default_seq_len(config):
    d = config['data_config']['data_processor_params']
    if config['data_config']['data_processor_name'] == 'TPatchRecordProcessor':
        if d.get('dataset') in ('physionet', 'mimic'):
            return int(d.get('history_hours', 12 if d['dataset'] == 'mimic' else 24))
    else:
        name = Path(config['global_config'].get('exen_data_path', '')).stem.upper()
        if name in ('DIST', 'GHL'):
            from utils.parse_duration_to_seconds import parse_duration_to_seconds
            return int(parse_duration_to_seconds(d['history_len']) / (15 if name=='DIST' else 1))
    return 96


def main(argv=None):
    p = parser(); a = p.parse_args(argv)
    source = yaml.safe_load(a.config.read_text())
    sys.path.insert(0, str(ROOT))
    if a.seq_len is None:
        a.seq_len = default_seq_len(source)
    if a.interpolation is None:
        d = source['data_config']['data_processor_params']
        name = Path(source['global_config'].get('exen_data_path', '')).stem.upper()
        a.interpolation = 'linear' if d.get('dataset') in ('mimic','physionet') or name in ('DIST','GHL') else 'locf'
    if a.seq_len < 2 or any(v is not None and v < 1 for v in (a.batch_size,a.epochs,a.max_samples_per_split)):
        p.error('Dimensions, epochs, limits and batch size must be positive; seq-len >= 2')
    if a.native_history_only and a.mode == 'FullExo':
        p.error('--native-history-only requires --mode HistExo or NoExo')
    dc = source['data_config']
    if dc['data_processor_name'] not in ('ExEnProcessedProcessor','TPatchRecordProcessor'):
        p.error('Supported processors: ExEnProcessedProcessor and TPatchRecordProcessor')
    record = dc['data_processor_name'] == 'TPatchRecordProcessor'
    out = a.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    rows = []
    for name in dict.fromkeys(a.models):
        c = copy.deepcopy(source)
        g, d, t = c['global_config'], c['data_config'], c['train_config']
        if a.data: g['exen_data_path'] = str(a.data.resolve())
        if a.data_root: g['tpatch_data_root'] = str(a.data_root.resolve())
        if a.max_samples_per_split:
            d['data_processor_params']['max_samples_per_split' if record else 'max_windows_per_split'] = a.max_samples_per_split
        known = d.get('dataset_params',{}).get('known_future_exogenous_var_ids','all')
        d['dataset_name'] = 'RegularGridDataset'
        d['dataset_params'] = dict(seq_len=a.seq_len, interpolation=a.interpolation, cache_grid=a.grid_cache, use_exogenous=a.mode != 'NoExo',
                                  known_future_exogenous_var_ids=known if a.mode == 'FullExo' else [])
        if a.grid_cache_dir is not None:
            d['dataset_params']['grid_cache_dir'] = str(a.grid_cache_dir.resolve())
        d['dataloader_params'].update(drop_last=False)
        c['model_config'] = dict(model_name=name,model_params=dict(future_fusion=not a.native_history_only))
        if a.seq_len < 16:
            # Keep two or more history patches for short hourly grids.
            c['model_config']['model_params']['patch_len'] = max(1, a.seq_len // 2)
        if a.small_model:
            c['model_config']['model_params'].update(d_model=8,d_ff=16,n_heads=2,e_layers=1,
                                                    patch_len=min(4,a.seq_len),dropout=0.)
        t.update(random_seed=a.seed,device=a.device,trainer_name='TPatchForecastTrainer',
                 metrics=['mse','mae','rmse'],load_checkpoint=False)
        if a.batch_size is not None: t['batch_size'] = a.batch_size
        t['trainer_params'] = dict(max_epoch_num=a.epochs or t['trainer_params']['max_epoch_num'],
            enable_early_stop=True,early_stop_patience=t['trainer_params'].get('early_stop_patience',5),
            eval_metric_key='mse',eval_metric_min_is_best=True,enable_autocast=False,do_inverse_scaling=False)
        run = out/name; run.mkdir()
        cfg = run/'config.yaml'; cfg.write_text(yaml.safe_dump(c,sort_keys=False))
        cmd = [sys.executable,'-u','main.py','--config_path',str(cfg),
               '--model_save_dir_path',str(run/'checkpoints'),'--result_save_dir_path',str(run/'results'),
               '--device',a.device]
        row = dict(model=name,batch_size=t['batch_size'],command=cmd)
        if not a.plan_only:
            with (run/'run.log').open('w') as log:
                done = subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            row['exit_code'] = done.returncode
            print(f'{name}: exit={done.returncode}, log={run / "run.log"}',flush=True)
        if not a.plan_only:annotate_run(row,run/'run.log')
        rows.append(row)
    manifest = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        source_config=source,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        dirty=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
        diagnostic=bool(a.small_model or a.max_samples_per_split or
                        (a.epochs is not None and a.epochs < source['train_config']['trainer_params']['max_epoch_num'])),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),runs=rows)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    return queue_exit_code(rows)


if __name__ == '__main__':
    raise SystemExit(main())

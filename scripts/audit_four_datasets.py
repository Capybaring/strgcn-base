#!/usr/bin/env python3
"""Count real valid observations across the exact forecasting task windows."""
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_processors import TPatchRecordProcessor, ExEnProcessedProcessor
from scripts.run_four_datasets import DATASETS, source_config


def audit(packet_dict):
    p = packet_dict['train_data']; n = len(p['names'])
    counts = np.zeros((2,n), dtype=np.int64)
    zeros = np.zeros_like(counts)
    timestamps = np.zeros(2, dtype=np.int64)
    nwin = 0
    split_counts = {}
    for split in ('train','valid','test'):
        p = packet_dict[f'{split}_data']
        split_counts[split] = len(p['windows'])
        for w in p['windows']:
            if p.get('kind') == 'tpatch_records':
                r,a,h,b,_ = w; _,t,x,m = p['records'][r]
            else:
                a,h,b,_ = w; t,x,m = p['time'],p['values'],p['mask']
            for j,(a0,b0) in enumerate(((a,h),(h,b))):
                block = m[a0:b0]
                counts[j] += block.sum(axis=0)
                zeros[j] += (block & (x[a0:b0] == 0)).sum(axis=0)
                timestamps[j] += len(np.unique(t[a0:b0][block.any(axis=1)]))
            nwin += 1
    y,x = p['target_ids'],p['exogenous_ids']
    def totals(ids):
        a = counts[:,ids].sum(axis=1)
        return dict(history_total=int(a[0]),future_total=int(a[1]),
                    history_per_window=float(a[0]/nwin),future_per_window=float(a[1]/nwin),
                    history_per_variable_per_window=float(a[0]/nwin/len(ids)),
                    future_per_variable_per_window=float(a[1]/nwin/len(ids)))
    return dict(windows=split_counts,total_windows=nwin,variables=p['names'],
                target_ids=y,exogenous_ids=x,target_names=[p['names'][i] for i in y],
                exogenous_names=[p['names'][i] for i in x],
                history=p.get('history_native',p.get('history_seconds')),
                forecast=(p['duration_native']-p['history_native'] if p.get('kind')=='tpatch_records' else p['duration_seconds']-p['history_seconds']),
                time_unit=p.get('time_unit','seconds'),
                all=totals(y+x),endogenous=totals(y),exogenous=totals(x),
                actual_observed_timestamps_per_window=(timestamps/nwin).tolist(),
                observed_zero_count_by_window_part=zeros.sum(axis=1).tolist(),
                per_variable=[dict(index=i,name=name,role='target' if i in y else 'exogenous',
                                   history_mean=float(counts[0,i]/nwin),future_mean=float(counts[1,i]/nwin),
                                   history_total=int(counts[0,i]),future_total=int(counts[1,i]),
                                   zero_count=int(zeros[:,i].sum())) for i,name in enumerate(p['names'])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/tpatch-data')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--dist-data', type=Path, default=ROOT/'data/processed/DIST.npz')
    parser.add_argument('--ghl-data', type=Path, default=ROOT/'data/processed/GHL.npz')
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result = dict(definition='original valid masked observations per forecasting window and per variable, including observed zero; no interpolation, static copies not counted as original observations',datasets={})
    for name in a.datasets:
        g={}
        if name in ('physionet','mimic'):
            proc=TPatchRecordProcessor(g,name,data_root=a.data_root,split_seed=42)
        else:
            g['exen_data_path']=str(a.dist_data if name=='dist' else a.ghl_data)
            params=yaml.safe_load(source_config('TPatchQueryFusion',name).read_text())['data_config']['data_processor_params']
            proc=ExEnProcessedProcessor(g,**params)
        data = proc.process()
        item = audit(data)
        if isinstance(proc, ExEnProcessedProcessor):
            item['split_blocks'] = proc.split_blocks
        result['datasets'][name] = item
        print(name, 'windows',item['windows'],'all',item['all'],'Y',item['endogenous'],'X',item['exogenous'], 'zeros',item['observed_zero_count_by_window_part'], flush=True)
        del data,proc;gc.collect()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__': main()

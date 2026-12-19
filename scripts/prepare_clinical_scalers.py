#!/usr/bin/env python3
"""Preserve the original clinical seen-record normalization in portable files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_processors import TPatchRecordProcessor
from utils.scaler import TPatchInputScaler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--tpatch-data-root',required=True,type=Path)
    args=parser.parse_args()
    for name in ('physionet','mimic'):
        dest=args.data_root/name/'clinical_seen_scaler.npz'
        if dest.exists():
            print(f'Already exists: {dest}');continue
        if not (dest.parent/'metadata.npz').is_file():raise FileNotFoundError(dest.parent/'metadata.npz')
        global_args={}
        packets=TPatchRecordProcessor(global_args,name,data_root=args.tpatch_data_root,split_seed=42).process()
        scale=TPatchInputScaler();scale.fit(packets['seen_data'])
        # Direct numerical equality with the original scaler's output.
        with dest.open('xb') as f:
            np.savez(f,minimum=scale.minimum,ranges=scale.ranges,
                     unseen_variable_ids=scale.unseen_variable_ids)
        provenance=dict(dataset=name,split_seed=42,fit='original source seen records: train plus validation; no test',
                        seen_records=len(packets['seen_data']['records']),test_records=len(packets['test_data']['records']),
                        implementation='TPatchRecordProcessor + TPatchInputScaler',sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        dest.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')
        print(dest,flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Convert the normal GHL CSV to the DIST time/values/mask/names NPZ schema."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ['RT_level', 'RT_temperature.T', 'HT_temperature.T', 'HT_level',
           'C_level', 'C_temperature.T']
EXOGENOUS = ['inj_valve_act', 'heater_act', 'out_valve_act', 'inv_valve_act',
             'dir_valve_act']
NAMES = TARGETS + EXOGENOUS


def prepare(source, output):
    source, output = Path(source), Path(output)
    manifest_path = output.with_suffix('.manifest.json')
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f'Refusing to overwrite {output} or {manifest_path}')
    if output.suffix != '.npz':
        raise ValueError('Output must end in .npz')
    frame = pd.read_csv(source, usecols=['Time', *NAMES], float_precision='round_trip')
    original_rows = len(frame)
    raw_time = frame['Time'].to_numpy(dtype=np.float64)
    if not len(raw_time) or not np.isfinite(raw_time).all() or (np.diff(raw_time) < 0).any():
        raise ValueError('Expected finite non-decreasing source time')
    # Keep original fractional timestamps; a matrix cell can store one observation.
    # Match DIST: retain the last source observation for each duplicate timestamp.
    frame = frame.drop_duplicates('Time', keep='last')
    t = frame['Time'].to_numpy(dtype=np.float64)
    values = frame[NAMES].to_numpy(dtype=np.float32)
    mask = np.isfinite(values)
    values = np.where(mask, values, 0).astype(np.float32, copy=False)
    if len(t) < 2 or not (np.diff(t) > 0).all():
        raise ValueError('Expected strictly increasing archive timestamps')
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else None
    np.savez_compressed(output, time=t, values=values, mask=mask, names=np.asarray(NAMES),
                        duplicate_rows=np.int64(original_rows-len(t)))
    with np.load(output, allow_pickle=False) as z:
        for k, v in [('time', t), ('values', values), ('mask', mask), ('names', np.asarray(NAMES))]:
            np.testing.assert_array_equal(z[k], v)
    manifest = dict(source=str(source), source_sha256=sha, archive=str(output),
                    raw_rows=original_rows, unique_timestamps=len(t),
                    duplicate_rows_merged=original_rows-len(t),
                    fractional_unique_timestamps=int(np.sum(t != np.floor(t))),
                    range_seconds=[float(t[0]), float(t[-1])], shape=list(values.shape),
                    variables=NAMES, targets=TARGETS, exogenous=EXOGENOUS,
                    observed_by_variable=mask.sum(axis=0).tolist(),
                    observed_zero_by_variable=(mask & (values == 0)).sum(axis=0).tolist(),
                    sampling='original synchronous non-equidistant timestamps; no artificial deletion',
                    duplicate_policy='last source row at each time',
                    interpolation='none', normalization='none; fit training-window scaler at runtime',
                    excluded=['boundary.m_flow_in', 'RT_level_ini', 'Relaxing.active', 'limiter.y', 'limiter1.y', 'dT_rand', 'dt_rand', 'dL_rand'])
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('data/processed/GHL.npz'))
    a = p.parse_args()
    prepare(a.source, a.output)

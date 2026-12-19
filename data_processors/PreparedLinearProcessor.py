"""Load frozen offline arrays; do not split, drop, or interpolate again."""
from pathlib import Path
import json
import numpy as np


class PreparedLinearProcessor:
    def __init__(self, global_args, data_root, dataset, max_samples_per_split=None, **kwargs):
        self.g = global_args
        self.root = Path(data_root)/dataset
        self.dataset = dataset
        self.limit = max_samples_per_split
        if self.limit is not None and (type(self.limit) is not int or self.limit < 1):
            raise ValueError('max_samples_per_split must be positive')

    def process(self):
        with (self.root/'manifest.json').open() as f:
            manifest = json.load(f)
        if manifest['dataset'] != self.dataset:
            raise ValueError('Prepared dataset identity mismatch')
        with np.load(self.root/'metadata.npz', allow_pickle=False) as z:
            meta = {key: z[key] for key in z.files}
        if self.dataset in ('mimic','physionet'):
            file = self.root/'clinical_seen_scaler.npz'
            if not file.is_file():
                raise FileNotFoundError(f'{file}: run scripts/prepare_clinical_scalers.py first')
            with np.load(file, allow_pickle=False) as z:
                meta.update(clinical_minimum=z['minimum'], clinical_ranges=z['ranges'])
        self.g.update(dataset_name=self.dataset, prepared_linear_manifest=manifest,
                      exen_variable_names=meta['names'].tolist(), exen_zero_as_missing=False)
        result, summary = {}, {}
        for split in ('train','valid','test'):
            with np.load(self.root/f'{split}.npz', allow_pickle=False) as z:
                arrays = {key: z[key] for key in z.files}
            total = len(arrays['sample_start'])
            n = min(total, self.limit) if self.limit is not None else total
            if n < 1 or len(arrays['target_offsets']) != total+1:
                raise ValueError('Invalid prepared window offsets')
            if np.any(np.diff(meta['future_grid']) <= 0):
                raise ValueError('Prepared forecast grid must be increasing')
            result[split+'_data'] = dict(kind='prepared_linear', arrays=arrays, meta=meta,
                names=meta['names'].tolist(), target_ids=meta['target_ids'].tolist(),
                exogenous_ids=meta['exogenous_ids'].tolist(), baseline_ids=meta['static_ids'].tolist(),
                history_seconds=manifest['history'], duration_seconds=manifest['history']+manifest['forecast'],
                native_unit=manifest['time_unit'], dataset=self.dataset,
                windows=[(0,0,0,float(t)) for t in arrays['sample_start'][:n]], manifest=manifest)
            summary[split] = dict(windows=n, available_windows=total, frozen_file=str(self.root/f'{split}.npz'),
                                  split_blocks=manifest.get('split_blocks',1), selected_blocks=manifest.get('selected_blocks'))
        result['seen_data'] = result['train_data']
        self.g['exen_processed_summary'] = summary
        return result

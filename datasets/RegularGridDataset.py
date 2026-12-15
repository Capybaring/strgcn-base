"""Regularize each existing window independently; keep original Y queries as labels."""
import math
import hashlib
import torch
from .TPatchRecordDataset import TPatchRecordDataset


def previous_value(time, value, grid):
    """Causal LOCF, mean for ties, zero before the first observation."""
    keep = torch.isfinite(time) & torch.isfinite(value)
    time, value = time[keep], value[keep]
    if not len(time):
        return value.new_zeros(grid.shape)
    order = time.argsort(stable=True)
    time, value = time[order], value[order]
    unique, inverse, counts = torch.unique_consecutive(time, return_inverse=True, return_counts=True)
    value = torch.zeros(len(unique), dtype=value.dtype).scatter_add_(0, inverse, value) / counts
    index = torch.searchsorted(unique.contiguous(), grid.contiguous(), right=True) - 1
    return torch.where(index >= 0, value[index.clamp_min(0)], 0)


def linear_value(time, value, grid):
    """Linear interpolation inside selected observations; endpoint hold outside.

    Only the caller's available observations are used. Duplicate times are
    averaged; empty columns become zero and singleton columns remain constant.
    """
    keep = torch.isfinite(time) & torch.isfinite(value)
    time, value = time[keep], value[keep]
    if not len(time):
        return value.new_zeros(grid.shape)
    order = time.argsort(stable=True)
    time, value = time[order], value[order]
    unique, inverse, counts = torch.unique_consecutive(time, return_inverse=True, return_counts=True)
    value = torch.zeros(len(unique), dtype=value.dtype).scatter_add_(0, inverse, value) / counts
    if len(unique) == 1:
        return value[0].expand_as(grid)
    query = grid.clamp(unique[0], unique[-1])
    right = torch.searchsorted(unique.contiguous(), query.contiguous()).clamp(1, len(unique)-1)
    left = right-1
    weight = ((query-unique[left])/(unique[right]-unique[left])).to(value.dtype)
    return value[left]*(1-weight)+value[right]*weight


class RegularGridDataset(TPatchRecordDataset):
    def __init__(self, *args, seq_len=96, interpolation="locf", cache_grid=True, grid_cache_dir=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(seq_len, int) or seq_len < 2:
            raise ValueError('seq_len must be an integer >= 2')
        if interpolation not in ("locf", "linear"):
            raise ValueError("interpolation must be locf or linear")
        if not isinstance(cache_grid, bool):
            raise ValueError('cache_grid must be true or false')
        self.cache_grid = cache_grid
        self._grid_cache = {}
        self.grid_cache_dir = grid_cache_dir
        self.interpolation = interpolation
        self.interpolate = linear_value if interpolation == "linear" else previous_value
        p = self.packet
        self.is_record = p.get('kind') == 'tpatch_records'
        self.history = p['history_native'] if self.is_record else p['history_seconds']
        self.duration = p['duration_native'] if self.is_record else p['duration_seconds']
        self.scale = p['time_scale'] if self.is_record else self.duration
        self.seq_len = seq_len
        self.pred_len = math.ceil((self.duration-self.history)/(self.history/seq_len))+1
        self.targets = list(p['target_ids'])
        self.exo = sorted(self.exogenous_var_ids) if self.use_exogenous else []
        self.global_args['regular_grid'] = dict(target_ids=self.targets, exogenous_ids=self.exo,
            seq_len=seq_len, pred_len=self.pred_len, history_native=self.history,
            duration_native=self.duration, step_native=self.history/seq_len,
            interpolation=interpolation,
            history_fill=('linear over historical observations only; duplicate mean; endpoint hold; empty zero'
                          if interpolation == 'linear' else 'causal LOCF; duplicate mean; zero before first observation'),
            future_fill=('linear over historical and declared known future X only; endpoint hold; empty zero'
                         if interpolation == 'linear' else 'declared known X only, causal LOCF with historical fallback'),
            known_future_exogenous_var_ids=sorted(self.known_future_exogenous_var_ids),
            future_availability='declared known forecast trajectory available at forecast origin',
            output_alignment='linear interpolation to original observed Y queries; no imputed labels',
            prediction_interpolation='linear',
            metric_alignment='interpolate predictions to original future Y timestamps before train/valid/test loss; original labels and masks only',
            cache_grid=cache_grid, grid_cache_scope='precomputed CPU grids and alignment; shared content-addressed disk archives')

    def __getitem__(self, index):
        if self.is_record:
            sample = super().__getitem__(index)
            start = self.packet['windows'][index][4]
            origin = start/self.scale if self.packet['preserve_record_time'] else 0.
        else:
            from baseline.dag_irregular.dataset import DAGProcessedDataset
            sample = DAGProcessedDataset.__getitem__(self, index)
            origin = 0.
        return sample, origin

    def clear_grid_cache(self):
        self._grid_cache.clear()

    def _grid_settings(self):
        return (self.seq_len, self.pred_len, self.history, self.duration, self.scale,
                self.interpolation, self.is_record, tuple(self.targets), tuple(self.exo),
                tuple(sorted(self.exogenous_var_ids)),
                tuple(sorted(self.known_future_exogenous_var_ids)), self.use_exogenous)

    def prepare_grid_cache(self):
        if not self.cache_grid:
            return dict(status='disabled')
        from pathlib import Path
        from utils.regular_grid_cache import prepare_archive
        directory = self.grid_cache_dir or Path(__file__).resolve().parents[1]/'cache'/'regular_grid_v2'
        return prepare_archive(self, directory)

    def _alignment(self, position, ids, selected):
        selected = selected.bool() & torch.isin(ids, ids.new_tensor(self.targets))
        pos = torch.where(selected, position, 0.)
        if (~torch.isfinite(pos) | (pos < -1e-5) | (pos > self.pred_len-1+1e-5)).any():
            raise ValueError('Y queries outside regular forecast grid')
        pos = pos.clamp(0, self.pred_len-1)
        left = pos.floor().long()
        right = (left+1).clamp_max(self.pred_len-1)
        lookup = ids.new_full((len(self.packet['names']),), -1)
        lookup[self.targets] = torch.arange(len(self.targets))
        columns = lookup[ids].clamp_min(0)
        return (left*len(self.targets)+columns, right*len(self.targets)+columns,
                pos-left, selected)

    def _grid_key(self, sample, origin):
        # Hash current sample content instead of its index: callers can mutate
        # archive/scaler values or reorder samples without receiving stale grids.
        digest = hashlib.blake2b(digest_size=32)
        digest.update(sample.detach().contiguous().numpy().tobytes())
        digest.update(repr((tuple(sample.shape), str(sample.dtype), origin,
                            self._grid_settings())).encode())
        return digest.digest()

    def long_collate_fn(self, batch):
        samples, origins = zip(*batch)
        out = super().long_collate_fn(list(samples))
        step = self.history/self.seq_len/self.scale
        hg = torch.arange(self.seq_len, dtype=torch.float64)*step
        fg = self.history/self.scale + torch.arange(self.pred_len, dtype=torch.float64)*step
        hs, fs, positions = [], [], []
        alignments = []
        for b, origin in enumerate(origins):
            key = self._grid_key(samples[b], origin) if self.cache_grid else None
            cached = self._grid_cache.get(key) if key is not None else None
            if cached is not None:
                history, future_grid, position, *alignment = cached
                alignments.append(tuple(alignment))
                hs.append(history)
                fs.append(future_grid)
                positions.append(torch.nn.functional.pad(position,
                    (0, out['batch_value'].shape[1]-len(position))))
                continue
            # Use original sample times, preserving processed float64 precision.
            time = samples[b][:, 0].double()-origin
            n = len(time)
            value, ids = out['batch_value'][b,:n], out['batch_var_idx'][b,:n]
            role, pad = out['batch_node_type'][b,:n], out['batch_pad_mask'][b,:n].bool()
            hist = pad & (time >= 0) & (time < self.history/self.scale) & ((role == 0) | (role == 1))
            columns = []
            for vid in self.targets+self.exo:
                take = hist & (ids == vid)
                columns.append(self.interpolate(time[take], value[take], hg))
            future = []
            for vid in self.exo:
                take = pad & (ids == vid) & ((hist & (role == 0)) | ((role == 2) &
                    (time >= self.history/self.scale) &
                    ((time <= self.duration/self.scale) if self.is_record else (time < self.duration/self.scale))))
                future.append(self.interpolate(time[take], value[take], fg))
            hs.append(torch.stack(columns, -1))
            fs.append(torch.stack(future, -1) if future else value.new_zeros(self.pred_len, 0))
            position = (time-self.history/self.scale)/step
            positions.append(torch.nn.functional.pad(position,
                (0, out['batch_value'].shape[1]-n)))
            alignment = self._alignment(position, ids,
                out['batch_pred_mask'][b, :n].bool() & pad)
            alignments.append(alignment)
            if key is not None:
                self._grid_cache[key] = (hs[-1], fs[-1], position, *alignment)
        out.update(batch_backbone_regular_history=torch.stack(hs),
                   batch_backbone_regular_future=torch.stack(fs),
                   batch_backbone_regular_position=torch.stack(positions))
        for j, name in enumerate(('left_index', 'right_index', 'weight', 'mask')):
            out['batch_backbone_regular_'+name] = torch.stack([
                torch.nn.functional.pad(a[j], (0, out['batch_value'].shape[1]-len(a[j])))
                for a in alignments])
        return out

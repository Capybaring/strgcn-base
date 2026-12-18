"""Read time/values/mask/names archives into chronological physical-time windows."""
from itertools import chain
from pathlib import Path
import numpy as np
from utils.parse_duration_to_seconds import parse_duration_to_seconds


class ExEnProcessedProcessor:
    def __init__(self, global_args, history_len, forecast_len, target_names,
                 split_ratios=(.6, .2, .2), max_windows_per_split=None,
                 zero_as_missing=False, split_blocks=1, selected_blocks=None, **kwargs):
        self.global_args = global_args
        self.path = Path(global_args['exen_data_path'])
        self.history = parse_duration_to_seconds(history_len)
        self.forecast = parse_duration_to_seconds(forecast_len)
        self.targets = list(target_names)
        self.ratios = np.asarray(split_ratios, dtype=float)
        self.limit = max_windows_per_split
        if type(split_blocks) is not int or split_blocks < 1:
            raise ValueError('split_blocks must be a positive integer')
        self.split_blocks = split_blocks
        if selected_blocks is not None:
            if (not isinstance(selected_blocks, (list, tuple)) or not selected_blocks
                    or any(type(i) is not int or i < 0 or i >= split_blocks for i in selected_blocks)
                    or len(set(selected_blocks)) != len(selected_blocks)):
                raise ValueError('selected_blocks must contain unique zero-based block IDs')
            selected_blocks = sorted(selected_blocks)
        self.selected_blocks = selected_blocks
        if not isinstance(zero_as_missing, bool):
            raise ValueError("zero_as_missing must be boolean")
        self.zero_as_missing = zero_as_missing
        if (not np.isfinite([self.history, self.forecast]).all()
                or min(self.history, self.forecast) <= 0):
            raise ValueError('History and forecast durations must be positive and finite')
        if self.ratios.shape != (3,) or (self.ratios <= 0).any() or not np.isclose(self.ratios.sum(), 1):
            raise ValueError('split_ratios must be three positive fractions summing to one')
        if self.limit is not None and (not isinstance(self.limit, int) or self.limit < 1):
            raise ValueError('max_windows_per_split must be a positive integer')

    def _candidate_ranges(self, count):
        """Divide the full time axis before filtering empty observations."""
        ranges = [[], [], []]
        if count < self.split_blocks:
            raise ValueError('Fewer complete windows than split_blocks')
        for block in (range(self.split_blocks) if self.selected_blocks is None else self.selected_blocks):
            lo = block * count // self.split_blocks
            hi = (block + 1) * count // self.split_blocks
            length = hi - lo
            cuts = [lo, lo + int(length * self.ratios[0]),
                    lo + int(length * self.ratios[:2].sum()), hi]
            for group, start, stop in zip(ranges, cuts, cuts[1:]):
                if start == stop and self.split_blocks > 1:
                    raise ValueError('Too few windows per block for split_ratios')
                group.append(range(start, stop))
        return ranges

    def process(self):
        if not self.path.exists():
            raise FileNotFoundError(f'{self.path}: put the supplied processed folder under data/processed/')
        with np.load(self.path, allow_pickle=False) as z:
            t = np.asarray(z['time'], dtype=np.float64)
            x = np.asarray(z['values'], dtype=np.float32)
            original_mask = np.asarray(z['mask'])
            names = z['names'].tolist()
        if (t.ndim != 1 or len(t) < 2 or x.ndim != 2 or x.shape != original_mask.shape
                or len(t) != len(x) or len(names) != x.shape[1] or len(set(names)) != len(names)):
            raise ValueError('Invalid time/values/mask/names shapes or duplicate variable names')
        if not np.isfinite(t).all() or not (np.diff(t) > 0).all():
            raise ValueError('time must be finite and strictly increasing')
        if not np.isin(original_mask, [0, 1]).all():
            raise ValueError('mask must contain only 0/1')
        # Missingness follows the explicit mask; observed zeros are real values.
        mask = original_mask.astype(bool) & np.isfinite(x)
        if self.zero_as_missing:  # explicit opt-in for legacy experiments only
            mask &= x != 0
        if not self.targets or len(set(self.targets)) != len(self.targets) or not set(self.targets) < set(names):
            raise ValueError('target_names must select some, but not all, archive variables')
        target_ids = [names.index(n) for n in self.targets]
        exo_ids = [i for i in range(len(names)) if i not in target_ids]
        duration = self.history + self.forecast
        origin = float(t[0])
        # Conservative coverage: never infer coverage beyond the last observed timestamp.
        count = int(np.floor((t[-1] - origin) / duration))
        ranges = self._candidate_ranges(count)
        result, summary = {}, {}
        for s, split in enumerate(('train', 'valid', 'test')):
            windows = []
            for index in chain.from_iterable(ranges[s]):
                start = origin + index * duration
                a, h, b = np.searchsorted(t, [start, start + self.history, start + duration])
                if h == a or b == h or not mask[a:h].any() or not mask[h:b, target_ids].any():
                    continue
                windows.append((int(a), int(h), int(b), float(start)))
                if self.limit is not None and len(windows) >= self.limit:
                    break
            if not windows:
                raise ValueError(f'No usable {split} windows; shorten durations or provide more data')
            result[f'{split}_data'] = dict(time=t, values=x, mask=mask, names=names,
                windows=windows, history_seconds=self.history, duration_seconds=duration,
                target_ids=target_ids, exogenous_ids=exo_ids)
            summary[split] = dict(windows=len(windows), candidate_windows=sum(map(len, ranges[s])),
                first_start=windows[0][3], last_end=windows[-1][3]+duration)
            if self.split_blocks > 1:
                summary[split].update(split_blocks=self.split_blocks, split_ratios=self.ratios.tolist(),
                    candidate_intervals_seconds=[[origin + r.start * duration, origin + r.stop * duration]
                                                 for r in ranges[s]])
            if self.selected_blocks is not None:
                summary[split]['selected_blocks'] = self.selected_blocks
        self.global_args.update(dataset_name=self.path.stem, exen_variable_names=names,
            exen_processed_summary=summary, exen_zero_as_missing=self.zero_as_missing)
        result['seen_data'] = result['train_data']
        return result

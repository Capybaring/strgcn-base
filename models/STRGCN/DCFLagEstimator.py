"""Classical, non-trainable DCF peak lags from historical scalar observations.

Axes are receiver Y variables by source X variables. Positive lag means X leads
Y: delta = time_Y - time_X. Each sample gets ONE matrix at the forecast origin.
There is no interpolation, hidden-feature pair MLP, GRU or per-receiver matrix.
"""
import torch
from torch import nn


class DCFLagEstimator(nn.Module):
    def __init__(self, num_vars, source_ids, receiver_ids, bins=17,
                 max_lag_fraction=.5, min_pairs=5, min_observations=3,
                 chunk_size=256, pair_budget=4194304, std_epsilon=1e-6):
        super().__init__()
        if bins < 2 or min_pairs < 1 or min_observations < 2 or not 0 < max_lag_fraction <= 1:
            raise ValueError('Invalid DCF bins, support thresholds or maximum lag fraction')
        if min(chunk_size, pair_budget) < 1 or std_epsilon <= 0:
            raise ValueError('Invalid DCF chunk budget or standard deviation epsilon')
        self.num_vars, self.bins = num_vars, bins
        self.max_lag_fraction = max_lag_fraction
        self.min_pairs, self.min_observations = min_pairs, min_observations
        self.chunk_size, self.pair_budget = chunk_size, pair_budget
        self.std_epsilon = std_epsilon
        self.register_buffer('source_var_ids', torch.tensor(source_ids, dtype=torch.long))
        self.register_buffer('receiver_var_ids', torch.tensor(receiver_ids, dtype=torch.long))
        for name, variables in (('source_index', source_ids), ('receiver_index', receiver_ids)):
            index = torch.full((num_vars,), -1, dtype=torch.long)
            if variables:
                index[torch.tensor(variables)] = torch.arange(len(variables))
            self.register_buffer(name, index)

    def standardized(self, values, ids, valid):
        """Global-per-variable (not per-bin) population normalization."""
        clean = torch.where(valid, values, 0.)
        counts = values.new_zeros(len(values), self.num_vars).scatter_add(1, ids, valid.to(values.dtype))
        mean = values.new_zeros(len(values), self.num_vars).scatter_add(1, ids, clean) / counts.clamp_min(1)
        centered = torch.where(valid, clean - mean.gather(1, ids), 0.)
        variance = values.new_zeros(len(values), self.num_vars).scatter_add(1, ids, centered.square()) / counts.clamp_min(1)
        std = variance.sqrt()
        supported = (counts >= self.min_observations) & (std > self.std_epsilon)
        valid = valid & supported.gather(1, ids)
        z = centered / std.gather(1, ids).clamp_min(self.std_epsilon)
        return torch.where(valid, z, 0.), valid

    @torch.no_grad()
    def forward(self, x, y, xt, yt, xvar, yvar, historical_x, historical_y):
        # Statistics are float32 even under mixed precision, float64 for tests.
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x, y, xt, yt = (a.to(dtype) for a in (x, y, xt, yt))
        batch, nx, ny = len(x), len(self.source_var_ids), len(self.receiver_var_ids)
        shape = (batch, ny, nx, self.bins)
        sums = x.new_zeros(batch, ny*nx*self.bins)
        counts = torch.zeros_like(sums, dtype=torch.long)
        # Range depends on all supplied historical times, including flat series,
        # but never on known future X or target query times.
        times = torch.cat((xt, yt), 1)
        valid = torch.cat((historical_x, historical_y), 1)
        if times.shape[1]:
            low = times.masked_fill(~valid, torch.inf).amin(1)
            high = times.masked_fill(~valid, -torch.inf).amax(1)
            span = torch.where(valid.any(1), high-low, 0.)
        else:
            span = x.new_zeros(batch)
        max_lag = span*self.max_lag_fraction
        width = max_lag/(self.bins-1)
        safe_width = width.clamp_min(torch.finfo(dtype).eps)
        if nx and ny and x.shape[1] and y.shape[1]:
            xcols = self.source_index[xvar]
            ycols = self.receiver_index[yvar]
            zx, xv = self.standardized(x, xvar, historical_x & (xcols >= 0))
            zy, yv = self.standardized(y, yvar, historical_y & (ycols >= 0))
            tx = torch.where(xv, xt, 0.)
            ty = torch.where(yv, yt, 0.)
            chunk = min(self.chunk_size, max(1, self.pair_budget // max(1, batch*x.shape[1])))
            for start in range(0, y.shape[1], chunk):
                stop = min(start+chunk, y.shape[1])
                gap = ty[:, start:stop, None] - tx[:, None, :]
                legal = (yv[:, start:stop, None] & xv[:, None, :] & (gap >= 0) &
                         (gap <= max_lag[:, None, None]) & (width[:, None, None] > 0))
                # Nearest-center bins: [center-w/2, center+w/2), limited to
                # [0,max_lag]. A tie at the upper edge goes into the next bin.
                lag_bin = (gap/safe_width[:, None, None]+.5).floor().long().clamp(0, self.bins-1)
                index = ((ycols[:, start:stop, None].clamp_min(0)*nx +
                          xcols[:, None, :].clamp_min(0))*self.bins + lag_bin)
                product = zy[:, start:stop, None]*zx[:, None, :]
                sums.scatter_add_(1, index.flatten(1), torch.where(legal, product, 0.).flatten(1))
                counts.scatter_add_(1, index.flatten(1), legal.long().flatten(1))
        curve = (sums/counts.clamp_min(1)).reshape(shape)
        counts = counts.reshape(shape)
        eligible = counts >= self.min_pairs
        # Include inverse relationships: choose the strongest absolute peak,
        # recording its original sign. Ties select the smaller lag.
        peak_bin = curve.abs().masked_fill(~eligible, -torch.inf).argmax(-1)
        supported = eligible.any(-1)
        selected = peak_bin[..., None]
        correlation = curve.gather(-1, selected).squeeze(-1)
        peak_pairs = counts.gather(-1, selected).squeeze(-1)
        lag = peak_bin.to(dtype)*width[:, None, None]
        return dict(lag=torch.where(supported, lag, 0.), supported=supported,
                    peak_correlation=torch.where(supported, correlation, 0.),
                    peak_pairs=torch.where(supported, peak_pairs, 0), curve=curve, pair_counts=counts,
                    bin_width=width, max_lag=max_lag,
                    source_var_ids=self.source_var_ids, receiver_var_ids=self.receiver_var_ids,
                    source_index=self.source_index, receiver_index=self.receiver_index)

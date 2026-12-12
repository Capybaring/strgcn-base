"""Causal pointwise adaptation of t-PatchGNN's TTCN, followed by mean MPGNN.

Reference: Zhang et al., ICML 2024, TTCN in model/tPatchGNN.py.
Adaptations: per-variable fixed-time patches, prefix normalization at each node,
simultaneous observations included together, residual point outputs. No sampling.
"""
import math
import torch
from torch import nn
from .CausalGraphMPGNN import CausalGraphMPGNN


class CausalTTCN(nn.Module):
    def __init__(self, dim, width, dropout, time_dim=8):
        super().__init__()
        self.width, self.dim, self.features = width, dim, time_dim+1
        self.linear_time = nn.Linear(1, 1)
        self.periodic_time = nn.Linear(1, time_dim-1)
        self.filter = nn.Sequential(nn.Linear(self.features, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim*self.features))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, t, valid, var, values, static):
        rows, slots = valid.nonzero(as_tuple=True)
        if not len(rows): return h
        times = t[rows, slots]
        bins = torch.floor(times/self.width)
        keys = torch.stack((rows.double(), var[rows, slots].double(), bins.double()), -1)
        _, group = torch.unique(keys, dim=0, return_inverse=True)
        order = group.argsort(stable=True)
        rows, slots, times, bins, group = (a[order] for a in (rows, slots, times, bins, group))
        counts = torch.bincount(group)
        starts = counts.cumsum(0)-counts
        positions = torch.arange(len(group), device=h.device)-starts[group]
        phase = ((times-bins*self.width)/self.width)[:, None]
        inputs = torch.cat((values[rows, slots, None], self.linear_time(phase),
                            torch.sin(self.periodic_time(phase))), -1)
        # Bounded logits avoid overflow in prefix exp/cumsum; no cross-group max
        # (which could introduce numerical dependence on later observations).
        logits = 8*torch.tanh(self.filter(inputs)/8)
        stats_dtype = torch.float64 if h.dtype==torch.float64 else torch.float32
        weights = logits.to(stats_dtype).exp().reshape(-1, self.dim, self.features)
        weighted = weights*inputs.to(stats_dtype)[:, None, :]
        # Every equal-time observation reads the same inclusive temporal prefix.
        last = torch.ones_like(group, dtype=torch.bool)
        last[:-1] = (group[:-1]!=group[1:]) | (times[:-1]!=times[1:])
        indices = torch.arange(len(group), device=h.device)
        end = torch.where(last, indices, len(group)).flip(0).cummin(0).values.flip(0)
        receiver_position = end-starts[group]
        result = h.new_zeros(len(group), self.dim)
        # Length buckets pad by less than 2x. All observations retained; no edge
        # tensors and no loop per receiver, variable, or observation.
        bucket = (counts.double().log2().ceil()).long()
        for power in range(int(bucket.max().item())+1):
            groups = (bucket==power).nonzero().flatten()
            if not len(groups): continue
            mapping = torch.full_like(counts, -1); mapping[groups] = torch.arange(len(groups), device=h.device)
            take = (bucket[group]==power).nonzero().flatten()
            local = mapping[group[take]]; pos = positions[take]
            shape = (len(groups), 2**power, self.dim, self.features)
            w = weights.new_zeros(shape).index_put((local, pos), weights[take])
            z = weighted.new_zeros(shape).index_put((local, pos), weighted[take])
            w, z = w.cumsum(1), z.cumsum(1)
            pooled = (z[local, receiver_position[take]]/w[local, receiver_position[take]].clamp_min(1e-20)).sum(-1)
            result = result.index_copy(0, take, pooled.to(h.dtype))
        update = self.dropout(self.out(torch.relu(result+self.bias)))
        update = torch.where(static[rows, slots, None], 0., update)
        return h.index_put((rows, slots), h[rows, slots]+update)


class TTCNMPGNN(CausalGraphMPGNN):
    def __init__(self, *args, ttcn_window_size=1/6, use_time_decay=False, use_dcf_lag=False, **kwargs):
        if use_time_decay or use_dcf_lag:
            raise ValueError('TTCN ablation requires DCF and time decay off')
        if not math.isfinite(ttcn_window_size) or ttcn_window_size<=0:
            raise ValueError('ttcn_window_size must be finite and positive')
        self.ttcn_window_size = ttcn_window_size
        super().__init__(*args, use_time_decay=False, use_dcf_lag=False, **kwargs)

    def build_feature_layers(self, depth, options, time_decay):
        return nn.ModuleList([nn.ModuleDict({role:CausalTTCN(options['dim'], self.ttcn_window_size,
            options['dropout']) for role in ('x','y')}) for _ in range(depth)])

    def encode_features(self, h, t, valid, types, static, var, values):
        for layer in self.layers:
            x = layer['x'](h[0::2],t[0::2],valid[0::2],var[0::2],values[0::2],static[0::2])
            y = layer['y'](h[1::2],t[1::2],valid[1::2],var[1::2],values[1::2],static[1::2])
            h = torch.stack((x,y),1).flatten(0,1)
        return h

    def protocol(self):
        result = super().protocol()
        result.update(architecture='causal point-TTCN features plus directed mean MPGNN',
            feature_operator='TTCN full input-by-output meta-filter; per-variable same-patch causal prefix',
            feature_parameter_sharing=False, feature_attention=False, ttcn_window_size=self.ttcn_window_size,
            ttcn_filter_logit_bound=8, ttcn_time='learned linear+sine within-patch time; normalized window units',
            ttcn_reference='Zhang et al. ICML 2024 t-PatchGNN TTCN; causal point-output adaptation',
            feature_depth=len(self.layers), mpgnn_operator_count=1, query_attention_blocks=2,
            feature_implementation='length-bucketed prefix weighted sums; no observation pairs or truncation',
            attention_layout='query-only chunked SDPA; TTCN feature convolution',
            fusion_aggregation='mean', checkpoint_scope='query attention only')
        return result

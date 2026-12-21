"""Causal attention (no decay) -> historical DCF lag-assisted X-to-Y MPNN.

One classical DCF lag matrix per sample; no learned pair MLP or recurrent cells.
Whole-history lag statistics are not receiver-prefix causal. Direct edge masks
remain time-constrained. Historical Y never receives future X.
Future queries read fused historical Y, then time-visible known X.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .TimeGapGraph import FixedSineTime
from .DCFLagEstimator import DCFLagEstimator


class CausalGraphAttention(nn.Module):
    def __init__(self, dim, heads, dropout, chunk_size, score_budget,
                 time_decay=False, backend='sdpa', checkpoint_attention=False):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.backend, self.checkpoint_attention = backend, checkpoint_attention
        self.norm = nn.LayerNorm(dim)
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)
        self.rate = nn.Parameter(torch.zeros(heads)) if time_decay else None

    def split(self, x):
        return x.reshape(*x.shape[:2], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, query, memory, qt, mt, qvalid, mvalid, qtypes, mtypes,
                source_static, receiver_static=None, relation=None):
        if not query.shape[1] or not memory.shape[1]:
            return query
        q = self.split(self.q(self.norm(query + qtypes)))
        normalized = self.norm(memory + mtypes)
        k, v = self.split(self.k(normalized)), self.split(self.v(normalized))
        # Fixed null source: safe all-masked rows and optional refusal of old data.
        k = F.pad(k, (0, 0, 0, 1)); v = F.pad(v, (0, 0, 0, 1))
        rate = F.softplus(self.rate) if self.rate is not None else None
        groups, sources = memory.shape[:2]
        per_receiver = self.heads * (sources+1)
        if relation is not None:
            per_receiver += relation[1].shape[0] + sources
        chunk = min(self.chunk_size, max(1, self.score_budget // max(1, groups*per_receiver)))
        outputs = []
        for start in range(0, query.shape[1], chunk):
            stop = min(start+chunk, query.shape[1])
            gap = qt[:, start:stop, None]-mt[:, None, :]
            legal = mvalid[:, None, :] & (gap >= 0)
            if rate is None:
                bias = query.new_zeros(groups, 1, stop-start, sources)
            else:
                age = torch.where(source_static[:, None, :], 0., gap.clamp_min(0))
                bias = -rate[None, :, None, None]*age[:, None]
            bias = bias.masked_fill(~legal[:, None], -torch.inf)
            bias = F.pad(bias, (0, 1), value=0.)
            def attend(qq, kk, vv, mask, *relation_inputs):
                if relation_inputs:
                    vq, vk, variable_bias, source_ids = relation_inputs
                    variable_score = vq @ vk.T / math.sqrt(vq.shape[-1]) + variable_bias
                    # Relative prior: the original sigmoid variable gate starts at .5.
                    # log(2*g) is zero at initialization and stable even for tiny g.
                    log_prior = math.log(2.) + F.logsigmoid(variable_score)
                    index = source_ids[:, None, :].expand(-1, vq.shape[1], -1)
                    log_prior = log_prior.gather(2, index)
                    mask = mask + F.pad(log_prior[:, None], (0, 1), value=0.)
                if self.backend == 'sdpa':
                    return F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, dropout_p=0.)
                weights = (qq@kk.transpose(-1, -2)/math.sqrt(self.head_dim)+mask).softmax(-1)
                return weights@vv
            inputs = (q[:, :, start:stop], k, v, bias)
            if relation is not None:
                vq, vk, variable_bias, source_ids = relation
                inputs += (vq[:, start:stop], vk, variable_bias, source_ids)
            message = checkpoint(attend, *inputs, use_reentrant=False) if (
                self.checkpoint_attention and self.training and torch.is_grad_enabled()) else attend(*inputs)
            message = message.transpose(1, 2).reshape(groups, stop-start, -1)
            original = query[:, start:stop]
            updated = original+self.dropout(self.out(message))
            updated = updated+self.dropout(self.ffn(self.ffn_norm(updated)))
            active = qvalid[:, start:stop] & legal.any(-1)
            if receiver_static is not None:
                active = active & ~receiver_static[:, start:stop]
            outputs.append(torch.where(active[..., None], updated, original))
        return torch.cat(outputs, 1)


class DirectedPrefixMPGNN(nn.Module):
    """M(h_X)=MLP(LN(h_X+type)); legal mean; residual MLP update.

    Optional classical variable lags select scalar lag-alignment weights.
    Without lags the original prefix-sum reduction remains exact. Neither path
    constructs edge-by-hidden-channel features or recurrent state.
    """
    def __init__(self, dim, dropout, chunk_size=256, score_budget=4194304,
                 lag_strength=.5, lag_bandwidth_bins=1.):
        super().__init__()
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.lag_strength, self.lag_bandwidth_bins = lag_strength, lag_bandwidth_bins
        self.source_norm = nn.LayerNorm(dim)
        self.message = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.receiver_norm = nn.LayerNorm(dim)
        self.update = nn.Sequential(nn.Linear(2*dim, 2*dim), nn.SiLU(), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, x, yt, xt, yvalid, historical_x, ytypes, xtypes,
                lag=None, yvar=None, xvar=None):
        if not x.shape[1] or not y.shape[1]:
            return y
        messages = self.message(self.source_norm(x+xtypes))
        messages = torch.where(historical_x[..., None], messages, 0.)
        if lag is not None and self.lag_strength and lag['lag'].shape[1] and lag['lag'].shape[2]:
            if yvar is None or xvar is None:
                raise ValueError('Lag-assisted fusion requires source and receiver variable IDs')
            yc = lag['receiver_index'][yvar].clamp_min(0)
            xc = lag['source_index'][xvar].clamp_min(0)
            rows = torch.arange(len(y), device=y.device)[:, None, None]
            chunk = min(self.chunk_size, max(1, self.score_budget // max(1, len(y)*x.shape[1])))
            means, degrees = [], []
            for start in range(0, y.shape[1], chunk):
                stop = min(start+chunk, y.shape[1])
                with torch.no_grad():
                    tau = lag['lag'][rows, yc[:, start:stop, None], xc[:, None, :]]
                    supported = lag['supported'][rows, yc[:, start:stop, None], xc[:, None, :]]
                    gap = yt[:, start:stop, None] - xt[:, None, :]
                    legal = historical_x[:, None, :] & (gap >= 0)
                    bandwidth = (lag['bin_width']*self.lag_bandwidth_bins).clamp_min(
                        torch.finfo(tau.dtype).eps)[:, None, None]
                    proximity = torch.exp(-.5*((gap-tau)/bandwidth).square())
                    weight = torch.where(supported, 1-self.lag_strength+self.lag_strength*proximity, 1.)
                    weight = torch.where(legal, weight, 0.)
                    total = weight.sum(-1)
                    # With strength=1 an unsupported observation neighborhood
                    # can have zero mass. Fall back to the original mean there.
                    weight = torch.where((total > 0)[..., None], weight, legal.to(weight.dtype))
                    total = weight.sum(-1)
                    # Normalize in statistics precision before any autocast
                    # conversion, so small kernel masses do not vanish in V's dtype.
                    normalized_weight = weight/total.clamp_min(torch.finfo(total.dtype).tiny)[..., None]
                means.append(normalized_weight.to(messages.dtype)@messages)
                degrees.append(total > 0)
            mean = torch.cat(means, 1)
            active = yvalid & torch.cat(degrees, 1)
            update = self.update(torch.cat((self.receiver_norm(y+ytypes), mean), -1))
            return torch.where(active[..., None], y+self.dropout(update), y)
        prefix = F.pad(messages.cumsum(1), (0, 0, 1, 0))
        count = F.pad(historical_x.long().cumsum(1), (1, 0))
        degree = torch.searchsorted(xt.contiguous(), yt.contiguous(), right=True)
        rows = torch.arange(len(y), device=y.device)[:, None]
        n = count[rows, degree]
        mean = prefix[rows, degree]/n.clamp_min(1)[..., None]
        update = self.update(torch.cat((self.receiver_norm(y+ytypes), mean), -1))
        return torch.where((yvalid & (n > 0))[..., None], y+self.dropout(update), y)


class CausalGraphMPGNN(nn.Module):
    def __init__(self, c_in=1, c_out=1, hid_dim=32, num_heads=4, n_layer=1,
                 dropout=.1, receiver_chunk_size=256, include_future_x=True,
                 static_var_indices=None, exogenous_var_indices=None, num_vars=None,
                 attention_backend='sdpa', checkpoint_messages=False,
                 attention_score_budget=4194304, use_time_decay=False,
                 use_dcf_lag=True, dcf_bins=17, dcf_max_lag_fraction=.5,
                 dcf_min_pairs=5, dcf_min_observations=3,
                 lag_strength=.5, lag_bandwidth_bins=1., global_args=None):
        super().__init__()
        g = global_args or {}
        num_vars = num_vars or g.get('num_of_vals')
        if not num_vars or c_in != 1 or c_out != 1:
            raise ValueError('Supply num_vars and scalar input/output dimensions')
        if hid_dim < 2 or hid_dim % 2 or num_heads < 1 or hid_dim % num_heads:
            raise ValueError('Use an even hidden dimension divisible by num_heads')
        if min(n_layer, receiver_chunk_size, attention_score_budget) < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid depth, chunk size, score budget or dropout')
        if attention_backend not in ('sdpa', 'reference'):
            raise ValueError('attention_backend must be sdpa or reference')
        if not 0 <= lag_strength <= 1 or lag_bandwidth_bins <= 0:
            raise ValueError('Lag strength must be in [0,1] and bandwidth must be positive')
        exo = list(exogenous_var_indices if exogenous_var_indices is not None else g.get('exogenous_var_indices', []))
        fixed = list(static_var_indices if static_var_indices is not None else g.get('static_var_indices', []))
        if any(i < 0 or i >= num_vars for i in exo+fixed) or not set(fixed) <= set(exo):
            raise ValueError('Static variables must be valid exogenous variables')
        self.num_vars, self.hid_dim = num_vars, hid_dim
        self.include_future_x = include_future_x
        self.use_time_decay = use_time_decay
        self.use_dcf_lag = use_dcf_lag
        self.register_buffer('is_exo', torch.tensor([i in exo for i in range(num_vars)]))
        self.register_buffer('is_static', torch.tensor([i in fixed for i in range(num_vars)]))
        self.time = FixedSineTime(hid_dim)
        self.encoder = nn.Linear(1+hid_dim, hid_dim)
        self.variable = nn.Embedding(num_vars, hid_dim)
        self.node_type = nn.Embedding(4, hid_dim)
        options = dict(dim=hid_dim, heads=num_heads, dropout=dropout, chunk_size=receiver_chunk_size,
                       score_budget=attention_score_budget, backend=attention_backend,
                       checkpoint_attention=checkpoint_messages)
        self.layers = self.build_feature_layers(n_layer, options, use_time_decay)
        self.fusion = DirectedPrefixMPGNN(hid_dim, dropout, receiver_chunk_size,
            attention_score_budget, lag_strength, lag_bandwidth_bins)
        self.query_y = CausalGraphAttention(**options)
        self.query_x = CausalGraphAttention(**options)
        self.readout = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.SiLU(), nn.Linear(hid_dim, 1))
        self.lag_estimator = DCFLagEstimator(num_vars, sorted(set(exo)),
            [i for i in range(num_vars) if i not in exo], bins=dcf_bins,
            max_lag_fraction=dcf_max_lag_fraction, min_pairs=dcf_min_pairs,
            min_observations=dcf_min_observations, chunk_size=receiver_chunk_size,
            pair_budget=attention_score_budget) if use_dcf_lag else None

    def build_feature_layers(self, depth, options, time_decay):
        return nn.ModuleList([CausalGraphAttention(**options, time_decay=time_decay) for _ in range(depth)])

    def encode_features(self, h, t, valid, types, static, var, values):
        for layer in self.layers:
            h = layer(h, h, t, t, valid, valid, types, types, static, static)
        return h

    def encode_nodes(self, values, times, ids, static):
        return self.encoder(torch.cat((values[..., None], self.time(times)*(~static)[..., None]), -1))+self.variable(ids)

    def fuse_features(self, hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                      lag, yvar, xvar):
        fused = self.fusion(hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                            lag=lag, yvar=yvar, xvar=xvar)
        return fused, hx

    def protocol(self):
        return dict(architecture='CausalGraphMPGNN v1.9 classical DCF lag-assisted fusion' if self.use_dcf_lag else (
                'CausalGraphMPGNN original additive time-decay attention bias' if self.use_time_decay else 'CausalGraphMPGNN v1.4 no-time-decay baseline'),
            feature_operator='shared QKV causal attention separately within X and Y; ' + (
                'per-head -softplus(rate)*real_delta' if self.use_time_decay else 'no time-decay logit bias'),
            fusion='historical X -> historical Y ONLY; source-only MLP messages, lag-aligned weighted mean, residual MLP update' if self.use_dcf_lag else 'historical X -> historical Y ONLY; source-only MLP messages, legal-edge mean, residual MLP update',
            fusion_implementation='chunked scalar lag weights @ node messages; no pairwise hidden features' if self.use_dcf_lag else 'sorted timestamp prefix sums; no pairwise hidden features',
            decoder='future Y queries read fused history Y then time-visible history/known-future X',
            include_future_x=self.include_future_x, static_var_indices=torch.where(self.is_static)[0].tolist(),
            static='earliest baseline; unchanged as receiver; no source age penalty',
            future_x_to_historical_y=False, lag_relation=self.use_dcf_lag, gru=False, no_top_k=True,
            feature_prefix_causal=True, prefix_causal=not self.use_dcf_lag, auxiliary_loss=False,
            dcf_lag=self.use_dcf_lag,
            lag_matrix='one [B,V_Y,V_X] matrix per sample; rows=receiver Y, columns=source X; positive means X leads Y',
            lag_inputs='historical dynamic raw observation scalars and timestamps only; no future X/Y or hidden features',
            lag_estimator='non-trainable global-normalized DCF; strongest absolute supported peak, sign retained',
            lag_config=dict(bins=self.lag_estimator.bins, max_lag_fraction=self.lag_estimator.max_lag_fraction,
                min_pairs=self.lag_estimator.min_pairs, min_observations=self.lag_estimator.min_observations) if self.use_dcf_lag else None,
            lag_units='same normalized actual-time units as batch_timestamp',
            lag_weight='(1-strength)+strength*exp(-0.5*((delta-lag)/bandwidth)^2); normalized weighted mean; unknown/static pairs use weight=1',
            lag_strength=self.fusion.lag_strength, lag_bandwidth_bins=self.fusion.lag_bandwidth_bins,
            lag_statistics_prefix_causal=False if self.use_dcf_lag else None,
            time_decay=self.use_time_decay, time_encoding=True, history_bidirectional=False,
            fusion_history_time_constraint=True, direct_historical_x_query=True,
            attention_layout='batched 4D QKV; null source; receiver chunks bounded by score budget',
            parameter_count=sum(p.numel() for p in self.parameters()))

    def estimate_lags(self, **batch):
        """Inspect DCF matrices/curves on a batch, without running the encoder."""
        return self.forward(**batch, return_lag_diagnostics=True)

    def decode_query(self, kind, query, memory, qt, mt, qvalid, mvalid, qtypes, mtypes,
                     source_static, query_ids, source_ids):
        return getattr(self, 'query_' + kind)(query, memory, qt, mt, qvalid, mvalid,
                                             qtypes, mtypes, source_static)

    def forward(self, batch_value, batch_timestamp, batch_var_idx, batch_node_type=None,
                batch_pred_mask=None, batch_pad_mask=None, return_lag_diagnostics=False, **unused):
        if batch_node_type is None or batch_pred_mask is None or batch_value.ndim != 2:
            raise ValueError('Explicit [B,L] values, roles and target mask required')
        valid = torch.ones_like(batch_value, dtype=torch.bool) if batch_pad_mask is None else batch_pad_mask.bool()
        if any(x.shape != batch_value.shape for x in
               (batch_timestamp, batch_var_idx, batch_node_type, batch_pred_mask, valid)):
            raise ValueError('All node tensors must have shape [B,L]')
        for x, limit in ((batch_var_idx, self.num_vars), (batch_node_type, 4)):
            chosen = x[valid]
            if not torch.isfinite(chosen).all() or (chosen != chosen.long()).any() or ((chosen < 0) | (chosen >= limit)).any():
                raise ValueError('Invalid variable IDs or roles')
        ids = torch.where(valid, batch_var_idx, 0).long()
        roles = torch.where(valid, batch_node_type, 0).long()
        exo = (roles == 0) | (roles == 2)
        if (self.is_exo[ids][valid] != exo[valid]).any():
            raise ValueError('Observation roles disagree with variable metadata')
        target = valid & (roles == 3)
        if not torch.equal(target, valid & batch_pred_mask.bool()):
            raise ValueError('Targets must be exactly future Y rows')
        observed = valid & ((roles == 0) | (roles == 1) | ((roles == 2) & self.include_future_x))
        values = torch.where(observed, batch_value, 0.)
        times = torch.where(observed | target, batch_timestamp, 0.)
        if not torch.isfinite(values).all() or not torch.isfinite(times).all():
            raise ValueError('Known values and timestamps must be finite')
        # Transfer scheduling metadata once per batch, never per observation/edge.
        tm, im, rm, om, qm = [x.detach().cpu().tolist() for x in (times, ids, roles, observed, target)]
        fixed_ids = set(torch.where(self.is_static)[0].cpu().tolist())
        width = batch_value.shape[1]
        groups, queries = [], []
        for b in range(len(values)):
            hist = [tm[b][i] for i in range(width) if om[b][i] and rm[b][i] in (0, 1)]
            dst = [i for i in range(width) if qm[b][i]]
            if dst and hist and min(tm[b][i] for i in dst) <= max(hist):
                raise ValueError('Forecast targets must follow the complete history')
            sources = [i for i in range(width) if om[b][i]]
            sources.sort(key=lambda i: tm[b][i])
            seen = set(); selected = []
            for i in sources:
                if im[b][i] in fixed_ids:
                    if im[b][i] in seen:
                        continue
                    seen.add(im[b][i])
                selected.append(i)
            for x_role in (True, False):
                groups.append([b*width+i for i in selected if (rm[b][i] in (0, 2)) == x_role])
            queries.append([b*width+i for i in dst])
        def plan(rows):
            length = max(map(len, rows), default=0)
            index = torch.tensor([r+[0]*(length-len(r)) for r in rows], device=values.device, dtype=torch.long)
            mask = torch.arange(length, device=values.device)[None] < torch.tensor(list(map(len, rows)), device=values.device)[:, None]
            return index, mask
        oi, ov = plan(groups); qi, qv = plan(queries)
        static = self.is_static[ids]
        historical_x = ov[0::2] & (roles.flatten()[oi[0::2]] == 0)
        lag = None
        if self.lag_estimator is not None:
            lag = self.lag_estimator(values.flatten()[oi[0::2]], values.flatten()[oi[1::2]],
                times.flatten()[oi[0::2]], times.flatten()[oi[1::2]],
                ids.flatten()[oi[0::2]], ids.flatten()[oi[1::2]],
                historical_x & ~static.flatten()[oi[0::2]], ov[1::2])
        if return_lag_diagnostics:
            if lag is None:
                raise ValueError('Enable use_dcf_lag to estimate lag matrices')
            return lag
        types = self.node_type((~self.is_exo[ids]).long()+2*static.long())
        h0 = self.encode_nodes(values, times, ids, static)
        h = h0.flatten(0, 1)[oi]
        tt = times.flatten()[oi]
        # Infinity padding maintains sorted source arrays for prefix search.
        sorted_times = torch.where(ov, tt, float('inf'))
        st = static.flatten()[oi] & ov
        ty = types.flatten(0, 1)[oi]
        h = self.encode_features(h, tt, ov, ty, st, ids.flatten()[oi], values.flatten()[oi])
        hx, hy = h[0::2], h[1::2]
        xt, yt = sorted_times[0::2], tt[1::2]
        xv, yv = ov[0::2], ov[1::2]
        xtypes, ytypes = ty[0::2], ty[1::2]
        fused, query_memory_x = self.fuse_features(hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                            lag, ids.flatten()[oi[1::2]], ids.flatten()[oi[0::2]])
        query_times, query_ids = times.flatten()[qi], ids.flatten()[qi]
        query = self.time(query_times)+self.variable(query_ids)
        query_types = self.node_type(torch.ones_like(query_ids))
        query = self.decode_query('y', query, fused, query_times, yt, qv, yv,
            query_types, ytypes, st[1::2], query_ids, ids.flatten()[oi[1::2]])
        query = self.decode_query('x', query, query_memory_x, query_times, tt[0::2], qv, xv,
            query_types, xtypes, st[0::2], query_ids, ids.flatten()[oi[0::2]])
        prediction = torch.where(qv, self.readout(query).squeeze(-1), 0.)
        output = values.new_zeros(values.numel()).scatter_add(0, qi.flatten(), prediction.flatten())
        return output.reshape_as(values)[..., None]

"""Causal dual-stream decay memory/MPGNN with soft lag correlation routing.

The lag estimator is a research adaptation of DCF: learned Gaussian soft groups
and weighted Pearson moments, NOT the original binned DCF. Prefix sufficient
statistics avoid estimating a historical receiver's relation from later data.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .TimeGapGraph import FixedSineTime


class DecayMemory(nn.Module):
    """Shared GRU-D-inspired update; separate state per variable, tied-time mean."""
    def __init__(self, dim):
        super().__init__()
        self.rate = nn.Parameter(torch.zeros(dim))
        self.cell = nn.GRUCell(dim, dim)

    def forward(self, h, times, ids, static, types):
        result = h.clone()
        for variable in torch.unique(ids[~static]):
            nodes = torch.where((ids == variable) & ~static)[0]
            nodes = nodes[times[nodes].argsort(stable=True)]
            state = h.new_zeros(h.shape[-1])
            last = times[nodes[0]]
            for time in torch.unique_consecutive(times[nodes]):
                same = nodes[times[nodes] == time]
                state = state * torch.exp(-F.softplus(self.rate) * (time - last))
                state = self.cell((h[same] + types[same]).mean(0), state)
                result = result.index_copy(0, same, h[same] + state)
                last = time
        return result


class DecayMessagePassing(nn.Module):
    """No attention: mean of edge-decayed, type-conditioned neural messages."""
    def __init__(self, dim, dropout, chunk_size, checkpoint_messages):
        super().__init__()
        self.chunk_size, self.checkpoint_messages = chunk_size, checkpoint_messages
        self.norm = nn.LayerNorm(dim)
        self.source = nn.Linear(dim, dim)
        self.receiver = nn.Linear(dim, dim, bias=False)
        self.relation = nn.Embedding(2, dim)  # same/different variable
        self.rate = nn.Parameter(torch.zeros(2, dim))
        self.update = nn.GRUCell(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, times, ids, roles, static, types):
        a = self.norm(h + types)
        out = h.clone()
        exo = (roles == 0) | (roles == 2)
        for role in (False, True):
            src = torch.where(exo == role)[0]
            dst = torch.where((exo == role) & ~static)[0]
            if not len(src):
                continue
            for nodes in dst.split(self.chunk_size):
                def aggregate(source, receiver, st, dt, si, di, fixed):
                    gap = dt[:, None] - st[None, :]
                    relation = (di[:, None] != si[None, :]).long()
                    legal = gap >= 0
                    decay = torch.exp(-F.softplus(self.rate[relation]) * gap.clamp_min(0)[..., None])
                    decay = torch.where(fixed[None, :, None], 1., decay)
                    content = F.silu(self.source(source)[None] + self.receiver(receiver)[:, None]
                                     + self.relation(relation))
                    messages = content * decay * legal[..., None]
                    return messages.sum(1) / legal.sum(1).clamp_min(1)[:, None]
                args = (a[src], a[nodes], times[src], times[nodes], ids[src], ids[nodes], static[src])
                message = checkpoint(aggregate, *args, use_reentrant=False) if (
                    self.checkpoint_messages and self.training and torch.is_grad_enabled()) else aggregate(*args)
                updated = self.update(message, h[nodes])
                out = out.index_copy(0, nodes, h[nodes] + self.dropout(updated - h[nodes]))
        return out


@dataclass
class LagTable:
    center: torch.Tensor  # [heads]
    width: torch.Tensor
    times: torch.Tensor  # sorted historical Y times
    prefix: torch.Tensor  # [Y rows, heads, 7] cumulative weighted moments


class SoftLagCorrelation(nn.Module):
    """Raw historical values -> per-pair/per-head soft correlation, causal prefixes.

    Centers/widths are global learned functions of variable identities. Window
    strengths vary with the observed history. No Top-K, lag grid or extra loss.
    """
    def __init__(self, dim, heads, chunk_size, checkpoint_statistics=True):
        super().__init__()
        self.heads, self.chunk_size = heads, chunk_size
        self.checkpoint_statistics = checkpoint_statistics
        self.pair = nn.Sequential(nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, 2 * heads))
        self.strength = nn.Sequential(nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, 1))

    def build(self, values, times, ids, roles, static, identity):
        tables = {}
        # Only measured historical dynamic X/Y; future X, static and labels excluded.
        xs = torch.where((roles == 0) & ~static)[0]
        ys = torch.where((roles == 1) & ~static)[0]
        for a in torch.unique(ids[xs]):
            xi = xs[ids[xs] == a]
            for b in torch.unique(ids[ys]):
                yi = ys[ids[ys] == b]
                yi = yi[times[yi].argsort(stable=True)]
                parameters = self.pair(torch.cat((identity[a], identity[b]))).reshape(2, self.heads)
                center, width = F.softplus(parameters[0]), F.softplus(parameters[1]) + 1e-6
                blocks = []
                for nodes in yi.split(self.chunk_size):
                    def moments(x, y, tx, ty, center, width):
                        gap = ty[:, None] - tx[None, :]
                        w = torch.exp(-.5 * ((gap[..., None] - center) / width).square())
                        w = w * (gap >= 0)[..., None]
                        x, y = x[None, :, None], y[:, None, None]
                        return torch.stack((w.sum(1), (w*x).sum(1), (w*y).sum(1),
                            (w*x*x).sum(1), (w*y*y).sum(1), (w*x*y).sum(1), w.square().sum(1)), -1)
                    args = (values[xi], values[nodes], times[xi], times[nodes], center, width)
                    blocks.append(checkpoint(moments, *args, use_reentrant=False) if (
                        self.checkpoint_statistics and self.training and torch.is_grad_enabled()) else moments(*args))
                prefix = torch.cat(blocks).cumsum(0)
                tables[(int(a), int(b))] = LagTable(center, width, times[yi], prefix)
        return tables

    def evaluate(self, table, cutoffs):
        """Return [heads, receivers] log strength and validity at each cutoff."""
        degree = torch.searchsorted(table.times.contiguous(), cutoffs.contiguous(), right=True)
        s = table.prefix[(degree - 1).clamp_min(0)]
        s = torch.where((degree > 0)[:, None, None], s, 0.)
        mass, sx, sy, sxx, syy, sxy, sw2 = s.unbind(-1)
        z = mass.clamp_min(1e-8)
        mx, my = sx/z, sy/z
        vx, vy = (sxx/z - mx.square()).clamp_min(0), (syy/z - my.square()).clamp_min(0)
        rho = ((sxy/z - mx*my) / (vx*vy).clamp_min(1e-16).sqrt()).clamp(-1, 1)
        effective = mass.square() / sw2.clamp_min(1e-16)
        valid = (mass > 1e-8) & (vx > 1e-8) & (vy > 1e-8)
        features = torch.stack((rho, rho.square(), effective.log1p(), mass.log1p()), -1)
        # Non-positive log strength; negative correlation is retained as a feature.
        strength = F.logsigmoid(self.strength(features).squeeze(-1))
        return strength.T, valid.T


class RoutedAttention(nn.Module):
    """Standard SDPA; positive lag prior enters BEFORE the only V aggregation."""
    def __init__(self, dim, heads, dropout, chunk_size, backend='sdpa'):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.chunk_size, self.backend = chunk_size, backend
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim, bias=False)  # null messages cannot create a bias
        self.norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)

    def split(self, h):
        return h.reshape(len(h), self.heads, self.head_dim).transpose(0, 1)

    def forward(self, query, memory, qt, mt, qids, mids, qtypes, mtypes, static,
                estimator=None, tables=None):
        if not len(memory) or not len(query):
            return query
        q = self.split(self.q(self.norm(query + qtypes)))
        k = self.split(self.k(self.norm(memory + mtypes)))
        v = self.split(self.v(self.norm(memory + mtypes)))
        # Fixed zero K/V slot permits refusing all stale/irrelevant real sources.
        k = torch.cat((k, k.new_zeros(self.heads, 1, self.head_dim)), 1)
        v = torch.cat((v, v.new_zeros(self.heads, 1, self.head_dim)), 1)
        outputs = []
        for start in range(0, len(query), self.chunk_size):
            stop = min(start + self.chunk_size, len(query))
            times, receivers = qt[start:stop], qids[start:stop]
            gap = times[:, None] - mt[None]
            legal = gap >= 0
            bias = query.new_zeros(self.heads, len(times), len(mt))
            if estimator is not None:
                for source_id in torch.unique(mids):
                    src = torch.where(mids == source_id)[0]
                    column = query.new_zeros(self.heads, len(times), len(src))
                    for b in torch.unique(receivers):
                        dst = torch.where(receivers == b)[0]
                        table = tables.get((int(source_id), int(b)))
                        if table is not None and not bool(static[src].all()):
                            score, supported = estimator.evaluate(table, times[dst])
                            log_kernel = -.5 * ((gap[dst][:, src][None] - table.center[:, None, None])
                                               / table.width[:, None, None]).square()
                            prior = torch.where(supported[..., None], score[..., None] + log_kernel, 0.)
                            prior = torch.where(static[src][None, None], 0., prior)
                            column = column.index_copy(1, dst, prior)
                    bias = bias.index_copy(2, src, column)
            bias = bias.masked_fill(~legal[None], -torch.inf)
            bias = torch.cat((bias, bias.new_zeros(self.heads, len(times), 1)), -1)
            qq = q[:, start:stop]
            if self.backend == 'sdpa':
                message = F.scaled_dot_product_attention(qq, k, v, attn_mask=bias, dropout_p=0.)
            else:
                weights = (qq @ k.transpose(-1, -2) / math.sqrt(self.head_dim) + bias).softmax(-1)
                message = weights @ v
            message = message.transpose(0, 1).reshape(len(times), -1)
            updated = query[start:stop] + self.dropout(self.out(message))
            updated = updated + self.dropout(self.ffn(self.ffn_norm(updated)))
            outputs.append(torch.where(legal.any(-1)[:, None], updated, query[start:stop]))
        return torch.cat(outputs)


class DecayMPGNN(nn.Module):
    def __init__(self, c_in=1, c_out=1, hid_dim=32, num_heads=4, n_layer=1,
                 dropout=.1, receiver_chunk_size=64, include_future_x=True,
                 static_var_indices=None, exogenous_var_indices=None, num_vars=None,
                 attention_backend='sdpa', checkpoint_messages=True, global_args=None):
        super().__init__()
        g = global_args or {}
        num_vars = num_vars or g.get('num_of_vals')
        if not num_vars or c_in != 1 or c_out != 1:
            raise ValueError('Supply num_vars and scalar observation/output dimensions')
        if hid_dim < 2 or hid_dim % 2 or num_heads < 1 or hid_dim % num_heads:
            raise ValueError('Use an even hidden dimension divisible by num_heads')
        if n_layer < 1 or receiver_chunk_size < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid depth, chunk size or dropout')
        if attention_backend not in ('sdpa', 'reference'):
            raise ValueError('attention_backend must be sdpa or reference')
        exo = exogenous_var_indices if exogenous_var_indices is not None else g.get('exogenous_var_indices', [])
        fixed = static_var_indices if static_var_indices is not None else g.get('static_var_indices', [])
        if any(i < 0 or i >= num_vars for i in list(exo) + list(fixed)) or not set(fixed) <= set(exo):
            raise ValueError('Static variables must be valid exogenous variables')
        self.num_vars, self.hid_dim = num_vars, hid_dim
        self.include_future_x = include_future_x
        self.register_buffer('is_exo', torch.tensor([i in exo for i in range(num_vars)]))
        self.register_buffer('is_static', torch.tensor([i in fixed for i in range(num_vars)]))
        self.encoder = nn.Linear(1 + hid_dim, hid_dim)
        self.time = FixedSineTime(hid_dim)
        self.variable = nn.Embedding(num_vars, hid_dim)
        self.node_type = nn.Embedding(4, hid_dim)  # dynamic X/Y, static X/Y
        self.memory = DecayMemory(hid_dim)
        self.layers = nn.ModuleList([DecayMessagePassing(hid_dim, dropout, receiver_chunk_size,
                                                        checkpoint_messages) for _ in range(n_layer)])
        self.lag = SoftLagCorrelation(hid_dim, num_heads, receiver_chunk_size, checkpoint_messages)
        options = (hid_dim, num_heads, dropout, receiver_chunk_size, attention_backend)
        self.fusion, self.query_y, self.query_x = (RoutedAttention(*options) for _ in range(3))
        self.readout = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.SiLU(), nn.Linear(hid_dim, 1))

    def protocol(self):
        return dict(architecture='DecayMPGNN v1',
            node_encoding='Linear([value || fixed standard sin/cos(real time)]) + variable embedding',
            node_type='role and static/dynamic embeddings in memory, messages and Q/K/V',
            within='separate X and Y causal MPGNN; cross-variable edges enabled in BOTH',
            memory='shared GRU-D-inspired decay memory; independent per-variable states',
            lag='learned Gaussian soft groups + prefix weighted Pearson; NOT classical DCF',
            lag_centers='global variable-pair/head parameters; strengths depend on history prefix',
            relation_inputs='historical dynamic raw X/Y only; no future X or Y labels',
            fusion='X->Y SDPA with additive log prior; zero K/V null slot; no output-level matrix fusion',
            decoder='Y memory then X memory; source_time <= query_time; independent target queries',
            static='earliest available baseline only; no decay, temporal update or lag estimation',
            include_future_x=self.include_future_x, static_var_indices=torch.where(self.is_static)[0].tolist(),
            no_top_k=True, auxiliary_loss=False, prefix_causal=True,
            parameter_count=sum(p.numel() for p in self.parameters()),
            time_units='unchanged dataset-provided timestamps',
            complexity='pairwise within-role messages and X/Y statistics; receiver chunks; recurrent memory is sequential')

    def encode_observations(self, values, times, ids, roles):
        static = self.is_static[ids]
        types = self.node_type((~self.is_exo[ids]).long() + 2*static.long())
        # Static backgrounds have no artificial calendar phase or age.
        p = self.time(times) * (~static)[:, None]
        h = self.encoder(torch.cat((values[:, None], p), -1)) + self.variable(ids)
        h = self.memory(h, times, ids, static, types)
        for layer in self.layers:
            h = layer(h, times, ids, roles, static, types)
        return h, static, types

    def forward(self, batch_value, batch_timestamp, batch_var_idx, batch_node_type=None,
                batch_pred_mask=None, batch_pad_mask=None, **unused):
        if batch_node_type is None or batch_pred_mask is None or batch_value.ndim != 2:
            raise ValueError('Explicit [B,L] roles and target mask required')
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
        historical = valid & ((roles == 0) | (roles == 1))
        observed = historical | (valid & (roles == 2) & self.include_future_x)
        values = torch.where(observed, batch_value, 0.)
        times = torch.where(observed | target, batch_timestamp, 0.)
        if not torch.isfinite(values).all() or not torch.isfinite(times).all():
            raise ValueError('Known observations and timestamps must be finite')
        output = torch.zeros_like(values)
        for b in range(len(values)):
            dst = torch.where(target[b])[0]
            if not len(dst):
                continue
            if historical[b].any() and times[b, dst].min() <= times[b, historical[b]].max():
                raise ValueError('Forecast targets must follow the complete history')
            source = torch.where(observed[b])[0]
            # Existing record adapters duplicate baseline conditions at the origin;
            # consume only the earliest available row, never a later static copy.
            keep = torch.ones_like(source, dtype=torch.bool)
            for variable in torch.unique(ids[b, source][self.is_static[ids[b, source]]]):
                positions = torch.where(ids[b, source] == variable)[0]
                first = positions[times[b, source[positions]].argmin()]
                keep[positions] = False
                keep[first] = True
            source = source[keep]
            val, tt, vi, role = (x[b, source] for x in (values, times, ids, roles))
            h, static, types = self.encode_observations(val, tt, vi, role)
            tables = self.lag.build(val, tt, vi, role, static, self.variable.weight)
            x = (role == 0) | (role == 2)
            y = ~x
            fused = self.fusion(h[y], h[x], tt[y], tt[x], vi[y], vi[x], types[y], types[x],
                                static[x], self.lag, tables)
            target_ids, target_times = ids[b, dst], times[b, dst]
            query = self.time(target_times) + self.variable(target_ids)
            query_types = self.node_type(torch.ones_like(target_ids))
            query = self.query_y(query, fused, target_times, tt[y], target_ids, vi[y],
                                 query_types, types[y], static[y])
            query = self.query_x(query, h[x], target_times, tt[x], target_ids, vi[x],
                                 query_types, types[x], static[x], self.lag, tables)
            output[b, dst] = self.readout(query).squeeze(-1)
        return output[..., None]

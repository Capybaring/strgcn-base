"""Dual-stream decay memory/MPGNN with a neural X-to-Y relation matrix.

DCF-inspired historical pairing uses true time differences as neural inputs.
The output is a per-head variable matrix, not a DCF curve or Gaussian lag kernel.
Historical receivers use prefix matrices; future queries use history only.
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
class PairFeatureTable:
    times: torch.Tensor  # sorted historical Y times
    prefix: torch.Tensor  # [Y rows, dim] cumulative neural pair features
    counts: torch.Tensor  # [Y rows] cumulative number of legal pairs


class NeuralRelationMatrix(nn.Module):
    """DCF-inspired pairing, neural features instead of correlation curves.

    Shared phi([x,y,P(delta),E_x,E_y]) -> causal prefix mean -> per-head A[Y,X].
    No Gaussian center/width, Pearson estimator, lag bins, or event-age kernel.
    """
    def __init__(self, dim, heads, chunk_size, checkpoint_statistics=True):
        super().__init__()
        self.heads, self.chunk_size = heads, chunk_size
        self.checkpoint_statistics = checkpoint_statistics
        self.delta_time = FixedSineTime(dim)
        self.pair_encoder = nn.Sequential(nn.Linear(2 + 3*dim, dim), nn.SiLU(),
                                          nn.Linear(dim, dim), nn.SiLU())
        self.matrix_head = nn.Sequential(nn.Linear(dim + 1, dim), nn.SiLU(), nn.Linear(dim, heads))

    def build(self, values, times, ids, roles, static, identity):
        tables = {}
        # Pair raw historical dynamic observations only. Pairing X<=Y means a Y
        # prefix automatically excludes both later X and later Y observations.
        xs = torch.where((roles == 0) & ~static)[0]
        ys = torch.where((roles == 1) & ~static)[0]
        for a in torch.unique(ids[xs]):
            xi = xs[ids[xs] == a]
            for b in torch.unique(ids[ys]):
                yi = ys[ids[ys] == b]
                yi = yi[times[yi].argsort(stable=True)]
                blocks, counts = [], []
                for nodes in yi.split(self.chunk_size):
                    sums, numbers = [], []
                    for sources in xi.split(self.chunk_size):
                        def features(x, y, tx, ty, ex, ey):
                            gap = ty[:, None] - tx[None, :]
                            legal = gap >= 0
                            shape = gap.shape
                            pair = torch.cat((x[None, :, None].expand(*shape, 1),
                                y[:, None, None].expand(*shape, 1),
                                self.delta_time(gap.clamp_min(0)),
                                ex.expand(*shape, -1), ey.expand(*shape, -1)), -1)
                            encoded = self.pair_encoder(pair)
                            return (encoded * legal[..., None]).sum(1)
                        args = (values[sources], values[nodes], times[sources], times[nodes], identity[a], identity[b])
                        sums.append(checkpoint(features, *args, use_reentrant=False) if (
                            self.checkpoint_statistics and self.training and torch.is_grad_enabled()) else features(*args))
                        numbers.append((times[sources][None] <= times[nodes, None]).sum(1))
                    blocks.append(torch.stack(sums).sum(0))
                    counts.append(torch.stack(numbers).sum(0))
                tables[(int(a), int(b))] = PairFeatureTable(times[yi],
                    torch.cat(blocks).cumsum(0), torch.cat(counts).cumsum(0))
        return tables

    def evaluate(self, table, cutoffs):
        """Per-pair log A [heads, cutoffs], plus supported [heads, cutoffs]."""
        degree = torch.searchsorted(table.times.contiguous(), cutoffs.contiguous(), right=True)
        index = (degree - 1).clamp_min(0)
        sums = torch.where((degree > 0)[:, None], table.prefix[index], 0.)
        count = torch.where(degree > 0, table.counts[index], 0)
        mean = sums / count.clamp_min(1)[:, None]
        count_feature = count.to(mean.dtype).log1p()[:, None]
        score = F.logsigmoid(self.matrix_head(torch.cat((mean, count_feature), -1))).T
        supported = (count > 0)[None].expand(self.heads, -1)
        # No pairs means unknown relation: neutral A=1, not a fabricated zero edge.
        return torch.where(supported, score, 0.), supported

    def log_matrix(self, tables, cutoffs, x_ids, y_ids):
        """Materialize compact [cutoffs, heads, Y variables, X variables].

        Axes are explicitly supplied IDs, not raw column offsets. All receivers
        at the same cutoff share this variable matrix; node edges only look it up.
        """
        if not len(x_ids) or not len(y_ids):
            shape = (len(cutoffs), self.heads, len(y_ids), len(x_ids))
            return cutoffs.new_zeros(shape), torch.zeros(shape, dtype=torch.bool, device=cutoffs.device)
        rows, supports = [], []
        for b in y_ids:
            columns, known = [], []
            for a in x_ids:
                table = tables.get((int(a), int(b)))
                if table is None:
                    score = cutoffs.new_zeros(self.heads, len(cutoffs))
                    support = torch.zeros_like(score, dtype=torch.bool)
                else:
                    score, support = self.evaluate(table, cutoffs)
                columns.append(score.T)
                known.append(support.T)
            rows.append(torch.stack(columns, -1))
            supports.append(torch.stack(known, -1))
        return torch.stack(rows, -2), torch.stack(supports, -2)

    def matrix(self, tables, cutoffs, x_ids, y_ids):
        """Return positive A and support mask, both [cutoffs, heads, Y, X]."""
        log_a, supported = self.log_matrix(tables, cutoffs, x_ids, y_ids)
        return log_a.exp(), supported


class RoutedAttention(nn.Module):
    """Standard SDPA; variable-matrix log prior enters BEFORE the only V aggregation."""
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
                # Actual variable matrix, then node-to-variable lookup. A does not
                # vary by source timestamp; delta enters its generator only.
                x_ids = torch.unique(mids[~static], sorted=True)
                y_ids = torch.unique(receivers, sorted=True)
                if len(x_ids):
                    log_a, _ = estimator.log_matrix(tables, times, x_ids, y_ids)
                    row = torch.searchsorted(y_ids, receivers)
                    selected = log_a[torch.arange(len(times), device=times.device), :, row, :]
                    dynamic = torch.where(~static)[0]
                    col = torch.searchsorted(x_ids, mids[dynamic])
                    prior = selected[:, :, col].permute(1, 0, 2)
                    bias = bias.index_copy(2, dynamic, prior)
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
        self.relation = NeuralRelationMatrix(hid_dim, num_heads, receiver_chunk_size, checkpoint_messages)
        options = (hid_dim, num_heads, dropout, receiver_chunk_size, attention_backend)
        self.fusion, self.query_y, self.query_x = (RoutedAttention(*options) for _ in range(3))
        self.readout = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.SiLU(), nn.Linear(hid_dim, 1))

    def protocol(self):
        return dict(architecture='DecayMPGNN v2 neural relation matrix',
            node_encoding='Linear([value || fixed standard sin/cos(real time)]) + variable embedding',
            node_type='role and static/dynamic embeddings in memory, messages and Q/K/V',
            within='separate X and Y causal MPGNN; cross-variable edges enabled in BOTH',
            memory='shared GRU-D-inspired decay memory; independent per-variable states',
            relation='shared pair MLP([x,y,sin/cos(delta),E_x,E_y]) -> prefix mean -> per-head sigmoid matrix',
            relation_matrix='[B,H,V_Y,V_X] at forecast origin; prefix A(t) for historical receivers',
            relation_lookup='same variable-pair element for all source nodes; no edge Gaussian/lag kernel',
            relation_inputs='historical dynamic raw X/Y only; no future X or Y labels',
            fusion='X->Y SDPA with additive log prior; zero K/V null slot; no output-level matrix fusion',
            decoder='Y memory then X memory; source_time <= query_time; independent target queries',
            static='earliest available baseline only; no decay, temporal update or lag estimation',
            include_future_x=self.include_future_x, static_var_indices=torch.where(self.is_static)[0].tolist(),
            no_top_k=True, auxiliary_loss=False, prefix_causal=True,
            parameter_count=sum(p.numel() for p in self.parameters()),
            time_units='unchanged dataset-provided timestamps',
            complexity='pairwise MPGNN and neural X/Y features; two-axis pair chunks; causal prefix sums')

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
            tables = self.relation.build(val, tt, vi, role, static, self.variable.weight)
            x = (role == 0) | (role == 2)
            y = ~x
            fused = self.fusion(h[y], h[x], tt[y], tt[x], vi[y], vi[x], types[y], types[x],
                                static[x], self.relation, tables)
            target_ids, target_times = ids[b, dst], times[b, dst]
            query = self.time(target_times) + self.variable(target_ids)
            query_types = self.node_type(torch.ones_like(target_ids))
            query = self.query_y(query, fused, target_times, tt[y], target_ids, vi[y],
                                 query_types, types[y], static[y])
            query = self.query_x(query, h[x], target_times, tt[x], target_ids, vi[x],
                                 query_types, types[x], static[x], self.relation, tables)
            output[b, dst] = self.readout(query).squeeze(-1)
        return output[..., None]

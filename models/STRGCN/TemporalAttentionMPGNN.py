"""Variable-local causal temporal attention, then late variable identity + MPNN."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .CausalGraphMPGNN import CausalGraphMPGNN


class VariableTemporalAttention(nn.Module):
    """Input is z=Wx*x+phi(t); Q/K/V see neither variable nor role embeddings.

    Each batch row is ONE variable of ONE sample. No null source is needed:
    every valid receiver has itself as a valid source, including timestamp ties.
    """
    def __init__(self, dim, heads, dropout, chunk_size, score_budget,
                 backend='sdpa', checkpoint_attention=False):
        super().__init__()
        self.heads, self.head_dim = heads, dim//heads
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.backend, self.checkpoint_attention = backend, checkpoint_attention
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, z, times, valid, static):
        if not z.shape[0] or not z.shape[1]:
            return z
        def split(x):
            return x.reshape(*x.shape[:2], self.heads, self.head_dim).transpose(1, 2)
        q, k, v = (split(op(z)) for op in (self.q, self.k, self.v))
        chunk = min(self.chunk_size, max(1, self.score_budget//max(
            1, len(z)*self.heads*z.shape[1])))
        outputs = []
        for start in range(0, z.shape[1], chunk):
            stop = min(start+chunk, z.shape[1])
            legal = valid[:, None, :] & (times[:, None, :] <= times[:, start:stop, None])
            # Padding queries are discarded; give them valid sources to avoid
            # all-masked softmax rows in both reference and SDPA implementations.
            legal = torch.where(valid[:, start:stop, None], legal, valid[:, None, :])
            def attend(qq, kk, vv, mask):
                if self.backend == 'sdpa':
                    return F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask[:, None], dropout_p=0.)
                scores = (qq@kk.transpose(-1, -2)/math.sqrt(self.head_dim))
                return scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)@vv
            args = (q[:, :, start:stop], k, v, legal)
            message = checkpoint(attend, *args, use_reentrant=False) if (
                self.checkpoint_attention and self.training and torch.is_grad_enabled()) else attend(*args)
            message = message.transpose(1, 2).reshape(len(z), stop-start, -1)
            original = z[:, start:stop]
            updated = original+self.dropout(self.out(message))
            updated = updated+self.dropout(self.ffn(self.norm(updated)))
            active = valid[:, start:stop] & ~static[:, start:stop]
            outputs.append(torch.where(active[..., None], updated, original))
        return torch.cat(outputs, 1)


class LateVariablePrefixMPGNN(nn.Module):
    """Concatenated [temporal h, variable E] input; linear-time legal mean.

    Input width is 2D, message/output width stays D. Never expands edges by D.
    The residual projection also retains identity when there are no X sources.
    """
    def __init__(self, dim, dropout):
        super().__init__()
        self.lag_strength, self.lag_bandwidth_bins = 0., 1.
        self.source_norm = nn.LayerNorm(2*dim)
        self.message = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.receiver_norm = nn.LayerNorm(2*dim)
        self.update = nn.Sequential(nn.Linear(3*dim, 2*dim), nn.SiLU(), nn.Linear(2*dim, dim))
        self.residual = nn.Linear(2*dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, x, yt, xt, yvalid, historical_x, ytypes, xtypes):
        base = self.residual(y)
        if not x.shape[1] or not y.shape[1]:
            return base
        x_context = x+F.pad(xtypes, (0, xtypes.shape[-1]))
        y_context = y+F.pad(ytypes, (0, ytypes.shape[-1]))
        messages = self.message(self.source_norm(x_context))
        messages = torch.where(historical_x[..., None], messages, 0.)
        prefix = F.pad(messages.cumsum(1), (0, 0, 1, 0))
        count = F.pad(historical_x.long().cumsum(1), (1, 0))
        degree = torch.searchsorted(xt.contiguous(), yt.contiguous(), right=True)
        rows = torch.arange(len(y), device=y.device)[:, None]
        n = count[rows, degree]
        mean = prefix[rows, degree]/n.clamp_min(1)[..., None]
        update = self.update(torch.cat((self.receiver_norm(y_context), mean), -1))
        return torch.where((yvalid & (n>0))[..., None], base+self.dropout(update), base)


class TemporalAttentionMPGNN(CausalGraphMPGNN):
    def __init__(self, *args, use_time_decay=False, use_dcf_lag=False, **kwargs):
        if use_time_decay or use_dcf_lag:
            raise ValueError('TemporalAttentionMPGNN requires time decay and DCF off')
        super().__init__(*args, use_time_decay=False, use_dcf_lag=False, **kwargs)
        # Replace the inherited concatenation encoder: feature attention gets
        # exactly scalar projection + existing fixed sine time, no variable ID.
        self.encoder = nn.Linear(1, self.hid_dim, bias=False)
        self.fusion = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)
        self.x_memory = nn.Linear(2*self.hid_dim, self.hid_dim)

    def build_feature_layers(self, depth, options, time_decay):
        return nn.ModuleList([nn.ModuleDict({role: VariableTemporalAttention(**options)
                                            for role in ('x', 'y')}) for _ in range(depth)])

    def encode_nodes(self, values, times, ids, static):
        return self.encoder(values[..., None])+self.time(times)*(~static)[..., None]

    def encode_features(self, h, t, valid, types, static, var, values):
        # Transfer only scheduling metadata, once. Values/features stay on the
        # selected device. Group by sample+variable, not all variables in a role.
        group_ids, group_valid = var.detach().cpu().tolist(), valid.detach().cpu().tolist()
        buckets = {}
        width = h.shape[1]
        for row, (ids, mask) in enumerate(zip(group_ids, group_valid)):
            by_variable = {}
            for slot, (vid, active) in enumerate(zip(ids, mask)):
                if active:
                    by_variable.setdefault(vid, []).append(row*width+slot)
            for positions in by_variable.values():
                # Bucketing bounds padding length below 2x each real length,
                # avoiding a dense variable inflating every sparse variable.
                key = (row % 2, (len(positions)-1).bit_length())
                buckets.setdefault(key, []).append(positions)
        if not buckets:
            return h
        # X/Y have independent parameters; variables within each role share
        # parameters but never exchange observations in temporal attention.
        indices, outputs = [], []
        for (role, _), groups in buckets.items():
            length = max(map(len, groups))
            index = torch.tensor([g+[0]*(length-len(g)) for g in groups], device=h.device)
            mask = torch.arange(length, device=h.device)[None] < torch.tensor(
                list(map(len, groups)), device=h.device)[:, None]
            z, times, fixed = h.flatten(0, 1)[index], t.flatten()[index], static.flatten()[index]
            for layer in self.layers:
                z = layer[('x', 'y')[role]](z, times, mask, fixed)
            indices.append(index[mask])
            outputs.append(z[mask])
        return h.flatten(0, 1).index_copy(0, torch.cat(indices), torch.cat(outputs)).reshape_as(h)

    def fuse_features(self, hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                      lag, yvar, xvar):
        y = torch.cat((hy, self.variable(yvar)), -1)
        x = torch.cat((hx, self.variable(xvar)), -1)
        fused = self.fusion(y, x, yt, xt, yv, historical_x, ytypes, xtypes)
        return fused, self.x_memory(x)

    def protocol(self):
        result = super().protocol()
        result.update(architecture='variable-local temporal attention + late variable concatenation + mean MPGNN',
            feature_operator='per-variable QKV attention on Wx*x+fixed_sine(t); causal real timestamps; no variable/role embeddings in QKV',
            feature_parameter_sharing=False, feature_attention=True, feature_depth=len(self.layers),
            feature_grouping='one sample and one variable per temporal sequence; independent X/Y parameters',
            variable_embedding_scope='after temporal attention: concatenate into message/update inputs and X query memory projection',
            mpgnn_input_width=2*self.hid_dim, mpgnn_message_width=self.hid_dim,
            mpgnn_operator_count=1, query_attention_blocks=2, fusion_aggregation='mean',
            attention_layout='per-variable padded temporal sequences; receiver-chunked SDPA; directed prefix-mean fusion',
            checkpoint_scope='temporal feature and query attention', parameter_count=sum(p.numel() for p in self.parameters()))
        return result

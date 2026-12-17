"""Variable gate -> state/time-dependent node gate -> two arithmetic means."""
from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .TimeGapGraph import FixedSineTime


class LateVariableHierarchicalMeanMPGNN(nn.Module):
    def __init__(self, original, dim, num_vars, chunk_size=256, score_budget=4194304,
                 checkpoint_aggregation=True, preserve_rng=True):
        super().__init__()
        if min(num_vars, chunk_size, score_budget) < 1 or dim % 2:
            raise ValueError('Positive sizes and an even hidden dimension are required')
        for name in ('source_norm', 'message', 'receiver_norm', 'update', 'residual', 'dropout'):
            setattr(self, name, getattr(original, name))
        self.num_vars, self.dim = num_vars, dim
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.checkpoint_aggregation = checkpoint_aggregation
        self.lag_strength, self.lag_bandwidth_bins = 0., 1.
        self.register_buffer('frequency', FixedSineTime(dim).frequency.clone())
        with torch.random.fork_rng(devices=[]) if preserve_rng else nullcontext():
            self.variable_q = nn.Linear(dim, dim, bias=False)
            self.variable_k = nn.Linear(dim, dim, bias=False)
            self.node_q = nn.Linear(2*dim, dim, bias=False)
            self.node_k = nn.Linear(2*dim, dim, bias=False)
            nn.init.zeros_(self.variable_q.weight)
            nn.init.zeros_(self.node_q.weight)
        self.variable_bias = nn.Parameter(torch.zeros(()))
        self.node_bias = nn.Parameter(torch.zeros(()))
        self.gap_weight = nn.Parameter(torch.zeros(dim))

    def _aggregate(self, q, k, messages, vq, vk, qt, st, valid, source_ids, source_static=None):
        legal = valid[:, None, :] & (st[:, None, :] <= qt[:, :, None])
        # g_uv is shared across all observations of the same variable pair.
        index = source_ids[:, None, :].expand_as(legal)
        variable_gate = torch.sigmoid(vq @ vk.transpose(-1, -2)/math.sqrt(self.dim)+self.variable_bias).gather(2,index)
        # Exact w^T phi(qt-st), using trig identities to avoid [B,Q,S,D].
        qp, sp = qt[..., None]*self.frequency, st[..., None]*self.frequency
        qs, qc, ss, sc = qp.sin(), qp.cos(), sp.sin(), sp.cos()
        ws, wc = self.gap_weight[0::2], self.gap_weight[1::2]
        time_score = qs @ (sc*ws+ss*wc).transpose(-1, -2) + qc @ (sc*wc-ss*ws).transpose(-1, -2)
        if source_static is not None:
            time_score = torch.where(source_static[:,None,:], 0., time_score)
        node_gate = torch.sigmoid(q @ k.transpose(-1, -2)/math.sqrt(self.dim)+time_score+self.node_bias)
        # n_iv counts ALL legal nodes of variable v; K_i counts nonempty variables.
        counts = q.new_zeros(len(q), q.shape[1], self.num_vars).scatter_add(2, index, legal.to(q.dtype))
        degree = counts.gather(2, index).clamp_min(1)
        variables = (counts > 0).sum(-1, keepdim=True).clamp_min(1)
        weights = variable_gate*node_gate*legal / degree / variables
        return weights @ messages

    def forward(self, y, x, yt, xt, yvalid, source_valid, ytypes, xtypes, yvar, xvar, source_static=None):
        base = self.residual(y)
        if not y.shape[1] or not x.shape[1]:
            return base
        qi, si = torch.where(yvalid.any(0))[0], torch.where(source_valid.any(0))[0]
        if not len(qi) or not len(si):
            self.dropout(torch.zeros_like(base))
            return base+sum(p.sum()*0 for p in self.parameters())
        valid = source_valid[:, si]
        receiver = self.receiver_norm(y[:, qi]+F.pad(ytypes[:, qi], (0, self.dim)))
        source = self.source_norm(x[:, si]+F.pad(xtypes[:, si], (0, self.dim)))
        source = torch.where(valid[..., None], source, 0.)
        messages = torch.where(valid[..., None], self.message(source), 0.)
        q, k = self.node_q(receiver), self.node_k(source)
        # Identity is the explicitly concatenated variable embedding, not state/type.
        vq = self.variable_q(y[:, qi, self.dim:])
        ids = xvar[:, si]
        # Collapse repeated copies of the same identity before variable matching.
        # This table contains embeddings only, never averaged observation states.
        raw_keys = self.variable_k(x[:, si, self.dim:])*valid[...,None]
        n = q.new_zeros(len(y),self.num_vars).scatter_add(1,ids,valid.to(q.dtype))
        vk = q.new_zeros(len(y),self.num_vars,self.dim).scatter_add(1,
            ids[...,None].expand_as(raw_keys),raw_keys)/n.clamp_min(1)[...,None]
        qt = torch.where(yvalid[:, qi], yt[:, qi], 0.)
        st = torch.where(valid, xt[:, si], 0.)
        earliest = st.masked_fill(~valid, float('inf')).amin(1)
        active = yvalid[:, qi] & (qt >= earliest[:, None])
        # Include variable-count tables in the per-chunk memory budget too.
        chunk = min(self.chunk_size, max(1, self.score_budget//max(1, len(y)*(len(si)+self.num_vars))))
        summaries = []
        for start in range(0, len(qi), chunk):
            stop = min(start+chunk, len(qi))
            inputs = (q[:, start:stop], k, messages, vq[:, start:stop], vk,
                qt[:, start:stop], st, valid, ids,
                source_static[:,si] if source_static is not None else None)
            summary = checkpoint(self._aggregate, *inputs, use_reentrant=False) if (
                self.checkpoint_aggregation and self.training and torch.is_grad_enabled()
            ) else self._aggregate(*inputs)
            summaries.append(summary)
        summary = torch.cat(summaries, 1)
        delta = self.update(torch.cat((receiver, summary), -1))
        full_delta = base.new_zeros(base.shape).index_copy(1, qi, delta)
        full_active = yvalid.new_zeros(yvalid.shape).index_copy(1, qi, active)
        return torch.where(full_active[..., None], base+self.dropout(full_delta), base)

"""Attention replaces only the late-identity MPGNN's legal-source mean."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class LateVariableAttentionMPGNN(nn.Module):
    def __init__(self, original, dim, chunk_size=256, score_budget=4194304,
                 backend='sdpa', checkpoint_aggregation=True, preserve_rng=True):
        super().__init__()
        if min(chunk_size, score_budget) < 1 or backend not in ('sdpa', 'reference'):
            raise ValueError('Invalid attention aggregation execution options')
        # Reuse every original message/update/residual module and its weights.
        for name in ('source_norm', 'message', 'receiver_norm', 'update', 'residual', 'dropout'):
            setattr(self, name, getattr(original, name))
        self.lag_strength, self.lag_bandwidth_bins = 0., 1.
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.backend = backend
        self.checkpoint_aggregation = checkpoint_aggregation
        # Preserve the shared model's initialization and subsequent RNG stream.
        with torch.random.fork_rng(devices=[]) if preserve_rng else nullcontext():
            self.q = nn.Linear(2*dim, dim, bias=False)
            self.k = nn.Linear(2*dim, dim, bias=False)
            nn.init.zeros_(self.q.weight)  # Uniform over real legal neighbors.

    def _attend(self, q, k, v, qt, xt, valid):
        legal = valid[:, None, :] & (xt[:, None, :] <= qt[:, :, None])
        # Null is used only for empty rows, never competes with real neighbors.
        allowed = torch.cat((legal, ~legal.any(-1, keepdim=True)), -1)
        if self.backend == 'sdpa':
            return F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None],
                attn_mask=allowed[:, None], dropout_p=0.).squeeze(1)
        scores = q @ k.transpose(-1, -2) / q.shape[-1]**.5
        return scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v

    def forward(self, y, x, yt, xt, yvalid, historical_x, ytypes, xtypes):
        base = self.residual(y)
        if not y.shape[1] or not x.shape[1]:
            return base
        # Drop columns unused by EVERY sample before projections/attention.
        # For X->Y this also removes known-future X columns. Two small index
        # compactions avoid work on role-packer padding, not per-edge Python work.
        qi = torch.where(yvalid.any(0))[0]
        si = torch.where(historical_x.any(0))[0]
        if not len(qi) or not len(si):
            # Match the original padded-empty path's dropout RNG consumption
            # and zero gradients (rather than None) for inactive parameters.
            self.dropout(torch.zeros_like(base))
            zero = sum(p.sum()*0 for p in self.parameters())
            return base+zero
        receiver = self.receiver_norm(y[:, qi] + F.pad(ytypes[:, qi], (0, ytypes.shape[-1])))
        source = self.source_norm(x[:, si] + F.pad(xtypes[:, si], (0, xtypes.shape[-1])))
        source_valid = historical_x[:, si]
        source = torch.where(source_valid[..., None], source, 0.)
        messages = self.message(source)
        messages = torch.where(source_valid[..., None], messages, 0.)
        q, k = self.q(receiver), self.k(source)
        k, v = F.pad(k, (0, 0, 0, 1)), F.pad(messages, (0, 0, 0, 1))
        qt, st = yt[:, qi], xt[:, si]
        earliest = st.masked_fill(~source_valid, float('inf')).amin(1)
        active = yvalid[:, qi] & (qt >= earliest[:, None])
        chunk = min(self.chunk_size, max(1,
            self.score_budget // max(1, len(y)*(len(si)+1))))
        summaries = []
        for start in range(0, len(qi), chunk):
            stop = min(start+chunk, len(qi))
            args = (q[:, start:stop], k, v, qt[:, start:stop], st, source_valid)
            # Recompute masks INSIDE checkpoint: backward does not retain the
            # union of all chunks' B*Q*S masks. Saved inputs are node tensors.
            summary = checkpoint(self._attend, *args, use_reentrant=False) if (
                self.checkpoint_aggregation and self.training and torch.is_grad_enabled()
            ) else self._attend(*args)
            summaries.append(summary)
        summary = torch.cat(summaries, 1)
        delta = self.update(torch.cat((receiver, summary), -1))
        # Preserve the mean operator's full-shape dropout RNG assignment even
        # when globally padded query columns were compacted above.
        full_delta = base.new_zeros(base.shape).index_copy(1, qi, delta)
        full_active = yvalid.new_zeros(yvalid.shape).index_copy(1, qi, active)
        return torch.where(full_active[..., None], base+self.dropout(full_delta), base)

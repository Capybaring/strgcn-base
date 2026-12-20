"""Variable-first query decoding with gates shared with the corresponding MPGNN.

Original query Q/K produce node sigmoid gates. Means divide by legal node and
nonempty variable counts, never gate sums. No extra trainable parameters.
"""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class HierarchicalQuery(nn.Module):
    def __init__(self, original, checkpoint_aggregation=True):
        super().__init__()
        for name in ('norm', 'q', 'k', 'v', 'out', 'ffn_norm', 'ffn', 'dropout'):
            setattr(self, name, getattr(original, name))
        for name in ('heads', 'head_dim', 'chunk_size', 'score_budget', 'backend'):
            setattr(self, name, getattr(original, name))
        self.rate = original.rate
        self.checkpoint_attention = checkpoint_aggregation

    def split(self, x):
        return x.reshape(*x.shape[:2], self.heads, self.head_dim).transpose(1, 2)

    def _aggregate(self, q, k, v, vq, vk, variable_bias, qt, st, valid, source_ids):
        legal = valid[:, None, :] & (st[:, None, :] <= qt[:, :, None])
        index = source_ids[:, None, :].expand_as(legal)
        counts = q.new_zeros(len(q), q.shape[2], len(vk)).scatter_add(
            2, index, legal.to(q.dtype))
        node_count = counts.gather(2, index).clamp_min(1)
        variable_count = (counts > 0).sum(-1, keepdim=True).clamp_min(1)
        # Identity projections and bias belong to within_y or fusion, not this module.
        relation = torch.sigmoid(vq @ vk.T / math.sqrt(vq.shape[-1]) + variable_bias)
        variable_gate = relation.gather(2, index)
        node_gate = torch.sigmoid(q @ k.transpose(-1, -2) / math.sqrt(self.head_dim))
        weights = (variable_gate * legal / node_count / variable_count)[:, None] * node_gate
        return weights @ v, legal.any(-1)

    def forward(self, query, memory, qt, mt, qvalid, mvalid, qtypes, mtypes,
                source_static, query_ids, source_ids, identity, relation):
        if not query.shape[1] or not memory.shape[1]:
            return query
        qi, si = torch.where(qvalid.any(0))[0], torch.where(mvalid.any(0))[0]
        if not len(qi) or not len(si):
            return query
        original = query[:, qi]
        qv, sv = qvalid[:, qi], mvalid[:, si]
        # Padded values/IDs/times must not enter any projection or count.
        receiver = torch.where(qv[..., None], original + qtypes[:, qi], 0.)
        source = torch.where(sv[..., None], memory[:, si] + mtypes[:, si], 0.)
        q = self.split(self.q(self.norm(receiver)))
        source = self.norm(source)
        k, v = self.split(self.k(source)), self.split(self.v(source))
        target_ids = torch.where(qv, query_ids[:, qi], 0)
        ids = torch.where(sv, source_ids[:, si], 0)
        vq = relation.variable_q(identity(target_ids))
        vk = relation.variable_k(identity.weight)
        query_t, source_t = torch.where(qv, qt[:, qi], 0.), torch.where(sv, mt[:, si], 0.)
        # Pair scores are scalar; no [B,Q,S,D] tensor. Checkpoint recomputes masks/counts.
        chunk = min(self.chunk_size, max(1, self.score_budget // max(
            1, len(query) * (self.heads * len(si) + len(vk)))))
        outputs = []
        for start in range(0, len(qi), chunk):
            stop = min(start + chunk, len(qi))
            args = (q[:, :, start:stop], k, v, vq[:, start:stop], vk,
                    relation.variable_bias, query_t[:, start:stop], source_t, sv, ids)
            message, active = checkpoint(self._aggregate, *args, use_reentrant=False) if (
                self.checkpoint_attention and self.training and torch.is_grad_enabled()
            ) else self._aggregate(*args)
            message = message.transpose(1, 2).reshape(len(query), stop-start, -1)
            before = original[:, start:stop]
            updated = before + self.dropout(self.out(message))
            updated = updated + self.dropout(self.ffn(self.ffn_norm(updated)))
            outputs.append(torch.where((qv[:, start:stop] & active)[..., None], updated, before))
        return query.index_copy(1, qi, torch.cat(outputs, 1))

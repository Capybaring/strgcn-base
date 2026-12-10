"""One-pass, same-variable time graphs with signed interval edge features.

Groups are sample/variable/segment triples, packed in length buckets by the
caller. Only scalar time bases and head scores are formed per edge; never a
pairwise hidden-channel message tensor. The output is one hidden vector/group.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class VariableTemporalGraph(nn.Module):
    def __init__(self, dim, heads, dropout, chunk_size, score_budget,
                 checkpoint_messages=False):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.checkpoint_messages = checkpoint_messages
        self.norm = nn.LayerNorm(dim)
        # Fixed-size signed/Fourier bases allow non-monotone time relations.
        self.edge = nn.Linear(6, heads, bias=False)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def interval_features(gap):
        bounded = gap / (1 + gap.abs())
        return torch.stack((bounded, bounded.abs(),
                            torch.sin(math.pi*gap), torch.cos(math.pi*gap),
                            torch.sin(4*math.pi*gap), torch.cos(4*math.pi*gap)), -1)

    def forward(self, nodes, times, valid):
        if not nodes.shape[1]:
            return nodes.sum(1)
        groups, length, dim = nodes.shape
        clean = torch.where(valid[..., None], nodes, 0.)
        times = torch.where(valid, times, 0.)
        value = self.value(self.norm(clean)).reshape(
            groups, length, self.heads, self.head_dim).transpose(1, 2)
        chunk = min(self.chunk_size, max(1, self.score_budget //
                    max(1, groups*length*max(self.heads, 6))))
        summaries = []
        for start in range(0, length, chunk):
            stop = min(start+chunk, length)
            def aggregate(receiver, receiver_t, receiver_valid, vv, source_t, source_valid):
                gap = receiver_t[:, :, None] - source_t[:, None, :]
                scores = self.edge(self.interval_features(gap)).permute(0, 3, 1, 2)
                scores = scores.masked_fill(~source_valid[:, None, None, :], -torch.inf)
                # Null is available only for entirely empty groups.
                null = scores.new_zeros(groups, self.heads, receiver.shape[1], 1)
                null = null.masked_fill(source_valid.any(-1)[:, None, None, None], -torch.inf)
                weights = torch.cat((scores, null), -1).softmax(-1)
                message = (weights @ F.pad(vv, (0, 0, 0, 1))).transpose(1, 2).reshape(
                    groups, receiver.shape[1], dim)
                updated = receiver + self.dropout(self.out(message))
                updated = updated + self.dropout(self.ffn(self.ffn_norm(updated)))
                return torch.where(receiver_valid[..., None], updated, 0.).sum(1)
            inputs = (clean[:, start:stop], times[:, start:stop], valid[:, start:stop],
                      value, times, valid)
            summaries.append(checkpoint(aggregate, *inputs, use_reentrant=False) if (
                self.checkpoint_messages and self.training and torch.is_grad_enabled()) else aggregate(*inputs))
        return torch.stack(summaries).sum(0) / valid.sum(1).clamp_min(1)[:, None]

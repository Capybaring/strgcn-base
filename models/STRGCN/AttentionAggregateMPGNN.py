"""Replace only the legal-source mean in an MPGNN by learned attention weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class AttentionAggregateMPGNN(nn.Module):
    def __init__(self, original, dim, backend='sdpa', checkpoint_messages=False):
        super().__init__()
        # Reuse actual modules, preserving all common initial weights and names.
        self.source_norm, self.message = original.source_norm, original.message
        self.receiver_norm, self.update = original.receiver_norm, original.update
        self.dropout = original.dropout
        self.chunk_size, self.score_budget = original.chunk_size, original.score_budget
        self.lag_strength, self.lag_bandwidth_bins = 0., 1.
        self.backend, self.checkpoint_messages = backend, checkpoint_messages
        self.q, self.k = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        # Zero Q and nonzero K: exactly uniform at initialization, but Q has a
        # gradient. Zeroing both would leave both projections unable to learn.
        nn.init.zeros_(self.q.weight)

    def forward(self, y, x, yt, xt, yvalid, historical_x, ytypes, xtypes,
                lag=None, yvar=None, xvar=None):
        if lag is not None:
            raise ValueError('Attention aggregation ablation does not combine with DCF')
        if not x.shape[1] or not y.shape[1]:
            return y
        source = self.source_norm(x+xtypes)
        receiver = self.receiver_norm(y+ytypes)
        messages = self.message(source)
        messages = torch.where(historical_x[..., None], messages, 0.)
        q, k = self.q(receiver), self.k(source)
        k, v = F.pad(k, (0, 0, 0, 1)), F.pad(messages, (0, 0, 0, 1))
        groups, sources = x.shape[:2]
        chunk = min(self.chunk_size, max(1, self.score_budget//max(1, groups*(sources+1))))
        summaries, active_rows = [], []
        for start in range(0, y.shape[1], chunk):
            stop = min(start+chunk, y.shape[1])
            legal = historical_x[:, None, :] & (xt[:, None, :] <= yt[:, start:stop, None])
            active = legal.any(-1)
            bias = y.new_zeros(groups, stop-start, sources).masked_fill(~legal, -torch.inf)
            # Real neighbors sum to one. Null is enabled ONLY for empty rows.
            null = y.new_zeros(groups, stop-start, 1).masked_fill(active[..., None], -torch.inf)
            bias = torch.cat((bias, null), -1)
            def attend(qq, kk, vv, mask):
                if self.backend == 'sdpa':
                    return F.scaled_dot_product_attention(qq[:, None], kk[:, None], vv[:, None],
                        attn_mask=mask[:, None], dropout_p=0.).squeeze(1)
                scores = qq@kk.transpose(-1,-2)/math.sqrt(qq.shape[-1]) + mask
                return scores.softmax(-1)@vv
            inputs = (q[:, start:stop], k, v, bias)
            summaries.append(checkpoint(attend, *inputs, use_reentrant=False) if (
                self.checkpoint_messages and self.training and torch.is_grad_enabled()) else attend(*inputs))
            active_rows.append(active)
        summary = torch.cat(summaries, 1)
        update = self.update(torch.cat((receiver, summary), -1))
        active = yvalid & torch.cat(active_rows, 1)
        return torch.where(active[..., None], y+self.dropout(update), y)

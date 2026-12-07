"""Two causal role-directed stages: QKV + linear gap bias, or legacy pair MLP."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class FixedSineTime(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('frequency', torch.exp(torch.arange(0, dim, 2).float()
                             * (-math.log(10000.) / dim)))

    def forward(self, times, valid=None):
        phase = times[..., None] * self.frequency
        result = torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)
        return result if valid is None else result * valid[..., None]


class TimeGapGraphLayer(nn.Module):
    """Selectable QK/sqrt(d)+Linear(gap), or legacy concatenation GAT scoring.

    Split the first affine map exactly into receiver/source/gap contributions,
    avoiding materializing concatenated N-by-N-by-2D edge tensors. Process
    receiver chunks; checkpoint pair activations during training.
    """
    def __init__(self, dim, heads, dropout, ffn_multiplier, stage, chunk_size=64,
                 edge_dim=8, checkpoint_attention=True, use_bias=True, use_norm=True,
                 score_mode='pair_mlp'):
        super().__init__()
        if score_mode not in ('pair_mlp', 'dot_linear'):
            raise ValueError('score_mode must be pair_mlp or dot_linear')
        self.score_mode = score_mode
        self.num_heads, self.head_dim = heads, dim // heads
        self.stage, self.chunk_size = stage, chunk_size
        self.edge_dim, self.checkpoint_attention = edge_dim, checkpoint_attention
        self.use_variable_bias = self.use_time_bias = False
        self.norm_attention = nn.LayerNorm(dim) if use_norm else nn.Identity()
        self.norm_ffn = nn.LayerNorm(dim) if use_norm else nn.Identity()
        if score_mode == 'pair_mlp':
            self.edge_receiver = nn.Linear(dim, heads * edge_dim, bias=use_bias)
            self.edge_source = nn.Linear(dim, heads * edge_dim, bias=False)
            self.edge_gap = nn.Linear(1, heads * edge_dim, bias=False)
            self.edge_score = nn.Parameter(torch.empty(heads, edge_dim))
            nn.init.xavier_uniform_(self.edge_score)
        else:
            self.query = nn.Linear(dim, dim, bias=use_bias)
            self.key = nn.Linear(dim, dim, bias=use_bias)
            # A per-head intercept cancels in neighbor softmax; omit it.
            self.gap_bias = nn.Linear(1, heads, bias=False)
            nn.init.zeros_(self.gap_bias.weight)
        self.value = nn.Linear(dim, dim, bias=use_bias)
        self.out_proj = nn.Linear(dim, dim, bias=use_bias)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * ffn_multiplier, bias=use_bias),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * ffn_multiplier, dim, bias=use_bias))
        self.dropout = nn.Dropout(dropout)

    def groups(self, roles):
        x = (roles == 0) | (roles == 2)
        if self.stage == 'within':
            return [(torch.where(x)[0], torch.where(x)[0]),
                    (torch.where(~x)[0], torch.where(~x)[0])]
        return [(torch.where(x)[0], torch.where(~x)[0])]

    def _attend(self, q, k, v, receiver_time, source_time):
        gap = receiver_time[:, None] - source_time[None, :]
        if self.score_mode == 'dot_linear':
            scores = torch.einsum('qhd,khd->hqk', q, k) / math.sqrt(self.head_dim)
            scores = scores + self.gap_bias(gap[..., None]).permute(2, 0, 1)
        else:
            # Exact affine map of concatenation, retained for v1 reproduction.
            g = self.edge_gap(gap[..., None]).reshape(*gap.shape, self.num_heads, self.edge_dim)
            hidden = torch.nn.functional.silu(q[:, None] + k[None, :] + g)
            scores = (hidden * self.edge_score).sum(-1).permute(2, 0, 1)
        legal = gap >= 0
        active = legal.any(-1)
        scores = scores.masked_fill(~legal[None], -torch.inf)
        scores = torch.where(active[None, :, None], scores, 0)
        weights = torch.where(legal[None], scores.softmax(-1), 0)
        return torch.einsum('hqk,khd->qhd', weights, v).flatten(-2)

    def forward(self, h, times, roles):
        a = self.norm_attention(h)
        if self.score_mode == 'dot_linear':
            q = self.query(a).reshape(len(h), self.num_heads, self.head_dim)
            k = self.key(a).reshape(len(h), self.num_heads, self.head_dim)
        else:
            q = self.edge_receiver(a).reshape(len(h), self.num_heads, self.edge_dim)
            k = self.edge_source(a).reshape(len(h), self.num_heads, self.edge_dim)
        v = self.value(a).reshape(len(h), self.num_heads, self.head_dim)
        output = h.clone()
        for sources, receivers in self.groups(roles):
            if not sources.numel() or not receivers.numel():
                continue
            sources = sources[times[sources].argsort(stable=True)]
            for dst in receivers.split(self.chunk_size):
                # Exclude sources later than every receiver in this chunk.
                src = sources[times[sources] <= times[dst].max()]
                if not src.numel():
                    continue
                inputs = (q[dst], k[src], v[src], times[dst], times[src])
                message = (checkpoint(self._attend, *inputs, use_reentrant=False)
                           if self.checkpoint_attention and self.training and torch.is_grad_enabled()
                           else self._attend(*inputs))
                active = times[dst] >= times[src[0]]
                u = h[dst] + self.dropout(self.out_proj(message))
                updated = u + self.dropout(self.ffn(self.norm_ffn(u)))
                output[dst] = torch.where(active[:, None], updated, h[dst])
        return output

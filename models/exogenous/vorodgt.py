"""Simplified VoroDGT: raw ordered density -> phi -> d, eta([d,E_j]).

No reference fitting, relative/log density features, pooling, edge types or
q/k input to the density network. Reuses only the old star's temporal geometry.
"""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.STRGCN.STRGCNDirect import time_features
from models.STRGCN.TimeEmbedding import TimeEmbedding

from .voronoi_star import voronoi_star


@torch.no_grad()
def absolute_density(star, dtype):
    """Positive 1/L in fixed global-ID slots; unknown cells use sentinel zero.

    Geometry stores log(rho) for numerical arithmetic only. Phi receives rho,
    not log(rho), and no density clipping or sample normalization is applied.
    """
    rho = torch.where(star.known, star.log_rho.exp(), 0.0).to(dtype)
    if not torch.isfinite(rho).all():
        raise ValueError(
            "Absolute density exceeds model dtype; use float64 or consistent larger time units"
        )
    return rho


class VoroDGTBlock(nn.Module):
    def __init__(self, dim, heads, node_dim, chunk_size, dropout):
        super().__init__()
        self.heads, self.width = heads, dim // heads
        self.node_dim, self.chunk_size = node_dim, chunk_size
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.time_scale = nn.Parameter(torch.ones(heads))
        self.var_scale = nn.Parameter(torch.full((heads,), 0.01))
        self.eta = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.density_gate = nn.Parameter(torch.zeros(heads, self.width))
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h,
        p,
        rq,
        rk,
        ids,
        valid,
        star,
        d,
        has_density,
        variable_weight,
        use_density,
    ):
        batch, size, dim = h.shape

        def split(x):
            return x.reshape(batch, size, self.heads, -1)

        n = self.norm1(h)
        q, k, v = (split(f(n)) for f in (self.q, self.k, self.v))
        p = split(p)
        rows = torch.arange(batch, device=h.device)[:, None, None]
        blocks = []
        for start in range(0, size, self.chunk_size):
            stop = min(start + self.chunk_size, size)

            def aggregate(
                q, k, v, p, rq, rk, d, variable_weight, start=start, stop=stop
            ):
                ix = star.neighbors[:, start:stop]
                key, value = k[rows, ix], v[rows, ix]
                score = (q[:, start:stop, None] * key).sum(-1) / math.sqrt(self.width)
                score = score + self.time_scale * (
                    p[:, start:stop, None] * p[rows, ix]
                ).sum(-1)
                score = score + self.var_scale * (
                    rq[:, start:stop, None] * rk[rows, ix]
                ).sum(-1) / math.sqrt(self.node_dim)
                logits = score[..., None].expand_as(value)
                if use_density:
                    source_embedding = variable_weight[ids[rows, ix]]
                    density = d[:, start:stop, None].expand_as(source_embedding)
                    bias = self.eta(torch.cat([density, source_embedding], -1))
                    bias = bias.reshape(*ix.shape, self.heads, self.width)
                    bias = bias * has_density[:, start:stop, None, None, None]
                    logits = logits + self.density_gate * bias
                mask = star.edge_valid[:, start:stop, :, None, None]
                logits = logits.masked_fill(~mask, -torch.inf)
                logits = torch.where(mask.any(2, keepdim=True), logits, 0.0)
                alpha = logits.softmax(2) * mask
                return (alpha * value).sum(2).reshape(batch, stop - start, dim)

            args = (q, k, v, p, rq, rk, d, variable_weight)
            message = (
                checkpoint(aggregate, *args, use_reentrant=False)
                if self.training and torch.is_grad_enabled()
                else aggregate(*args)
            )
            blocks.append(message)
        h = h + self.dropout(self.out(torch.cat(blocks, 1)))
        h = h + self.dropout(self.ffn(self.norm2(h)))
        return torch.where(valid[..., None], h, 0.0)


class VoroDGT(nn.Module):
    def __init__(
        self,
        dim,
        num_vars,
        heads=4,
        node_dim=16,
        layers=2,
        chunk_size=128,
        dropout=0.0,
        use_density_encoding=True,
    ):
        super().__init__()
        if (
            min(dim, num_vars, heads, node_dim, layers, chunk_size) < 1
            or dim % 2
            or dim % heads
        ):
            raise ValueError(
                "VoroDGT requires even width divisible by heads and positive sizes"
            )
        self.num_vars, self.use_density_encoding = num_vars, use_density_encoding
        self.encoder = nn.Linear(1, dim)
        self.variable = nn.Embedding(num_vars, dim)
        self.time_embedding = TimeEmbedding(dim, "rbf")
        self.phi = nn.Sequential(
            nn.Linear(num_vars, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.relation_q, self.relation_k = (
            nn.Embedding(num_vars, heads * node_dim) for _ in range(2)
        )
        self.layers = nn.ModuleList(
            [
                VoroDGTBlock(dim, heads, node_dim, chunk_size, dropout)
                for _ in range(layers)
            ]
        )

    def forward(self, n):
        valid = n.valid.bool() & torch.isfinite(n.values) & torch.isfinite(n.times)
        times = torch.where(valid, n.times, 0.0)
        ids = torch.where(valid, n.variables, 0).long()
        values = torch.where(valid, n.values, 0.0)
        star = voronoi_star(times, ids, valid, self.num_vars)
        p = time_features(self.time_embedding, times, valid)
        h = self.encoder(values[..., None]) + self.variable(ids) + p
        h = torch.where(valid[..., None], h, 0.0)
        has_density = star.known.any(-1)
        d = torch.zeros_like(h)
        if self.use_density_encoding:
            rho = absolute_density(star, h.dtype)
            d = self.phi(rho)
            d = torch.where(has_density[..., None], d, 0.0)
        rq = self.relation_q(ids).reshape(*ids.shape, self.layers[0].heads, -1)
        rk = self.relation_k(ids).reshape_as(rq)
        for layer in self.layers:
            h = layer(
                h,
                p,
                rq,
                rk,
                ids,
                valid,
                star,
                d,
                has_density,
                self.variable.weight,
                self.use_density_encoding,
            )
        return h

"""Learned within-variable readout of irregular historical graph states."""

import torch
from torch import nn


class VariableHistoryEncoder(nn.Module):
    """One token per observed variable; no interpolation or empty-variable token.

    Inputs are one sample's actual history rows, after padding/future filtering.
    Variable identity embeddings are shared with the main model.
    """

    def __init__(self, dim, use_bias=True, use_norm=True):
        super().__init__()
        self.norm = nn.LayerNorm(dim) if use_norm else nn.Identity()
        self.encode = nn.Sequential(
            nn.Linear(dim, 2 * dim, bias=use_bias),
            nn.SiLU(),
            nn.Linear(2 * dim, dim, bias=use_bias),
        )
        self.score_content = nn.Linear(dim, dim, bias=use_bias)
        self.score_variable = nn.Linear(dim, dim, bias=False)
        self.score = nn.Linear(dim, 1, bias=False)
        self.value = nn.Linear(dim, dim, bias=use_bias)

    def forward(self, history, ids, variable_embeddings):
        variable_ids, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        if not len(ids):
            return history.new_zeros((0, history.shape[-1])), variable_ids
        u = self.encode(self.norm(history))
        scores = self.score(torch.tanh(
            self.score_content(u) + self.score_variable(variable_embeddings)
        )).squeeze(-1)
        # Stable segmented softmax, normalized separately for each variable.
        # Float32 accumulation also protects softmax on half-precision inputs.
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        scores = scores.to(dtype)
        maxima = scores.new_full((len(variable_ids),), -torch.inf)
        maxima = maxima.scatter_reduce(0, inverse, scores, reduce="amax")
        weights = (scores - maxima[inverse]).exp()
        sums = scores.new_zeros(len(variable_ids)).scatter_add(0, inverse, weights)
        weights = weights / sums[inverse]
        values = self.value(u)
        weighted = weights[:, None] * values.to(dtype)
        tokens = weighted.new_zeros((len(variable_ids), history.shape[-1]))
        tokens = tokens.scatter_add(0, inverse[:, None].expand_as(weighted), weighted)
        return tokens.to(values.dtype), variable_ids

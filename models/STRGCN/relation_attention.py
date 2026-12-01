"""Shared content/time/variable attention score packing, without a readout."""

import math

import torch
from torch.nn import functional as F


def relation_qkv(
    content_q,
    content_k,
    content_v,
    num_heads,
    *,
    time_features=None,
    time_strength=None,
    variable_u=None,
    variable_v=None,
    variable_strength=None,
):
    """Pack the same per-head additive relation biases into Q/K for SDPA.

    Content width is d_model; time features use their full width in every head;
    variable factors have width num_heads * node_dim. Only content Q is scaled
    by sqrt(d_head), so callers use SDPA scale=1.0.
    """
    head_dim = content_v.shape[-1] // num_heads

    def heads(x):
        return x.reshape(*x.shape[:-1], num_heads, -1).transpose(1, 2)

    qs = [heads(content_q) / math.sqrt(head_dim)]
    ks = [heads(content_k)]
    value = heads(content_v)
    if time_features is not None:
        times = time_features[:, None].expand(-1, num_heads, -1, -1)
        qs.append(times * time_strength[None, :, None, None])
        ks.append(times)
    if variable_u is not None:
        qs.append(heads(variable_u) * variable_strength[None, :, None, None])
        ks.append(heads(variable_v))
    query, key = torch.cat(qs, -1), torch.cat(ks, -1)
    width = math.ceil(query.shape[-1] / 8) * 8
    return tuple(F.pad(x, (0, width - x.shape[-1])) for x in (query, key, value))

"""Mean/std RevIN for long-form, masked historical observations.

Statistics are local to each sample and variable, detached from autograd, and
passed explicitly to the inverse operation (never cached across batches).
"""

import math

import torch
from torch import nn


class MaskedRevIN(nn.Module):
    """Non-affine RevIN; empty/singleton histories use a unit scale."""

    def __init__(self, num_vars, eps=1e-5):
        super().__init__()
        if num_vars < 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("RevIN requires positive num_vars and finite positive eps")
        self.num_vars, self.eps = num_vars, eps

    def normalize(self, values, ids, observed):
        # Accumulate half-precision inputs in float32; retain float64 precision.
        dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        with torch.no_grad():
            x = values.to(dtype)
            clean = torch.where(observed, x, 0)
            shape = (len(values), self.num_vars)
            count = x.new_zeros(shape).scatter_add_(1, ids, observed.to(dtype))
            mean = x.new_zeros(shape).scatter_add_(1, ids, clean)
            mean = mean / count.clamp_min(1)
            centered = torch.where(observed, x - mean.gather(1, ids), 0)
            variance = x.new_zeros(shape).scatter_add_(1, ids, centered.square())
            variance = variance / count.clamp_min(1)
            scale = torch.where(count >= 2, (variance + self.eps).sqrt(), 1.0)
        # Mask before arithmetic too: ignored NaN/Inf values cannot affect grads.
        clean = torch.where(observed, values.to(dtype), 0)
        normalized = (clean - mean.gather(1, ids)) / scale.gather(1, ids)
        normalized = torch.where(observed, normalized, 0).to(values.dtype)
        return normalized, {"mean": mean, "scale": scale, "count": count}

    def denormalize(self, values, ids, stats):
        restored = (
            values * stats["scale"].gather(1, ids)
            + stats["mean"].gather(1, ids)
        )
        return restored.to(values.dtype)

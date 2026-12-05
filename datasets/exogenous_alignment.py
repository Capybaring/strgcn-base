"""Align known irregular covariates to forecast queries, without Y values."""
import torch


def linear_align(times, values, queries):
    """Linear interpolation; average duplicate times; constant endpoint extension.

    Empty history returns zero, one distinct observation returns a constant.
    Only supplied/known X observations belong in this function's inputs.
    """
    if not len(times):
        return values.new_zeros(queries.shape)
    order = torch.argsort(times, stable=True)
    times, values = times[order], values[order]
    times, inverse, count = torch.unique_consecutive(
        times, return_inverse=True, return_counts=True
    )
    sums = values.new_zeros(len(times)).scatter_add(0, inverse, values)
    values = sums / count.to(values.dtype)
    if len(times) == 1:
        return values[0].expand_as(queries)
    right = torch.searchsorted(times.contiguous(), queries.contiguous(), right=True)
    left = (right - 1).clamp(0, len(times) - 2)
    right = left + 1
    weight = ((queries - times[left]) / (times[right] - times[left])).clamp(0, 1)
    return values[left] + weight * (values[right] - values[left])

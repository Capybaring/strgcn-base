"""Shared causal TCN over each variable's time-sorted irregular observations."""
import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, dim, kernel_size, dilation):
        super().__init__()
        self.left = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(dim, dim, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size, dilation=dilation)

    def forward(self, x, mask):
        y = F.silu(self.conv1(F.pad(x, (self.left, 0))))
        y = self.conv2(F.pad(y, (self.left, 0)))
        return F.silu(x + y) * mask


class VariableTCN(nn.Module):
    def __init__(self, dim, layers=8, kernel_size=3):
        super().__init__()
        for name, value in (('layers', layers), ('kernel_size', kernel_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'TCN {name} must be a positive integer')
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([CausalBlock(dim, kernel_size, 2**l) for l in range(layers)])
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2**layers - 1)

    def forward(self, history, ids, times, identity):
        counts = torch.bincount(ids, minlength=identity.shape[0])
        present = counts > 0
        variables = torch.where(present)[0]
        if not len(ids):
            return identity, present
        lengths = counts[variables]
        # Stable time order inside each variable, with no cross-variable convolution.
        order = times.argsort(stable=True)
        order = order[ids[order].argsort(stable=True)]
        offsets = counts.cumsum(0) - counts
        positions = torch.arange(len(ids), device=ids.device) - offsets[ids[order]]
        rows = torch.repeat_interleave(torch.arange(len(variables), device=ids.device), lengths,
                                       output_size=len(ids))
        width = int(lengths.max())
        packed = history.new_zeros(len(variables), width, history.shape[-1])
        packed[rows, positions] = self.norm(history)[order]
        mask = (torch.arange(width, device=ids.device)[None] < lengths[:, None])[:, None]
        encoded = packed.transpose(1, 2)
        for block in self.blocks:
            encoded = block(encoded, mask)
        last = encoded[torch.arange(len(variables), device=ids.device), :, lengths - 1]
        return identity.index_copy(0, variables, last), present

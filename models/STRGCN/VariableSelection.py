"""Window-conditioned X->Y selection, without observation attention pooling."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .SparseRelations import RelationGroup


def mean_variable_pool(history, ids):
    """Arithmetic mean over valid rows, separately for each observed variable."""
    variables, inverse, counts = torch.unique(
        ids, sorted=True, return_inverse=True, return_counts=True
    )
    dtype = torch.float64 if history.dtype == torch.float64 else torch.float32
    sums = torch.zeros(
        len(variables), history.shape[-1], device=history.device, dtype=dtype
    ).index_add(0, inverse, history.to(dtype))
    return (sums / counts.clamp_min(1)[:, None]).to(history.dtype), variables


class MeanVariablePool(nn.Module):
    def forward(self, history, ids, variable_embeddings=None):
        return mean_variable_pool(history, ids)


@dataclass
class VariableSelectionContext:
    scores: torch.Tensor  # [source variable, receiving variable]
    selected: torch.Tensor
    source: torch.Tensor
    receiver: torch.Tensor
    exogenous: torch.Tensor


class VariableAssociation(nn.Module):
    def __init__(self, dim, num_vars, top_k):
        super().__init__()
        self.num_vars, self.top_k = num_vars, top_k
        self.feature = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.norm = nn.LayerNorm(dim)
        self.source = nn.Linear(dim, dim, bias=False)
        self.receiver = nn.Linear(dim, dim, bias=False)

    def forward(self, h0, ids, roles, identity, exogenous_ids=None):
        features, variables = mean_variable_pool(self.feature(h0), ids)
        present = torch.zeros(self.num_vars, dtype=torch.bool, device=ids.device)
        present[variables] = True
        # A Y without history still has a variable identity for output selection.
        features = identity.index_copy(0, variables, features)
        exogenous = torch.zeros_like(present)
        if exogenous_ids is not None:
            exogenous[exogenous_ids] = True
        else:
            exogenous[ids[(roles == 0) | (roles == 2)]] = True
        source = self.source(self.norm(features)) * exogenous[:, None]
        receiver = self.receiver(self.norm(features)) * (~exogenous)[:, None]
        scores = source @ receiver.T / math.sqrt(source.shape[-1])
        eligible = (present & exogenous)[:, None] & (~exogenous)[None, :]
        # Stable ties prefer the lower variable ID, independent of input row order.
        order = scores.masked_fill(~eligible, -torch.inf).argsort(
            dim=0, descending=True, stable=True
        )[:min(self.top_k, int((present & exogenous).sum()))]
        selected = torch.zeros_like(eligible)
        selected.scatter_(0, order, True)
        selected &= eligible
        return VariableSelectionContext(scores, selected, source, receiver, exogenous)


@torch.no_grad()
def selected_joint_plan(times, ids, roles, context):
    """Group actual source lists; never allocate an observation-by-observation mask.

    Only X->Y is selected. Other directions keep the original causal graph.
    Selection is window-conditioned, so these edge prefixes alone do not imply
    strict node-level causality of the complete forecasting architecture.
    """
    groups = []
    for variable in torch.unique(ids[0], sorted=True):
        dst = torch.where(ids[0] == variable)[0]
        sources = torch.ones_like(ids[0], dtype=torch.bool)
        if not context.exogenous[variable]:
            sources &= ~context.exogenous[ids[0]] | context.selected[ids[0], variable]
        src = torch.where(sources)[0]
        src = src[times[0, src].argsort(stable=True)]
        degree = torch.searchsorted(times[0, src].contiguous(), times[0, dst].contiguous(), right=True)
        active = degree > 0
        if active.any():
            groups.append(RelationGroup(0, 2, src[:int(degree.max())], dst[active], degree[active]))
    return groups


def append_association(q, k, v, receiver_ids, source_ids, context, strength):
    """Fold differentiable S into Q/K; SDPA must use scale=1 afterwards."""
    r = context.receiver[receiver_ids] / math.sqrt(context.receiver.shape[-1])
    s = context.source[source_ids]
    r = r[:, None].expand(-1, q.shape[1], -1, -1)
    s = s[:, None].expand(-1, k.shape[1], -1, -1)
    q = torch.cat((q, r * strength[None, :, None, None]), -1)
    k = torch.cat((k, s), -1)
    width = math.ceil(q.shape[-1] / 8) * 8
    return tuple(F.pad(x, (0, width - x.shape[-1])) for x in (q, k, v))

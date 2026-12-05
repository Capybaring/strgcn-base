"""Window-conditioned X->Y selection, without observation attention pooling."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .SparseRelations import RelationGroup
from .VariableTCN import VariableTCN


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
    present: torch.Tensor = None  # Optional dense metadata for the fast planner.


class VariableAssociation(nn.Module):
    def __init__(self, dim, num_vars, top_k, encoder='mlp_mean', tcn_layers=8, tcn_kernel_size=3):
        super().__init__()
        if encoder not in ('mlp_mean', 'tcn'):
            raise ValueError('association_encoder must be mlp_mean or tcn')
        self.encoder_type = encoder
        self.num_vars, self.top_k = num_vars, top_k
        self.feature = (VariableTCN(dim, tcn_layers, tcn_kernel_size) if encoder == 'tcn' else nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        ))
        self.norm = nn.LayerNorm(dim)
        self.source = nn.Linear(dim, dim, bias=False)
        self.receiver = nn.Linear(dim, dim, bias=False)

    def forward(self, h0, ids, roles, identity, exogenous_ids=None, optimized=False, times=None):
        if self.encoder_type == 'tcn':
            if times is None:
                raise ValueError('TCN variable features require real observation times')
            features, present = self.feature(h0, ids, times, identity)
        elif optimized:
            # Variable IDs already index a known schema: no unique/sort needed.
            encoded = self.feature(h0)
            dtype = torch.float64 if encoded.dtype == torch.float64 else torch.float32
            counts = ids.new_zeros(self.num_vars).index_add(0, ids, torch.ones_like(ids))
            sums = torch.zeros(self.num_vars, encoded.shape[-1], device=h0.device,
                               dtype=dtype).index_add(0, ids, encoded.to(dtype))
            present = counts > 0
            means = (sums / counts.clamp_min(1)[:, None]).to(encoded.dtype)
            features = torch.where(present[:, None], means, identity)
        else:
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
        normalized = self.norm(features)
        source = self.source(normalized) * exogenous[:, None]
        receiver = self.receiver(normalized if optimized else self.norm(features)) * (~exogenous)[:, None]
        scores = source @ receiver.T / math.sqrt(source.shape[-1])
        eligible = (present & exogenous)[:, None] & (~exogenous)[None, :]
        # Stable ties prefer the lower variable ID, independent of input row order.
        order = scores.masked_fill(~eligible, -torch.inf).argsort(
            dim=0, descending=True, stable=True
        )[:min(self.top_k, self.num_vars if optimized else int((present & exogenous).sum()))]
        selected = torch.zeros_like(eligible)
        selected.scatter_(0, order, True)
        selected &= eligible
        return VariableSelectionContext(scores, selected, source, receiver, exogenous,
                                        present if optimized else None)


@torch.no_grad()
def compact_selected_joint_plan(times, ids, roles, context):
    """Same edges, one stable time sort and one group per distinct neighborhood.

    Inputs are known observations only, so every receiver has its own legal
    self-edge. Transfer small V-by-V selection metadata once instead of reading
    CUDA scalar conditions repeatedly. No N-by-N adjacency is materialized.
    """
    if not ids.numel():
        return []
    present = context.present
    if present is None:
        counts = ids.new_zeros(context.exogenous.numel()).index_add(
            0, ids[0], torch.ones_like(ids[0]))
        present = counts > 0
    metadata = torch.cat((context.exogenous[:, None], present[:, None],
                          context.selected), dim=1).detach().cpu().tolist()
    buckets = {}
    for variable, row in enumerate(metadata):
        if not row[1]:
            continue
        key = None if row[0] else tuple(
            source for source, source_row in enumerate(metadata) if source_row[variable+2])
        buckets.setdefault(key, []).append(variable)
    order = times[0].argsort(stable=True)
    sorted_ids = ids[0, order]
    groups = []
    for key, variables in buckets.items():
        dst = torch.where(torch.isin(ids[0], ids.new_tensor(variables)))[0]
        src = order
        if key is not None:
            take = ~context.exogenous[sorted_ids] | torch.isin(sorted_ids, ids.new_tensor(key))
            src = order[take]
        degree = torch.searchsorted(times[0, src].contiguous(), times[0, dst].contiguous(), right=True)
        groups.append(RelationGroup(0, 2, src[:int(degree.max())], dst, degree))
    return groups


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

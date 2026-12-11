"""Independent causal MPGNN feature streams for X/Y, then directed X->Y MPGNN.

Query attention stays unchanged. No GRU or time decay. DCF is optional and off
by default. Fusion optionally learns attention weights over the original MLP messages.
"""
import torch
from torch import nn
from .CausalGraphMPGNN import CausalGraphMPGNN, DirectedPrefixMPGNN
from .AttentionAggregateMPGNN import AttentionAggregateMPGNN


class RolePrefixMPGNN(nn.Module):
    """One independent MPGNN per role, on the base model's packed [2B,L,D]."""
    def __init__(self, dim, dropout):
        super().__init__()
        self.x = DirectedPrefixMPGNN(dim, dropout)
        self.y = DirectedPrefixMPGNN(dim, dropout)

    def forward(self, query, memory, qt, mt, qvalid, mvalid, qtypes, mtypes,
                source_static, receiver_static=None):
        # Source arrays are sorted on real observations. Padding must be +inf
        # for searchsorted even though the base input has ordinary padded times.
        source_times = torch.where(mvalid, mt, float('inf'))
        outputs = []
        for role, operator in ((0, self.x), (1, self.y)):
            rows = slice(role, None, 2)
            out = operator(query[rows], memory[rows], qt[rows], source_times[rows],
                           qvalid[rows], mvalid[rows], qtypes[rows], mtypes[rows])
            if receiver_static is not None:
                out = torch.where(receiver_static[rows, :, None], query[rows], out)
            outputs.append(out)
        return torch.stack(outputs, 1).flatten(0, 1)


class TripleMPGNN(CausalGraphMPGNN):
    def __init__(self, *args, use_dcf_lag=False, use_time_decay=False, fusion_aggregation='mean', **kwargs):
        if fusion_aggregation not in ('mean','attention'):
            raise ValueError('fusion_aggregation must be mean or attention')
        if fusion_aggregation=='attention' and use_dcf_lag:
            raise ValueError('Attention aggregation ablation does not combine with DCF')
        if use_time_decay:
            raise ValueError('TripleMPGNN has no time-decay operator; use_time_decay must be false')
        super().__init__(*args, use_dcf_lag=use_dcf_lag, use_time_decay=False, **kwargs)
        self.fusion_aggregation = fusion_aggregation
        if fusion_aggregation=='attention':
            self.fusion = AttentionAggregateMPGNN(self.fusion, self.hid_dim,
                self.query_y.backend, self.query_y.checkpoint_attention)

    def build_feature_layers(self, depth, options, time_decay):
        return nn.ModuleList([RolePrefixMPGNN(options['dim'], options['dropout']) for _ in range(depth)])

    def protocol(self):
        result = super().protocol()
        result.update(architecture='TripleMPGNN v1: independent X/Y feature MPGNN and directed X-to-Y fusion',
            feature_operator='independent X and Y source-MLP messages, causal legal-source mean and residual MLP update',
            feature_parameter_sharing=False, feature_attention=False,
            feature_depth=len(self.layers), mpgnn_operator_count=2*len(self.layers)+1,
            feature_fusion_implementation='sorted timestamp prefix sums and searchsorted; no edge-by-hidden tensor',
            decoder='unchanged: causal query attention over fused historical Y, then historical/known-future X',
            query_attention=True, query_attention_blocks=2,
            checkpoint_scope='query attention only; prefix MPGNNs do not require attention recomputation',
            attention_layout='query-only chunked SDPA; X/Y feature propagation uses prefix MPGNN')
        result['fusion_aggregation'] = self.fusion_aggregation
        if self.fusion_aggregation=='attention':
            result.update(architecture='TripleMPGNN attention-aggregation ablation: fusion weights only',
                fusion='historical X->Y; original source MLP and concatenation update MLP; single-head attention aggregation',
                fusion_implementation='chunked attention(Q(receiver),K(source),V=original nonlinear messages); no output projection',
                fusion_attention_initialization='Q=0, K=random; uniform legal-neighbor weights initially',
                fusion_null_source='empty neighborhoods only; no null competition with real neighbors',
                feature_fusion_implementation='prefix-mean feature MPGNNs; attention-weighted fusion MPGNN',
                checkpoint_scope='fusion aggregation and query attention',
                attention_layout='single-head scalar edge weights in fusion; unchanged query attention')
        return result

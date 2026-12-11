"""TripleMPGNN feature streams with only X->Y fusion changed to graph attention."""
import torch
from torch import nn
from .CausalGraphMPGNN import CausalGraphAttention
from .TripleMPGNN import TripleMPGNN


class HistoricalGraphAttentionFusion(nn.Module):
    def __init__(self, **options):
        super().__init__()
        self.attention = CausalGraphAttention(**options, time_decay=False)
        # Base protocol compatibility; neither option is used in this operator.
        self.lag_strength, self.lag_bandwidth_bins = 0., 1.

    def forward(self, y, x, yt, xt, yvalid, historical_x, ytypes, xtypes,
                lag=None, yvar=None, xvar=None):
        if lag is not None:
            raise ValueError('MPGNNAttention fusion does not accept a lag/relation matrix')
        # Only historical X supplies K/V. The attention block additionally
        # enforces source_time <= receiver_time. Static role embeddings are
        # already in xtypes; no source has an age penalty in undecayed attention.
        return self.attention(y, x, yt, xt, yvalid, historical_x, ytypes, xtypes,
                              torch.zeros_like(historical_x))


class MPGNNAttention(TripleMPGNN):
    def __init__(self, *args, use_dcf_lag=False, use_time_decay=False, **kwargs):
        if use_dcf_lag or use_time_decay:
            raise ValueError('MPGNNAttention uses neither DCF/relation matrices nor time decay')
        super().__init__(*args, use_dcf_lag=False, use_time_decay=False, **kwargs)

    def build_fusion(self, options, lag_strength, lag_bandwidth_bins):
        return HistoricalGraphAttentionFusion(**options)

    def protocol(self):
        result = super().protocol()
        result.update(architecture='MPGNNAttention v1: TripleMPGNN features with graph-attention fusion',
            mpgnn_operator_count=2*len(self.layers), graph_attention_fusion=True,
            fusion='historical X K/V -> historical Y Q ONLY; causal content attention, residual and FFN; X unchanged',
            fusion_implementation='chunked SDPA with historical-X mask and source_time<=receiver_time',
            feature_fusion_implementation='X/Y prefix MPGNN features; X-to-Y chunked graph attention',
            lag_matrix=None, lag_inputs=None, lag_estimator=None, lag_config=None,
            lag_weight=None, lag_units=None, lag_strength=0., lag_bandwidth_bins=None,
            neural_relation_matrix=False,
            checkpoint_scope='fusion and query attention; feature MPGNNs use prefix sums',
            attention_layout='one fusion graph-attention block plus two unchanged query blocks')
        return result

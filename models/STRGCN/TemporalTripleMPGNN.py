"""Variable-local temporal attention -> three independently parameterized MPGNNs."""
import torch
from .TemporalAttentionMPGNN import TemporalAttentionMPGNN, LateVariablePrefixMPGNN
from .LateVariableAttentionMPGNN import LateVariableAttentionMPGNN


class TemporalTripleMPGNN(TemporalAttentionMPGNN):
    def __init__(self, *args, fusion_aggregation='mean', within_aggregation='mean',
                 checkpoint_aggregation=True, **kwargs):
        if fusion_aggregation not in ('mean', 'attention'):
            raise ValueError('fusion_aggregation must be mean or attention')
        if within_aggregation not in ('mean', 'attention'):
            raise ValueError('within_aggregation must be mean or attention')
        super().__init__(*args, **kwargs)
        self.within_x = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)
        self.within_y = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)
        self.fusion_aggregation = fusion_aggregation
        self.within_aggregation = within_aggregation
        names = (['within_x', 'within_y'] if within_aggregation == 'attention' else [])
        if fusion_aggregation == 'attention':
            names.append('fusion')
        # Independent Q/K draws per branch, without changing the mean model's
        # common weights or the RNG stream used by the rest of training.
        with torch.random.fork_rng(devices=[]):
            for name in names:
                setattr(self, name, LateVariableAttentionMPGNN(getattr(self, name), self.hid_dim,
                    self.query_y.chunk_size, self.query_y.score_budget,
                    self.query_y.backend, checkpoint_aggregation, preserve_rng=False))

    def fuse_features(self, hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                      lag, yvar, xvar):
        # Time arrays have inf in X padding, so every finite timestamp is valid.
        xv = torch.isfinite(xt)
        ey, ex = self.variable(yvar), self.variable(xvar)
        y, x = torch.cat((hy, ey), -1), torch.cat((hx, ex), -1)
        # Parallel branches: Y never reads X here. All same-role variables
        # participate; same-variable/self messages are retained as in TripleMPGNN.
        x_new = self.within_x(x, x, xt, xt, xv, xv, xtypes, xtypes)
        y_source_times = torch.where(yv, yt, float('inf'))
        y_new = self.within_y(y, y, yt, y_source_times, yv, yv, ytypes, ytypes)
        # Static baseline features remain unchanged as receivers. Duplicate
        # static observations were already removed by the inherited packer.
        x_new = torch.where((self.is_static[xvar] | ~xv)[..., None], hx, x_new)
        y_new = torch.where(yv[..., None], y_new, hy)
        # Reattach identity explicitly; each MPNN emits D-dimensional points.
        x, y = torch.cat((x_new, ex), -1), torch.cat((y_new, ey), -1)
        fused = self.fusion(y, x, yt, xt, yv, historical_x, ytypes, xtypes)
        return fused, self.x_memory(x)

    def protocol(self):
        result = super().protocol()
        result.update(
            architecture='variable-local temporal attention + X-X/Y-Y mean MPGNN + directed X-Y mean MPGNN',
            mpgnn_operator_count=3, within_role_mpgnn=True,
            within_role_parameter_sharing=False,
            within_role_sources='all valid same-role observations, including self/same-variable; source time <= receiver time',
            stage_order='temporal attention; concatenate variable embedding; parallel X-X/Y-Y; directed historical X-Y; Y then X queries',
            variable_embedding_scope='after temporal attention; explicitly concatenated into all three MPGNN inputs and X query memory',
            fusion='updated historical X -> updated historical Y only; prefix mean; no future X -> historical Y',
            parameter_count=sum(p.numel() for p in self.parameters()))
        result['fusion_aggregation'] = self.fusion_aggregation
        result['within_role_aggregation'] = self.within_aggregation
        result['attention_mpgnn_count'] = 2*int(self.within_aggregation == 'attention') + int(self.fusion_aggregation == 'attention')
        if self.fusion_aggregation == 'attention':
            result.update(
                architecture='variable temporal attention; X-X/Y-Y mean MPGNN; X-Y attention-aggregation MPGNN',
                fusion='historical X -> historical Y only; single-head attention over unchanged MLP messages',
                within_role_aggregation='mean',
                attention_layout='variable-local temporal attention; prefix means for X-X/Y-Y; chunked single-head SDPA for X-Y',
                fusion_implementation='cropped valid source/query columns; chunked attention; optional mask recomputation inside checkpoint',
                fusion_attention_initialization='zero Q, random K; uniform real-neighbor weights; common weights and initialization RNG unchanged',
                checkpoint_aggregation=self.fusion.checkpoint_aggregation,
                checkpoint_scope='fusion aggregation plus existing optional temporal/query checkpointing')
        if self.within_aggregation == 'attention':
            result.update(
                architecture=f'variable temporal attention; X-X/Y-Y attention-aggregation MPGNN; X-Y {self.fusion_aggregation} MPGNN',
                within_role_aggregation='attention',
                within_role_implementation='independent single-head Q/K over unchanged MLP messages; valid-column cropping; chunked attention',
                attention_layout=f'variable-local temporal attention; chunked single-head attention for X-X/Y-Y; {self.fusion_aggregation} X-Y fusion',
                mpgnn_attention_initialization='independent random K per branch, zero Q; initially uniform over legal neighbors; shared mean weights and RNG unchanged',
                checkpoint_aggregation=self.within_x.checkpoint_aggregation,
                checkpoint_scope='MPGNN attention aggregations plus existing optional temporal/query checkpointing')
        if not self.is_exo.any():
            result.update(active_mpgnn_message_branches=['Y-Y'],
                inactive_message_branches=['X-X', 'X-Y', 'query-X'],
                empty_exogenous=True,
                fusion_fallback='existing residual projection of [updated Y || variable identity]; no X messages')
        return result

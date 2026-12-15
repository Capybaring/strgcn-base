"""Variable-local temporal attention -> parallel X-X/Y-Y means -> X-Y mean."""
import torch
from .TemporalAttentionMPGNN import TemporalAttentionMPGNN, LateVariablePrefixMPGNN


class TemporalTripleMPGNN(TemporalAttentionMPGNN):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.within_x = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)
        self.within_y = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)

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
        if not self.is_exo.any():
            result.update(active_mpgnn_message_branches=['Y-Y'],
                inactive_message_branches=['X-X', 'X-Y', 'query-X'],
                empty_exogenous=True,
                fusion_fallback='existing residual projection of [updated Y || variable identity]; no X messages')
        return result

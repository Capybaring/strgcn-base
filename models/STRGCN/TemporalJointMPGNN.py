"""Ablation: variable-local attention followed by ONE role-agnostic mean MPGNN."""
import torch
from .TemporalAttentionMPGNN import TemporalAttentionMPGNN


class TemporalJointMPGNN(TemporalAttentionMPGNN):
    def fuse_features(self, hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                      lag, yvar, xvar):
        # The packer sorts each role independently. Merge and sort SOURCES once
        # so prefix sums cover all variables, regardless of source/receiver role.
        xv = torch.isfinite(xt)
        valid = torch.cat((xv, yv), 1)
        times = torch.cat((xt, yt), 1)
        ids = torch.cat((xvar, yvar), 1)
        original = torch.cat((hx, hy), 1)
        identity = self.variable(ids)
        nodes = torch.cat((original, identity), -1)
        source_times = torch.where(valid, times, float('inf'))
        order = source_times.argsort(dim=1, stable=True)
        sources = nodes.gather(1, order[..., None].expand_as(nodes))
        source_valid = valid.gather(1, order)
        source_times = source_times.gather(1, order)
        # No X/Y or static-role embedding enters the joint graph. Variable
        # identity and the existing static receiver freeze are retained.
        no_role = torch.zeros_like(original)
        updated = self.fusion(nodes, sources, times, source_times, valid,
                              source_valid, no_role, no_role)
        updated = torch.where((valid & ~self.is_static[ids])[..., None], updated, original)
        nx = hx.shape[1]
        updated_x, updated_y = updated[:, :nx], updated[:, nx:]
        return updated_y, self.x_memory(torch.cat((updated_x, identity[:, :nx]), -1))

    def protocol(self):
        result = super().protocol()
        result.update(
            architecture='variable-local temporal attention + one joint all-variable mean MPGNN',
            mpgnn_operator_count=1, within_role_mpgnn=False,
            role_aware_mpgnn=False, mpgnn_role_embeddings=False,
            fusion='all observed variables -> all observed variables; source time <= receiver time; one synchronous mean update',
            fusion_implementation='merged time-sorted sources; prefix sums and searchsorted; no pairwise hidden tensor',
            fusion_history_time_constraint=True, future_x_to_historical_y=False,
            encoder_x_reads_y=True, no_top_k=True,
            stage_order='per-variable temporal attention; concatenate variable identity; one joint MPGNN; unchanged Y then X queries',
            variable_embedding_scope='after temporal attention; concatenated into the joint MPGNN and updated X query memory',
            parameter_count=sum(p.numel() for p in self.parameters()))
        return result

"""Independent native X encoder and plain pre-head cross attention.

Packing stays in CPU collation; no target observations or labels enter X.
"""
import math

import torch
from torch import nn

from baseline.mtan.core import MTANCore
from baseline.patch_fusion.adapter import PatchFusion


def configure_packing(dataset):
    packet = dataset.packet
    duration = packet['duration_native'] if dataset.is_record else packet['duration_seconds']
    dataset.global_args.update(
        homogeneous_num_patches=math.ceil(duration / dataset.patch_size),
    )


def pack_exogenous(dataset, batch, out):
    """Keep duplicate observations, observed zeros, native clock and patch width."""
    ids = sorted(dataset.exogenous_var_ids)
    # A dummy channel allows NoExo with an empty configured X partition.
    N = max(1, len(ids))
    M = dataset.global_args['homogeneous_num_patches']
    mapping = {vid: i for i, vid in enumerate(ids)}
    patches, histories = [], []
    max_count, max_rows = 1, 1
    span = dataset.patch_size / dataset.time_scale
    for b, (_, origin) in enumerate(batch):
        take = out['batch_pad_mask'][b].bool() & (
            (out['batch_node_type'][b] == 0) | (out['batch_node_type'][b] == 2)
        )
        counts, rows, points = {}, {}, []
        edges = out['batch_timestamp'].new_tensor(
            [float(origin) + k * span for k in range(M + 1)]
        )
        for ix in torch.where(take)[0].tolist():
            vid = int(out['batch_var_idx'][b, ix])
            if vid not in mapping:
                continue
            t = float(out['batch_timestamp'][b, ix])
            c = mapping[vid]
            # Match historical packing at boundaries; include right endpoint.
            p = int(torch.searchsorted(edges, edges.new_tensor(t), right=True)) - 1
            p = max(0, min(M - 1, p))
            slot = counts.get((p, c), 0)
            counts[p, c] = slot + 1
            key = (t, c)
            occurrence = rows.get(key, 0)
            rows[key] = occurrence + 1
            points.append((p, slot, c, t, occurrence, out['batch_value'][b, ix]))
        keys = sorted({(t, occurrence) for _, _, _, t, occurrence, _ in points})
        max_count = max(max_count, max(counts.values(), default=0))
        max_rows = max(max_rows, len(keys))
        patches.append(points)
        histories.append({key: i for i, key in enumerate(keys)})
    B = len(batch)
    values = torch.zeros(B, M, max_count, N)
    times, mask = torch.zeros_like(values), torch.zeros_like(values)
    rv = torch.zeros(B, max_rows, N)
    rt, rm = torch.zeros(B, max_rows), torch.zeros_like(rv)
    for b, points in enumerate(patches):
        for p, slot, c, t, occurrence, v in points:
            values[b, p, slot, c], times[b, p, slot, c], mask[b, p, slot, c] = v, t, 1
            row = histories[b][t, occurrence]
            rv[b, row, c], rt[b, row], rm[b, row, c] = v, t, 1
    out.update(batch_homogeneous_values=values, batch_homogeneous_times=times,
               batch_homogeneous_mask=mask, batch_homogeneous_mtan_values=rv,
               batch_homogeneous_mtan_times=rt, batch_homogeneous_mtan_mask=rm)
    return out


class HomogeneousCrossFusion(nn.Module):
    def __init__(self, core, query_dim, source_dim, hidden, heads, backbone, kl_weight=0.):
        super().__init__()
        if hidden < 1 or heads < 1 or hidden % heads:
            raise ValueError('Invalid homogeneous cross attention dimensions')
        self.core, self.backbone, self.kl_weight = core, backbone, kl_weight
        self.query = nn.Linear(query_dim, hidden)
        self.source = nn.Linear(source_dim, hidden)
        self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.out = nn.Linear(hidden, query_dim)
        self.kl = None

    @classmethod
    def patch(cls, g, backbone, query_dim, hidden, heads, params):
        local = dict(g, fusion_backbone_ids=g['fusion_exogenous_ids'] or [-1],
                     fusion_num_patches=g['homogeneous_num_patches'])
        core = PatchFusion(local, backbone, **params).core
        source_dim = core.decoder[0].in_features
        core.decoder = nn.Identity()  # X is encoded only; no extra prediction head.
        return cls(core, query_dim, source_dim, hidden, heads, backbone)

    @classmethod
    def mtan(cls, g, query_dim, hidden, heads, kl_weight, params):
        core = MTANCore(max(1, len(g['fusion_exogenous_ids'])),
                        device=g.get('device', 'cpu'), **params)
        core.decoder.z0_to_obs = nn.Identity()
        return cls(core, query_dim, core.query_dim, hidden, heads, 'mtand', kl_weight)

    def protocol(self):
        return dict(x_encoder='homogeneous', x_backbone=self.backbone,
                    x_visibility='all supplied observed X (same as Voronoi)',
                    fusion='plain multihead cross attention + residual before original head',
                    x_weights='independent; same native architecture and hyperparameters as backbone',
                    x_tokens='native pre-head query features; X variables for patch models, shared latent for mTAND',
                    mask='only observed X; query labels never sources',
                    x_patching='same patch width, extended over history + forecast window',
                    plugin_kl_weight=self.kl_weight)

    def forward(self, features, b):
        B, Q, Y, D = features.shape
        queries = b['batch_backbone_queries']
        result, kls = [], []
        # Skip empty samples and avoid ragged padding altering recurrent states.
        for j in range(B):
            if self.backbone == 'mtand':
                mask = b['batch_homogeneous_mtan_mask'][j:j+1]
                rows = mask.bool().any(-1)[0]
                if not rows.any():
                    result.append(features[j:j+1]); continue
                z = self.core.encode(b['batch_homogeneous_mtan_values'][j:j+1, rows],
                                     b['batch_homogeneous_mtan_times'][j:j+1, rows],
                                     mask[:, rows], self.training)
                kls.append(self.core.kl)
                tokens = self.core.query_features(z, queries[j:j+1])
                channel_valid = torch.ones(1, dtype=torch.bool, device=features.device)
            else:
                mask = b['batch_homogeneous_mask'][j:j+1]
                channel_valid = mask.bool().any(dim=(0, 1, 2))
                if not channel_valid.any():
                    result.append(features[j:j+1]); continue
                tokens = self.core.encode_queries(queries[j:j+1],
                    b['batch_homogeneous_values'][j:j+1],
                    b['batch_homogeneous_times'][j:j+1], mask).transpose(1, 2)
            query_valid = torch.zeros(Q, dtype=torch.bool, device=features.device)
            take = b['batch_pred_mask'][j].bool() & b['batch_pad_mask'][j].bool()
            query_valid[b['batch_backbone_query_slot'][j, take]] = True
            legal = (query_valid[:, None] & channel_valid[None, :]).reshape(-1)
            tokens = tokens.reshape(1, -1, tokens.shape[-1])[:, legal]
            if tokens.shape[1] == 0:
                result.append(features[j:j+1]); continue
            kv = self.source(tokens)
            message, _ = self.attention(self.query(features[j:j+1].reshape(1, -1, D)),
                                        kv, kv, need_weights=False)
            result.append(features[j:j+1] + self.out(message).reshape(1, Q, Y, D))
        self.kl = torch.stack(kls).sum() / B if kls else features.new_zeros(())
        return torch.cat(result, 0)

    def auxiliary_loss(self):
        if self.kl is None:
            raise RuntimeError('Run forward before requesting plugin KL')
        return self.kl_weight * self.kl

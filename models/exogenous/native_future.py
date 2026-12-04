"""Receiver-specific raw X prefixes block direct and indirect future-X paths."""
import torch


def encode_future_x_queries(adapter, batch, query_dim):
    mtan = 'batch_backbone_mtan_values' in batch
    prefix = 'batch_backbone_mtan_' if mtan else 'batch_backbone_'
    values, times, mask = (batch[prefix + k] for k in ('values', 'times', 'mask'))
    queries = batch['batch_backbone_queries']
    ny = len(adapter.target_ids)
    output = values.new_zeros(len(values), queries.shape[1], ny, query_dim)
    kl_terms, kl_counts = [], []
    for b in range(len(values)):
        targets = batch['batch_pred_mask'][b].bool() & batch['batch_pad_mask'][b].bool()
        slots = torch.unique(batch['batch_backbone_query_slot'][b, targets], sorted=True)
        xmask = mask[b, ..., ny:].bool()
        xtimes = times[b, :, None] if mtan else times[b, ..., ny:]
        groups = {}
        # Monotone prefixes with the same cardinality contain the same X rows.
        for slot in slots.tolist():
            count = int((xmask & (xtimes <= queries[b, slot])).sum())
            groups.setdefault(count, []).append(slot)
        for group in groups.values():
            selected = torch.tensor(group, device=values.device, dtype=torch.long)
            visible = mask[b].bool().clone()
            visible[..., ny:] &= xtimes <= queries[b, selected[0]]
            v = torch.where(visible, values[b], 0)
            if mtan:
                t = torch.where(visible.any(-1), times[b], 0)
                z = adapter.core.encode(v[None], t[None], visible[None], adapter.training)
                f = adapter.core.query_features(z, queries[b, selected][None])
                f = f[0, :, None].expand(-1, ny, -1)
                kl_terms.append(adapter.core.kl * len(group))
                kl_counts.append(len(group))
            else:
                t = torch.where(visible, times[b], 0)
                f = adapter.core.encode_queries(
                    queries[b, selected][None], v[None], t[None], visible[None].to(v.dtype)
                )[0, :ny].transpose(0, 1)
            output[b, selected] = f
    if mtan:
        adapter.core.kl = (torch.stack(kl_terms).sum() / sum(kl_counts)
                           if kl_terms else output.sum() * 0)
    return output


def configure_future_x(adapter, global_args, enabled):
    adapter.future_x_causal = enabled
    if enabled:
        if adapter.mode != 'none' or not global_args.get('native_future_x_input'):
            raise ValueError('Native future-X requires fusion_mode=none and include_future_x=True')
        global_args['query_fusion_protocol'].update(
            architecture='native backbone with receiver-specific X prefixes',
            future_exogenous_input=True,
            x_to_y_constraint='output Y(t) reads only X(s<=t), including known future X',
            internal_interactions='native unchanged within each receiver-specific input view',
            historical_y_visibility='all supplied historical Y; no additional Y-time restriction',
            supervision='future Y only; no X loss; native KL retained for mTAND',
            query_grouping='one encoder evaluation per sample and distinct X prefix',
            fusion='none; original prediction head', intermediate_node_causality=False,
        )

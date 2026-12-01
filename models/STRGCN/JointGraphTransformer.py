"""Joint time/variable observation encoder followed by a forecast MLP.

Forecast target rows remain in the batch for loss alignment, but never become
encoder nodes, keys, values, or learned prediction tokens.
"""

import torch
from torch import nn

from .ExEnGraphTransformer import GraphAttentionLayer
from .STRGCNDirect import joint_sparse_plan, time_features
from .TimeEmbedding import TimeEmbedding


class JointObservationLayer(GraphAttentionLayer):
    """Reuse content/time/variable SDPA, updating every known observation.

    Relation ID 2 is only the existing packed-list tag. It does NOT impose
    ExEn's X->Y relation: the supplied plan contains all causal observed pairs.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, relations=(2,), **kwargs)

    def _select_receivers(self, out, h, valid, node_type, receiver_mask=None):
        if receiver_mask is not None:
            out = torch.where(receiver_mask.unsqueeze(-1), out, h)
        return torch.where(valid.unsqueeze(-1), out, 0)


def prefix_mean(features, times, target_times):
    """Mean of all features at time <= target time, preserving autograd.

    Inputs must be sorted by physical time. Empty prefixes return zero and a
    false availability flag. No target-by-observation attention is computed.
    """
    count = torch.searchsorted(
        times.contiguous(), target_times.contiguous(), right=True
    )
    sums = torch.cat([features.new_zeros(1, features.shape[-1]), features.cumsum(0)])
    return sums[count] / count.clamp_min(1)[:, None], count > 0


class JointGraphTransformer(nn.Module):
    def __init__(
        self,
        c_in=1,
        c_out=1,
        hid_dim=32,
        n_layer=1,
        node_dim=16,
        num_heads=4,
        dropout=0.1,
        use_bias=True,
        use_norm=True,
        time_embedding_type="rbf",
        ffn_multiplier=2,
        receiver_chunk_size=256,
        attention_backend="sdpa",
        attention_dtype="float32",
        attention_dropout=0.0,
        use_time_bias=True,
        use_variable_bias=True,
        time_bias_init=1.0,
        variable_bias_init=0.01,
        checkpoint_attention=True,
        global_args=None,
        num_vars=None,
        exogenous_var_indices=None,
    ):
        super().__init__()
        if c_in != 1 or c_out != 1:
            raise ValueError("Observation inputs and forecast outputs must be scalar")
        if not isinstance(n_layer, int) or isinstance(n_layer, bool) or n_layer < 1:
            raise ValueError("n_layer must be a positive integer")
        if hid_dim < 2 or hid_dim % 2 or receiver_chunk_size < 1:
            raise ValueError("Use an even hid_dim and positive receiver_chunk_size")
        if time_embedding_type not in ("rbf", "rope", "transformer"):
            raise ValueError("Use rbf, rope or transformer time embeddings")
        global_args = global_args or {}
        self.num_vars = num_vars or global_args.get("num_of_vals")
        if not self.num_vars:
            raise ValueError("Supply num_vars or global_args[num_of_vals]")
        self.hid_dim, self.receiver_chunk_size = hid_dim, receiver_chunk_size
        self.encoder = nn.Linear(1, hid_dim, bias=use_bias)
        self.variable = nn.Embedding(self.num_vars, hid_dim)
        self.time_embedding = TimeEmbedding(hid_dim, time_embedding_type)
        self.layers = nn.ModuleList(
            [
                JointObservationLayer(
                    hid_dim,
                    node_dim,
                    self.num_vars,
                    dropout,
                    use_bias,
                    use_norm,
                    num_heads=num_heads,
                    ffn_multiplier=ffn_multiplier,
                    time_embedding_type=time_embedding_type,
                    attention_backend=attention_backend,
                    attention_dtype=attention_dtype,
                    attention_dropout=attention_dropout,
                    use_time_bias=use_time_bias,
                    use_variable_bias=use_variable_bias,
                    time_bias_init=time_bias_init,
                    variable_bias_init=variable_bias_init,
                    checkpoint_attention=checkpoint_attention,
                )
                for _ in range(n_layer)
            ]
        )
        self.skip_mix = nn.Parameter(torch.tensor(0.5))
        # Global and same-variable causal means, target time/identity, and two
        # availability flags. This is a pointwise forecast head, not attention.
        self.readout = nn.Sequential(
            nn.Linear(4 * hid_dim + 2, hid_dim, bias=use_bias),
            nn.SiLU(),
            nn.Linear(hid_dim, 1, bias=use_bias),
        )

    def protocol(self):
        return {
            "architecture": "joint observation Graph Transformer v1",
            "encoder_nodes": "historical X/Y observations only; no forecast tokens",
            "relations": "all variable pairs with source_time <= receiver_time",
            "joint_time_variable_attention": True,
            "total_layers": len(self.layers),
            "num_heads": self.layers[0].num_heads,
            "use_time_bias": self.layers[0].use_time_bias,
            "use_variable_bias": self.layers[0].use_variable_bias,
            "bias_implementation": "augmented_QK",
            "forecast_queries_in_encoder": False,
            "readout": "causal global/own-variable means + target time/ID -> MLP",
            "future_x": "never used, even when present in the raw batch",
            "density": False,
            "rolling_windows": False,
        }

    def encode_observations(self, values, times, ids, roles):
        """Encode one sample's actual observed rows, never future Y labels."""
        valid = torch.ones_like(ids, dtype=torch.bool)
        p = time_features(self.time_embedding, times, valid)
        h0 = self.encoder(values[..., None]) + p + self.variable(ids)
        h = h0
        plan = joint_sparse_plan(times, valid, torch.zeros_like(valid))
        for layer in self.layers:
            h = layer(
                h,
                None,
                ids,
                None,
                valid,
                times,
                roles,
                self.receiver_chunk_size,
                sparse_plan=plan,
            )
        return self.skip_mix * h + (1 - self.skip_mix) * h0

    def forecast_from_observations(self, h, times, ids, target_times, target_ids):
        order = torch.argsort(times, stable=True)
        h, times, ids = h[order], times[order], ids[order]
        global_mean, global_available = prefix_mean(h, times, target_times)
        own_mean = torch.zeros_like(global_mean)
        own_available = torch.zeros_like(global_available)
        for variable in torch.unique(target_ids):
            positions = torch.where(target_ids == variable)[0]
            selected = ids == variable
            mean, available = prefix_mean(
                h[selected], times[selected], target_times[positions]
            )
            own_mean = own_mean.index_copy(0, positions, mean)
            own_available[positions] = available
        target_time = time_features(
            self.time_embedding,
            target_times[None],
            torch.ones_like(target_times[None], dtype=torch.bool),
        )[0]
        features = torch.cat(
            [
                global_mean,
                own_mean,
                target_time,
                self.variable(target_ids),
                global_available[:, None].to(h.dtype),
                own_available[:, None].to(h.dtype),
            ],
            -1,
        )
        return self.readout(features).squeeze(-1)

    def forward(
        self,
        batch_value,
        batch_timestamp,
        batch_var_idx,
        batch_pred_mask=None,
        batch_pad_mask=None,
        batch_node_type=None,
        **unused,
    ):
        if batch_node_type is None or batch_pred_mask is None:
            raise ValueError(
                "Explicit observation roles and forecast target mask required"
            )
        valid = (
            torch.ones_like(batch_value, dtype=torch.bool)
            if batch_pad_mask is None
            else batch_pad_mask.bool()
        )
        if batch_value.ndim != 2 or any(
            t.shape != batch_value.shape
            for t in (
                batch_timestamp,
                batch_var_idx,
                batch_node_type,
                valid,
                batch_pred_mask,
            )
        ):
            raise ValueError("All node tensors must have shape [batch, rows]")
        for metadata, limit in ((batch_var_idx, self.num_vars), (batch_node_type, 4)):
            chosen = metadata[valid]
            if (
                not torch.isfinite(chosen).all()
                or (chosen != chosen.long()).any()
                or (chosen < 0).any()
                or (chosen >= limit).any()
            ):
                raise ValueError("Invalid variable indices or observation roles")
        target = valid & batch_pred_mask.bool()
        if not torch.equal(target, valid & (batch_node_type == 3)):
            raise ValueError("Forecast targets must be exactly future endogenous rows")
        observed = valid & ((batch_node_type == 0) | (batch_node_type == 1))
        values = torch.where(observed, batch_value, 0)
        times = torch.where(observed | target, batch_timestamp, 0)
        ids = torch.where(valid, batch_var_idx, 0).long()
        if not torch.isfinite(values).all() or not torch.isfinite(times).all():
            raise ValueError("Known values and valid timestamps must be finite")
        output = torch.zeros_like(values)
        for b in range(len(values)):
            source = torch.where(observed[b])[0]
            destinations = torch.where(target[b])[0]
            if not len(destinations):
                continue
            if len(source):
                encoded = self.encode_observations(
                    values[b, source][None],
                    times[b, source][None],
                    ids[b, source][None],
                    batch_node_type[b, source][None],
                )[0]
            else:
                encoded = values.new_zeros(0, self.hid_dim)
            prediction = self.forecast_from_observations(
                encoded,
                times[b, source],
                ids[b, source],
                times[b, destinations],
                ids[b, destinations],
            )
            output[b, destinations] = prediction
        return output[..., None]

"""Joint historical graph encoder, variable memories and target-query decoding.

Forecast target rows remain in the batch for loss alignment, but never become
historical encoder nodes or decoder keys/values. Only target time/variable
coordinates initialize decoder queries; future X/Y values are never inputs.
"""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .ExEnGraphTransformer import GraphAttentionLayer
from .MaskedRevIN import MaskedRevIN
from .STRGCNDirect import joint_sparse_plan, time_features
from .TimeEmbedding import TimeEmbedding
from .VariableHistoryEncoder import VariableHistoryEncoder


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


class TargetQueryDecoder(GraphAttentionLayer):
    """Pre-LN multi-head cross-attention, followed by the residual FFN.

    Reuses the graph layer's projections, SDPA/reference kernel, precision,
    checkpoint and FFN implementation. No graph biases or target-to-target
    attention are introduced. Keys/values are finalized historical states.
    """

    def __init__(self, dim, node_dim, num_vars, dropout, use_bias, use_norm, **kwargs):
        super().__init__(
            dim,
            node_dim,
            num_vars,
            dropout,
            use_bias,
            use_norm,
            relations=(2,),
            use_time_bias=False,
            use_variable_bias=False,
            **kwargs,
        )
        self.norm_history = nn.LayerNorm(dim) if use_norm else nn.Identity()

    def forward(self, queries, history, times, target_times, chunk_size):
        order = torch.argsort(times, dim=-1, stable=True)
        history = history.gather(1, order[..., None].expand_as(history))
        times = times.gather(1, order)
        degrees = torch.searchsorted(
            times.contiguous(),
            target_times.contiguous(),
            right=True,
        )
        q = self._heads(self.q_proj[0](self.norm_attention(queries)))
        q = q / math.sqrt(self.head_dim)
        memory = self.norm_history(history)
        k = self._heads(self.k_proj[0](memory))
        v = self._heads(self.v_proj[0](memory))
        messages = []
        for start in range(0, queries.shape[1], chunk_size):
            stop = start + chunk_size
            degree = degrees[:, start:stop]
            if history.shape[1]:

                def attend(q, k, v, degree=degree):
                    return self._attend(q, k, v, degree)

                args = (q[:, :, start:stop], k, v)
                if (
                    self.checkpoint_attention
                    and self.training
                    and torch.is_grad_enabled()
                ):
                    message = checkpoint(attend, *args, use_reentrant=False)
                else:
                    message = attend(*args)
                message = message.transpose(1, 2).reshape(
                    queries.shape[0],
                    degree.shape[1],
                    -1,
                )
                message = self.out_proj[0](message)
                # An empty causal prefix must not receive the output bias.
                message = torch.where(degree[..., None] > 0, message, 0)
            else:
                message = torch.zeros_like(queries[:, start:stop])
                message = message + (q.sum() + k.sum() + v.sum()) * 0
            messages.append(message)
        message = torch.cat(messages, 1) if messages else torch.zeros_like(queries)
        out = queries + self.dropout(message)
        return out + self.dropout(self.ffn(self.norm_ffn(out)))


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
        use_revin=False,
        revin_eps=1e-5,
        memory_level="variable",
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
        if memory_level not in ("variable", "observation"):
            raise ValueError("memory_level must be variable or observation")
        global_args = global_args or {}
        self.num_vars = num_vars or global_args.get("num_of_vals")
        if not self.num_vars:
            raise ValueError("Supply num_vars or global_args[num_of_vals]")
        self.hid_dim, self.receiver_chunk_size = hid_dim, receiver_chunk_size
        self.use_revin = use_revin
        self.revin = MaskedRevIN(self.num_vars, revin_eps)
        self.encoder = nn.Linear(1, hid_dim, bias=use_bias)
        self.variable = nn.Embedding(self.num_vars, hid_dim)
        self.time_embedding = TimeEmbedding(hid_dim, time_embedding_type)
        self.query_time_embedding = TimeEmbedding(hid_dim, time_embedding_type)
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
        self.query_decoder = TargetQueryDecoder(
            hid_dim,
            node_dim,
            self.num_vars,
            dropout,
            use_bias,
            use_norm,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            attention_backend=attention_backend,
            attention_dtype=attention_dtype,
            attention_dropout=attention_dropout,
            checkpoint_attention=checkpoint_attention,
        )
        self.readout = nn.Sequential(
            nn.Linear(hid_dim, hid_dim, bias=use_bias),
            nn.SiLU(),
            nn.Linear(hid_dim, 1, bias=use_bias),
        )
        self.memory_level = memory_level
        self.history_encoder = (
            VariableHistoryEncoder(hid_dim, use_bias, use_norm)
            if memory_level == "variable" else None
        )

    def protocol(self):
        return {
            "architecture": (
                "joint observation Graph Transformer v3 variable-memory query decoder"
                if self.memory_level == "variable"
                else "joint observation Graph Transformer v2 query decoder"
            ),
            "encoder_nodes": "historical X/Y observations only; no forecast tokens",
            "relations": "all variable pairs with source_time <= receiver_time",
            "joint_time_variable_attention": True,
            "total_layers": len(self.layers) + 1,
            "encoder_layers": len(self.layers),
            "decoder_layers": 1,
            "num_heads": self.layers[0].num_heads,
            "use_time_bias": self.layers[0].use_time_bias,
            "use_variable_bias": self.layers[0].use_variable_bias,
            "bias_implementation": "augmented_QK",
            "forecast_queries_in_encoder": False,
            "forecast_queries_in_decoder": True,
            "query_initialization": "separate target-time embedding + shared variable embedding",
            "decoder": "pre-LN cross-attention Q=targets, K/V=historical memory; residual + FFN residual",
            "decoder_relations": (
                "targets read observed-variable summaries after the history cutoff; no target-to-target attention"
                if self.memory_level == "variable"
                else "historical source_time <= target_time; no target-to-target attention"
            ),
            "memory_level": self.memory_level,
            "variable_pooling_stages": int(self.memory_level == "variable"),
            "history_aggregation": (
                "per-node MLP; shared-identity-conditioned within-variable attention; one token per observed variable"
                if self.memory_level == "variable" else "none; all observation states"
            ),
            "empty_variable_memory": "excluded, not zero-padded as a valid key",
            "readout": "per-target Linear(d,d) -> SiLU -> Linear(d,1)",
            "mean_pooling": False,
            "global_skip_mix": False,
            "future_x": "never used, even when present in the raw batch",
            "density": False,
            "rolling_windows": False,
            "revin": {
                "enabled": self.use_revin,
                "method": "per-sample per-variable historical mean/std, no affine",
                "eps": self.revin.eps,
                "statistics": "valid historical X/Y only; detached; observation-weighted",
                "missing_history": "mean=0, scale=1",
                "single_observation": "observed mean, scale=1",
                "inverse": "after MLP; corresponding target variable statistics",
                "loss_scale": "same as input to model, after RevIN inverse",
                "forecast_origin": "all targets at or after latest history when enabled",
            },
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
        return h

    def forecast_from_observations(self, h, times, ids, target_times, target_ids):
        # Source variable identities already participate in historical encoding.
        # Decoder queries use only desired output time/variable coordinates.
        target_time = time_features(
            self.query_time_embedding,
            target_times[None],
            torch.ones_like(target_times[None], dtype=torch.bool),
        )[0]
        queries = target_time + self.variable(target_ids)
        if self.memory_level == "variable":
            # A variable token summarizes the whole window, including graph
            # messages from other variables. It becomes available at the global
            # history cutoff, not the last observation time of that variable.
            if len(times) and len(target_times) and target_times.min() < times.max():
                raise ValueError(
                    "Variable history summaries require targets at or after all "
                    "historical observations; earlier queries need prefix pooling"
                )
            h, _ = self.history_encoder(h, ids, self.variable(ids))
            times = times.max().expand(len(h)) if len(times) else times
        decoded = self.query_decoder(
            queries[None],
            h[None],
            times[None],
            target_times[None],
            self.receiver_chunk_size,
        )[0]
        return self.readout(decoded).squeeze(-1)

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
        if self.use_revin:
            values, revin_stats = self.revin.normalize(values, ids, observed)
        output = torch.zeros_like(values)
        for b in range(len(values)):
            source = torch.where(observed[b])[0]
            destinations = torch.where(target[b])[0]
            if not len(destinations):
                continue
            if (
                self.use_revin
                and len(source)
                and times[b, destinations].min() < times[b, source].max()
            ):
                raise ValueError(
                    "Full-history RevIN requires forecast times at or after all "
                    "historical observations; earlier queries need prefix statistics"
                )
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
        if self.use_revin:
            output = self.revin.denormalize(output, ids, revin_stats)
            output = torch.where(target, output, 0)
        return output[..., None]

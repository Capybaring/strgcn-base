"""Selected observation graph, variable means and relation-guided decoding.

Forecast target rows remain in the batch for loss alignment, but never become
historical encoder nodes or decoder keys/values. Only target time/variable
coordinates initialize decoder queries. Declared known future X may be inputs;
future Y values are never inputs. selection_top_k=None retains the legacy path.
use_association=False instead removes the whole selection module while retaining
the current known-future-X and plain observation-query input protocol.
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
from .VariableSelection import (
    MeanVariablePool, VariableAssociation, append_association, selected_joint_plan,
    compact_selected_joint_plan,
)


class JointObservationLayer(GraphAttentionLayer):
    """Reuse content/time/variable SDPA, updating every known observation.

    Relation ID 2 is only the existing packed-list tag. It does NOT impose
    ExEn's X->Y relation: the supplied plan contains all causal observed pairs.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, relations=(2,), **kwargs)

    def enable_association(self):
        self.association_strength = nn.Parameter(torch.ones(self.num_heads))

    def _qkv(self, h, p, ids, index, window_state=None):
        q, k, v = super()._qkv(h, p, ids, index)
        if window_state is not None:
            q, k, v = append_association(
                q, k, v, ids, ids, window_state, self.association_strength
            )
        return q, k, v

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

    def enable_association(self):
        self.association_strength = nn.Parameter(torch.ones(self.num_heads))

    def forward_selected(self, queries, memory, target_ids, memory_ids, context, chunk_size,
                         optimize_plain=False):
        """Forecast-origin readout; context=None disables all decoder selection/bias.

        Both paths preserve access to the declared known-X trajectory, including
        times later than a particular forecast target. They never read Y labels.
        """
        q = self._heads(self.q_proj[0](self.norm_attention(queries))) / math.sqrt(self.head_dim)
        normalized = self.norm_history(memory)
        k = self._heads(self.k_proj[0](normalized))
        v = self._heads(self.v_proj[0](normalized))
        if context is None:
            allowed = None if optimize_plain else torch.ones(
                queries.shape[1], memory.shape[1], dtype=torch.bool, device=queries.device)
        else:
            q, k, v = append_association(
                q, k, v, target_ids, memory_ids, context, self.association_strength
            )
            allowed = (~context.exogenous[memory_ids[0]])[None, :].expand(queries.shape[1], -1)
            allowed = allowed | context.selected[memory_ids[0]][:, target_ids[0]].T
        messages = []
        for start in range(0, queries.shape[1], chunk_size):
            stop = min(start + chunk_size, queries.shape[1])
            mask = None if allowed is None else allowed[start:stop][None, None]

            def attend(qq, kk, vv, mask=mask):
                dtype = qq.dtype
                if qq.device.type == 'cuda' and self.attention_dtype != 'float32':
                    name = self.attention_dtype
                    if name == 'auto':
                        with torch.cuda.device(qq.device):
                            name = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
                    qq, kk, vv = (a.to(getattr(torch, name)) for a in (qq, kk, vv))
                probability = self.attention_dropout if self.training else 0.
                if self.backend == 'sdpa':
                    result = torch.nn.functional.scaled_dot_product_attention(
                        qq, kk, vv, attn_mask=mask, dropout_p=probability, scale=1.
                    )
                else:
                    logits = qq @ kk.transpose(-1, -2)
                    if mask is None:
                        weights = logits.softmax(-1)
                    else:
                        logits = logits.masked_fill(~mask, -torch.inf)
                        logits = torch.where(mask.any(-1, keepdim=True), logits, 0.)
                        weights = torch.where(mask, logits.softmax(-1), 0.)
                    weights = torch.nn.functional.dropout(weights, probability, self.training)
                    result = weights @ vv
                return result[..., :self.head_dim].to(dtype)

            if memory.shape[1]:
                args = (q[:, :, start:stop], k, v)
                result = checkpoint(attend, *args, use_reentrant=False) if (
                    self.checkpoint_attention and self.training and torch.is_grad_enabled()
                ) else attend(*args)
                result = result.transpose(1, 2).reshape(1, stop-start, -1)
                message = self.out_proj[0](result)
                if mask is not None:
                    message = torch.where(mask[:, 0].any(-1)[..., None], message, 0.)
            else:
                message = torch.zeros_like(queries[:, start:stop]) + (q.sum()+k.sum()+v.sum())*0
            messages.append(message)
        message = torch.cat(messages, 1) if messages else torch.zeros_like(queries)
        out = queries + self.dropout(message)
        return out + self.dropout(self.ffn(self.norm_ffn(out)))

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
        use_time_bias=False,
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
        selection_top_k=2,
        include_future_x=True,
        decoder_association=True,
        optimize_observation=True,
        association_encoder='mlp_mean',
        tcn_layers=8,
        tcn_kernel_size=3,
        use_association=True,
        staged_time_gap=False,
        edge_hidden_dim=8,
        edge_chunk_size=64,
        edge_score_mode='pair_mlp',
    ):
        super().__init__()
        if staged_time_gap and (use_association or decoder_association or memory_level != 'observation'
                                or use_variable_bias or use_time_bias or n_layer != 2):
            raise ValueError('Staged time-gap graph requires two layers, no association/bias, and plain observation readout')
        if staged_time_gap and (edge_hidden_dim < 1 or edge_chunk_size < 1):
            raise ValueError('Edge hidden dimension and chunk size must be positive')
        self.staged_time_gap = staged_time_gap
        self.edge_score_mode = edge_score_mode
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
        if selection_top_k is not None and (
            not isinstance(selection_top_k, int) or isinstance(selection_top_k, bool) or selection_top_k < 1
        ):
            raise ValueError("selection_top_k must be a positive integer or None for legacy mode")
        if selection_top_k is not None and use_time_bias:
            raise ValueError("Selected graph uses node time encoding, not attention time bias")
        if not isinstance(include_future_x, bool):
            raise ValueError("include_future_x must be boolean")
        if not isinstance(decoder_association, bool):
            raise ValueError("decoder_association must be boolean")
        if not isinstance(optimize_observation, bool):
            raise ValueError("optimize_observation must be boolean")
        if not isinstance(use_association, bool):
            raise ValueError("use_association must be boolean")
        if not use_association and (memory_level != 'observation' or decoder_association):
            raise ValueError("Graph-only mode requires a plain observation decoder")
        if not decoder_association and (memory_level != 'observation' or (use_association and selection_top_k is None)):
            raise ValueError("Plain observation decoder requires memory_level=observation and a selected encoder")
        if use_association and selection_top_k is None and include_future_x:
            raise ValueError("Legacy graph requires include_future_x=False")
        global_args = global_args or {}
        self.num_vars = num_vars or global_args.get("num_of_vals")
        if not self.num_vars:
            raise ValueError("Supply num_vars or global_args[num_of_vals]")
        self.hid_dim, self.receiver_chunk_size = hid_dim, receiver_chunk_size
        self.use_association = use_association
        self.selection_top_k = selection_top_k if use_association else None
        self.include_future_x = include_future_x
        self.decoder_association = decoder_association
        self.optimized_observation = optimize_observation and not decoder_association
        exogenous_ids = exogenous_var_indices
        if exogenous_ids is None:
            exogenous_ids = global_args.get('exogenous_var_indices')
        self.register_buffer('exogenous_ids', None if exogenous_ids is None else torch.as_tensor(exogenous_ids, dtype=torch.long), persistent=False)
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
            (MeanVariablePool() if selection_top_k is not None else VariableHistoryEncoder(hid_dim, use_bias, use_norm))
            if memory_level == "variable" else None
        )
        self.association = None
        if staged_time_gap:
            from .TimeGapGraph import FixedSineTime, TimeGapGraphLayer
            self.encoder = nn.Linear(1 + hid_dim, hid_dim, bias=use_bias)
            self.time_embedding = FixedSineTime(hid_dim)
            self.query_time_embedding = FixedSineTime(hid_dim)
            self.layers = nn.ModuleList([TimeGapGraphLayer(hid_dim, num_heads, dropout,
                ffn_multiplier, stage, edge_chunk_size, edge_hidden_dim,
                checkpoint_attention, use_bias, use_norm, edge_score_mode) for stage in ('within', 'cross')])
        if use_association and selection_top_k is not None:
            self.association = VariableAssociation(hid_dim, self.num_vars, selection_top_k,
                association_encoder, tcn_layers, tcn_kernel_size)
            for layer in self.layers:
                layer.enable_association()
            self.query_decoder.enable_association()

    def protocol(self):
        result = {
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
        if self.association is not None:
            result.update(
                architecture='selected joint observation Graph Transformer v4',
                encoder_nodes=('historical X/Y and declared known future X; no Y forecast tokens'
                               if self.include_future_x else 'historical X/Y only; no forecast tokens'),
                relations='Top-K X->Y; other directions unchanged; direct graph edges source_time <= receiver_time',
                selection_top_k=self.selection_top_k,
                association='mean of per-node MLP features; sample-specific scaled X/Y dot products; stable top-K per Y',
                association_inputs='historical Y and all available known X in the window',
                association_bias='differentiable score added in graph attention and query attention, separately learned head strengths',
                selection_semantics='predictive association, not causal discovery; direct X->Y edges only, indirect paths remain',
                strict_node_causality=False,
                variable_pooling_stages=2 if self.memory_level == 'variable' else 1,
                history_aggregation='arithmetic mean of final states per observed variable' if self.memory_level == 'variable' else 'all final observation states',
                mean_pooling=True,
                future_x='all declared known future X; forecast-origin known-trajectory assumption' if self.include_future_x else 'disabled',
                decoder_relations='all Y memories plus selected X memories; no target-time cutoff on known X; association bias; no target-to-target attention',
                encoder_mean_pooling=True,
                decoder_mean_pooling=self.memory_level == 'variable',
                decoder_association=self.decoder_association,
                decoder_mode='associated' if self.decoder_association else 'observation',
                optimized_observation=self.optimized_observation,
            )
            if not self.decoder_association:
                result.update(
                    architecture='selected joint observation Graph Transformer v4 plain observation decoder',
                    association_bias='differentiable score added in graph encoder only; no decoder association bias or selection',
                    decoder_relations='all valid encoded history Y/X and declared known future X observations; no target-time cutoff; no association mask/bias; no target-to-target attention',
                )
            result['association_encoder'] = self.association.encoder_type
            if self.association.encoder_type == 'tcn':
                result.update(
                    architecture='joint observation graph with TCN variable association features',
                    association='shared causal TCN per time-sorted variable; last valid position; scaled X/Y scores',
                    encoder_mean_pooling=False, variable_pooling_stages=int(self.memory_level == 'variable'),
                    mean_pooling=self.memory_level == 'variable',
                    tcn_layers=len(self.association.feature.blocks),
                    tcn_receptive_field_observations=self.association.feature.receptive_field,
                    tcn_input='existing value + real-time + variable node encoding; no interpolation or extra delta-time',
                )
        if not self.use_association:
            result.update(
                architecture='joint observation graph attention without variable association or selection',
                encoder_nodes=('historical X/Y and declared known future X; no Y forecast tokens'
                               if self.include_future_x else 'historical observations only; no forecast tokens'),
                relations='all variable pairs; direct graph edges source_time <= receiver_time',
                use_association=False, selection_top_k=None, association_encoder=None,
                association='disabled; no variable feature aggregation, S matrix or Top-K',
                association_bias='disabled in encoder and decoder',
                variable_pooling_stages=0, mean_pooling=False, encoder_mean_pooling=False,
                decoder_mean_pooling=False, decoder_association=False, decoder_mode='observation',
                optimized_observation=self.optimized_observation,
                future_x='all declared known future X; forecast-origin known-trajectory assumption' if self.include_future_x else 'disabled',
                decoder_relations='all valid encoded history Y/X and declared known future X observations; no target-time cutoff; no association mask/bias; no target-to-target attention',
                strict_node_causality=False,
            )
        if self.staged_time_gap:
            result.update(architecture='two-stage causal time-gap graph attention',
                node_encoding='Linear([scalar value || fixed sine/cosine real time]) + variable embedding',
                relations='stage 1 X->X and Y->Y; stage 2 X->Y only; source_time <= receiver_time in both',
                edge_features='raw time difference in dataset timestamp units, concatenated with receiver/source features in a shared per-head MLP',
                edge_hidden_dim=self.layers[0].edge_dim,
                edge_chunk_size=self.layers[0].chunk_size,
                encoder_x_reads_y=False, query_time_encoding='fixed sine/cosine',
                time_interval_is_density=False)
            result['edge_score_mode'] = self.edge_score_mode
            if self.edge_score_mode == 'dot_linear':
                result.update(architecture='two-stage causal QKV graph attention with linear time-gap bias',
                    edge_features='e_ij^r = q_i^r dot k_j^r / sqrt(d_head) + w_r * (t_i-t_j); no intercept',
                    edge_hidden_dim=None, gap_bias_initialization='zero slope per head',
                    attention_scoring='scaled_dot_product_plus_linear_gap')
        return result

    def _encode_selected(self, values, times, ids, roles):
        valid = torch.ones_like(ids, dtype=torch.bool)
        h0 = self.encoder(values[..., None]) + time_features(self.time_embedding, times, valid) + self.variable(ids)
        context = self.association(h0[0], ids[0], roles[0], self.variable.weight, self.exogenous_ids,
                                   optimized=self.optimized_observation, times=times[0])
        if not ids.numel():
            return h0, context
        # Keep original RNG assignment if stochastic attention dropout is used.
        compact = self.optimized_observation and not any(
            layer.training and layer.attention_dropout > 0 for layer in self.layers)
        planner = compact_selected_joint_plan if compact else selected_joint_plan
        plan = planner(times, ids, roles, context)
        h = h0
        for layer in self.layers:
            h = layer(h, None, ids, None, valid, times, roles, self.receiver_chunk_size,
                      sparse_plan=plan, window_state=context)
        return h, context

    def encode_observations(self, values, times, ids, roles):
        """Encode one sample's actual observed rows, never future Y labels."""
        if self.staged_time_gap:
            h = self.encoder(torch.cat((values[..., None], self.time_embedding(times)), -1)) + self.variable(ids)
            for layer in self.layers:
                h = layer(h[0], times[0], roles[0])[None]
            return h
        if self.association is not None:
            return self._encode_selected(values, times, ids, roles)[0]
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

    def forecast_from_observations(self, h, times, ids, target_times, target_ids, context=None):
        # Source variable identities already participate in historical encoding.
        # Decoder queries use only desired output time/variable coordinates.
        target_time = time_features(
            self.query_time_embedding,
            target_times[None],
            torch.ones_like(target_times[None], dtype=torch.bool),
        )[0]
        queries = target_time + self.variable(target_ids)
        if context is not None or not self.use_association:
            if self.memory_level == 'variable':
                h, memory_ids = self.history_encoder(h, ids)
            else:
                memory_ids = ids
            decoded = self.query_decoder.forward_selected(
                queries[None], h[None], target_ids[None], memory_ids[None],
                context if self.decoder_association else None,
                self.receiver_chunk_size,
                optimize_plain=self.optimized_observation and not (
                    self.query_decoder.training and self.query_decoder.attention_dropout > 0),
            )[0]
            return self.readout(decoded).squeeze(-1)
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
        historical = valid & ((batch_node_type == 0) | (batch_node_type == 1))
        observed = historical | (valid & (batch_node_type == 2) & self.include_future_x)
        values = torch.where(observed, batch_value, 0)
        times = torch.where(observed | target, batch_timestamp, 0)
        ids = torch.where(valid, batch_var_idx, 0).long()
        if not torch.isfinite(values).all() or not torch.isfinite(times).all():
            raise ValueError("Known values and valid timestamps must be finite")
        if self.use_revin:
            _, revin_stats = self.revin.normalize(values, ids, historical)
            values = (values - revin_stats['mean'].gather(1, ids)) / revin_stats['scale'].gather(1, ids)
            values = torch.where(observed, values, 0).to(batch_value.dtype)
        output = torch.zeros_like(values)
        for b in range(len(values)):
            source = torch.where(observed[b])[0]
            destinations = torch.where(target[b])[0]
            if not len(destinations):
                continue
            if (
                self.association is not None and historical[b].any()
                and times[b, destinations].min() < times[b, historical[b]].max()
            ):
                raise ValueError("Whole-window selection requires targets at or after all historical observations")
            if (
                self.use_revin
                and historical[b].any()
                and times[b, destinations].min() < times[b, historical[b]].max()
            ):
                raise ValueError(
                    "Full-history RevIN requires forecast times at or after all "
                    "historical observations; earlier queries need prefix statistics"
                )
            context = None
            if self.association is not None:
                encoded, context = self._encode_selected(
                    values[b, source][None], times[b, source][None], ids[b, source][None],
                    batch_node_type[b, source][None],
                )
                encoded = encoded[0]
            elif len(source):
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
                context=context,
            )
            output[b, destinations] = prediction
        if self.use_revin:
            output = self.revin.denormalize(output, ids, revin_stats)
            output = torch.where(target, output, 0)
        return output[..., None]

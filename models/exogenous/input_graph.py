"""Joint-history observation attention before the native backbone encoder.

Matches the full model's node encoding, pre-LN and relation score, but retains
the plugin's scalar readout and zero-gated residual on original Y values.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.STRGCN.relation_attention import relation_qkv
from models.STRGCN.TimeEmbedding import TimeEmbedding

from .fusion import Observations


class InputGraphAdapter(nn.Module):
    def __init__(
        self,
        num_vars,
        hidden=32,
        heads=4,
        chunk_size=128,
        use_time_bias=True,
        use_variable_bias=True,
        node_dim=16,
        use_norm=True,
        time_embedding_type="rbf",
    ):
        super().__init__()
        if (
            min(num_vars, hidden, heads, chunk_size, node_dim) < 1
            or hidden % heads
            or hidden % 2
        ):
            raise ValueError(
                "Positive dimensions required; hidden must be even and divisible by heads"
            )
        self.hidden, self.heads, self.width = hidden, heads, hidden // heads
        self.chunk_size = chunk_size
        self.node_dim = node_dim
        self.use_norm = use_norm
        self.use_time_bias, self.use_variable_bias = use_time_bias, use_variable_bias
        self.value = nn.Linear(1, hidden)
        self.variable = nn.Embedding(num_vars, hidden)
        if time_embedding_type not in ("rbf", "rope", "transformer"):
            raise ValueError("Use rbf, rope or transformer time embeddings")
        self.time = TimeEmbedding(hidden, time_embedding_type)
        self.norm = nn.LayerNorm(hidden) if use_norm else nn.Identity()
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        if use_time_bias:
            self.bias_time = TimeEmbedding(hidden, time_embedding_type)
            self.time_strength = nn.Parameter(torch.ones(heads))
        if use_variable_bias:
            self.u = nn.Embedding(num_vars, heads * node_dim)
            self.w = nn.Embedding(num_vars, heads * node_dim)
            self.variable_strength = nn.Parameter(torch.full((heads,), 0.01))
        self.out = nn.Linear(hidden, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def protocol(self):
        return {
            "architecture": "aligned joint-history input graph transformer v2",
            "interface": "observed Y scalar residual before native backbone encoding",
            "source": "historical X and Y observations (roles 0/1); only Y is written back",
            "mask": "physical historical source_time <= historical Y receiver_time, including self",
            "allow_future_x": False,
            "graph_layers": 1,
            "plugin_hidden": self.hidden,
            "plugin_heads": self.heads,
            "relation_node_dim": self.node_dim,
            "pre_attention_layer_norm": self.use_norm,
            "time_embedding_type": self.time.time_embedding_type,
            "independent_input_and_bias_time_encoding": self.use_time_bias,
            "shared_score_implementation": "models.STRGCN.relation_attention.relation_qkv",
            "ffn": False,
            "use_time_bias": self.use_time_bias,
            "use_variable_bias": self.use_variable_bias,
            "density": False,
            "star_neighborhood": False,
            "reference_calibration_required": False,
            "input_residual_gate_init": 0.0,
        }

    def _heads(self, x):
        return x.reshape(*x.shape[:-1], self.heads, self.width).transpose(1, 2)

    def _encode(self, observations):
        valid = observations.valid.bool()
        times = torch.where(valid, observations.times, 0)
        ids = torch.where(valid, observations.variables, 0).long()
        values = torch.where(valid, observations.values, 0)
        p0 = self.time(times, valid)
        if p0.ndim == 2:
            p0 = p0.unsqueeze(0)
        h = self.value(values[..., None]) + self.variable(ids) + p0
        p = self.bias_time(times, valid) if self.use_time_bias else None
        if p is not None and p.ndim == 2:
            p = p.unsqueeze(0)
        return h, p, times, ids

    def forward(self, x: Observations, y: Observations):
        """Read all causal historical X/Y, retaining scalar Y-only writeback."""
        if not y.valid.any():
            return y.values
        history = Observations(
            *(
                torch.cat([getattr(x, name), getattr(y, name)], 1)
                for name in ("values", "times", "variables", "valid")
            )
        )
        h, p, times, ids = self._encode(history)
        normalized = self.norm(h)
        q, k, v = relation_qkv(
            self.q(normalized),
            self.k(normalized),
            self.v(normalized),
            self.heads,
            time_features=p,
            time_strength=self.time_strength if self.use_time_bias else None,
            variable_u=self.u(ids) if self.use_variable_bias else None,
            variable_v=self.w(ids) if self.use_variable_bias else None,
            variable_strength=self.variable_strength
            if self.use_variable_bias
            else None,
        )
        q = q[:, :, x.values.shape[1] :]
        ty = times[:, x.values.shape[1] :]
        blocks = []
        for start in range(0, y.values.shape[1], self.chunk_size):
            end = start + self.chunk_size
            legal = (
                y.valid[:, start:end, None].bool()
                & history.valid[:, None].bool()
                & (times[:, None] <= ty[:, start:end, None])
            )

            def attend(q_block, key, value, allowed):
                return F.scaled_dot_product_attention(
                    q_block, key, value, attn_mask=allowed[:, None], scale=1.0
                )[..., : self.width]

            args = (q[:, :, start:end], k, v, legal)
            message = (
                checkpoint(attend, *args, use_reentrant=False)
                if self.training and torch.is_grad_enabled()
                else attend(*args)
            )
            message = message.transpose(1, 2).reshape(
                y.values.shape[0], -1, self.hidden
            )
            delta = self.out(message).squeeze(-1)
            blocks.append(torch.where(legal.any(-1), delta, 0))
        delta = torch.cat(blocks, 1)
        return torch.where(y.valid.bool(), y.values + self.gate * delta, y.values)

    def enhance_inputs(self, batch, backbone_ids, target_count):
        """Gather actual packed Y observations; scatter into a fresh value tensor.

        Patch layouts have per-value times; mTAN has one timestamp per row.
        Gathering from the native layout preserves duplicate observations without
        matching floating-point timestamps or changing labels/masks/times.
        """
        prefix = (
            "batch_backbone_mtan_"
            if "batch_backbone_mtan_values" in batch
            else "batch_backbone_"
        )
        values, times, mask = (
            batch[prefix + name] for name in ("values", "times", "mask")
        )
        enhanced = values.clone()
        ids = torch.as_tensor(backbone_ids, device=values.device, dtype=torch.long)
        for b in range(values.shape[0]):
            coordinates = torch.nonzero(
                mask[b, ..., :target_count].bool(), as_tuple=True
            )
            source = torch.where(
                batch["batch_pad_mask"][b].bool() & (batch["batch_node_type"][b] == 0)
            )[0]
            if not len(coordinates[0]):
                continue
            y_values = values[b][coordinates][None]
            y_times = (
                times[b][coordinates]
                if times.ndim == values.ndim
                else times[b][coordinates[0]]
            )[None]
            y = Observations(
                y_values,
                y_times,
                ids[coordinates[-1]][None],
                torch.ones_like(y_values, dtype=torch.bool),
            )
            x_values = batch["batch_value"][b, source][None]
            x = Observations(
                x_values,
                batch["batch_timestamp"][b, source][None],
                batch["batch_var_idx"][b, source][None],
                torch.ones_like(x_values, dtype=torch.bool),
            )
            enhanced[(b, *coordinates)] = self(x, y)[0]
        return {**batch, prefix + "values": enhanced}

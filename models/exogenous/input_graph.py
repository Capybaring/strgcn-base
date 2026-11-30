"""One X-to-Y observation attention step before the native backbone encoder.

Uses STRGCN-style continuous-time and directed variable relation biases, with
content Q/K attention. No density, Voronoi construction, FFN or graph stacking.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.STRGCN.TimeEmbedding import TimeEmbedding

from .fusion import Observations


class InputGraphAdapter(nn.Module):
    def __init__(
        self,
        num_vars,
        hidden=32,
        heads=2,
        chunk_size=128,
        use_time_bias=True,
        use_variable_bias=True,
    ):
        super().__init__()
        if min(num_vars, hidden, heads, chunk_size) < 1 or hidden % heads or hidden % 2:
            raise ValueError(
                "Positive dimensions required; hidden must be even and divisible by heads"
            )
        self.hidden, self.heads, self.width = hidden, heads, hidden // heads
        self.chunk_size = chunk_size
        self.use_time_bias, self.use_variable_bias = use_time_bias, use_variable_bias
        self.value = nn.Linear(1, hidden)
        self.variable = nn.Embedding(num_vars, hidden)
        self.time = TimeEmbedding(hidden, "rbf")
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        if use_time_bias:
            self.time_strength = nn.Parameter(torch.ones(heads))
        if use_variable_bias:
            self.u = nn.Embedding(num_vars, hidden)
            self.w = nn.Embedding(num_vars, hidden)
            self.variable_strength = nn.Parameter(torch.full((heads,), 0.01))
        self.out = nn.Linear(hidden, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def protocol(self):
        return {
            "architecture": "lightweight input graph transformer v1",
            "interface": "observed Y scalar residual before native backbone encoding",
            "source": "raw historical X observations only (role 0)",
            "mask": "physical X source_time <= historical Y receiver_time",
            "allow_future_x": False,
            "graph_layers": 1,
            "plugin_hidden": self.hidden,
            "plugin_heads": self.heads,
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
        p = self.time(times, valid)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        h = self.value(values[..., None]) + self.variable(ids) + p
        return h, p, times, ids

    def forward(self, x: Observations, y: Observations):
        """Enhance only valid Y observations; empty neighborhoods are identity."""
        if not x.valid.any() or not y.valid.any():
            return y.values
        hx, px, tx, ix = self._encode(x)
        hy, py, ty, iy = self._encode(y)
        q = [self._heads(self.q(hy)) / math.sqrt(self.width)]
        k = [self._heads(self.k(hx))]
        v = self._heads(self.v(hx))
        if self.use_time_bias:
            q.append(
                py[:, None].expand(-1, self.heads, -1, -1)
                * self.time_strength[None, :, None, None]
            )
            k.append(px[:, None].expand(-1, self.heads, -1, -1))
        if self.use_variable_bias:
            q.append(
                self._heads(self.u(iy)) * self.variable_strength[None, :, None, None]
            )
            k.append(self._heads(self.w(ix)))
        q, k = (torch.cat([part.to(v.dtype) for part in parts], -1) for parts in (q, k))
        # Equal padded widths permit fused SDPA when the device supports it.
        width = math.ceil(max(q.shape[-1], self.width) / 8) * 8
        q, k, v = (F.pad(a, (0, width - a.shape[-1])) for a in (q, k, v))
        blocks = []
        for start in range(0, y.values.shape[1], self.chunk_size):
            end = start + self.chunk_size
            legal = (
                y.valid[:, start:end, None].bool()
                & x.valid[:, None].bool()
                & (tx[:, None] <= ty[:, start:end, None])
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
            if not len(coordinates[0]) or not len(source):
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

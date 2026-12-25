"""A shared scalar residual attention after the native baseline heads."""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from models.STRGCN.STRGCN_Layer import masked_softmax


def _positions(mask):
    return pad_sequence([row.nonzero().flatten() for row in mask],
                        batch_first=True, padding_value=-1)


class PostHeadExogenousForecast(nn.Module):
    def __init__(self, native, attention_dim, seed, chunk_size, score_budget,
                 static_var_indices=()):
        super().__init__()
        self.native = native
        self.chunk_size = chunk_size
        self.score_budget = score_budget
        self.scale = attention_dim ** -0.5
        self.register_buffer('static_ids', torch.as_tensor(static_var_indices, dtype=torch.long),
                             persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            self.query = nn.Linear(1, attention_dim, bias=False)
            self.key = nn.Linear(1, attention_dim, bias=False)
            self.value = nn.Linear(1, attention_dim, bias=False)
            self.correction = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, **batch):
        base = self.native(**batch).squeeze(-1)
        role = batch['batch_node_type']
        valid = batch['batch_pad_mask'].bool()
        target = valid & batch['batch_pred_mask'].bool() & (role == 3)
        # The record dataset copies baseline conditions into the future for
        # compatibility. Read the historical original once, as the model does.
        static = torch.isin(batch['batch_var_idx'], self.static_ids)
        source = valid & ((role == 0) | ((role == 2) & ~static))
        query_pos, source_pos = _positions(target), _positions(source)
        if not query_pos.numel() or not source_pos.numel():
            return base.unsqueeze(-1)

        query_index, source_index = query_pos.clamp_min(0), source_pos.clamp_min(0)
        clock = batch['batch_timestamp']
        query_time = clock.gather(1, query_index)
        source_time = clock.gather(1, source_index)
        y = base.gather(1, query_index).masked_fill(query_pos < 0, 0.)
        x = batch['batch_value'].gather(1, source_index).masked_fill(source_pos < 0, 0.)
        query = self.query(y[..., None])
        key = self.key(x[..., None]).transpose(1, 2)
        value = self.value(x[..., None])
        chunk_size = min(self.chunk_size, max(1, self.score_budget // source_pos.numel()))

        corrections = []
        for start in range(0, query.shape[1], chunk_size):
            stop = start + chunk_size
            allowed = ((query_pos[:, start:stop, None] >= 0) & (source_pos[:, None, :] >= 0)
                       & (source_time[:, None, :] <= query_time[:, start:stop, None]))
            scores = torch.bmm(query[:, start:stop], key) * self.scale
            weights = masked_softmax(scores.float(), allowed).to(value.dtype)
            context = torch.bmm(weights, value)
            corrections.append(self.correction(context).squeeze(-1))

        delta = torch.cat(corrections, dim=1).to(base.dtype)
        return base.scatter_add(1, query_index, delta).unsqueeze(-1)

    def auxiliary_loss(self):
        if hasattr(self.native, 'auxiliary_loss'):
            return self.native.auxiliary_loss()
        return 0.

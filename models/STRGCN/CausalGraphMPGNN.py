"""Same-variable time graphs condition the Q/K of relation attention.

Time summaries are computed once per variable and history/future segment.
Direct relation/fusion/query edge masks remain causal; whole-segment summaries
are deliberately NOT prefix-causal. No recurrent cells or lag estimator.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .TimeGapGraph import FixedSineTime
from .VariableTemporalGraph import VariableTemporalGraph


class CausalGraphAttention(nn.Module):
    def __init__(self, dim, heads, dropout, chunk_size, score_budget,
                 time_decay=False, backend='sdpa', checkpoint_attention=False,
                 temporal_context=False):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.chunk_size, self.score_budget = chunk_size, score_budget
        self.backend, self.checkpoint_attention = backend, checkpoint_attention
        self.norm = nn.LayerNorm(dim)
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)
        self.rate = nn.Parameter(torch.zeros(heads)) if time_decay else None
        self.context_norm = nn.LayerNorm(dim) if temporal_context else None
        self.q_context = nn.Linear(dim, dim, bias=False) if temporal_context else None
        self.k_context = nn.Linear(dim, dim, bias=False) if temporal_context else None

    def split(self, x):
        return x.reshape(*x.shape[:2], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, query, memory, qt, mt, qvalid, mvalid, qtypes, mtypes,
                source_static, receiver_static=None, temporal_features=None,
                query_context_index=None, memory_context_index=None):
        if not query.shape[1] or not memory.shape[1]:
            return query
        q = self.q(self.norm(query + qtypes))
        normalized = self.norm(memory + mtypes)
        k, v = self.k(normalized), self.split(self.v(normalized))
        if self.context_norm is not None:
            if temporal_features is None or query_context_index is None or memory_context_index is None:
                raise ValueError('Temporal Q/K conditioning requires group features and node-to-group indices')
            context = self.context_norm(temporal_features)
            # Exactly a concatenation projection, factored to project each
            # variable/segment vector only once. V keeps the original input.
            q = q + self.q_context(context)[query_context_index]
            k = k + self.k_context(context)[memory_context_index]
        q, k = self.split(q), self.split(k)
        # Fixed null source: safe all-masked rows and optional refusal of old data.
        k = F.pad(k, (0, 0, 0, 1)); v = F.pad(v, (0, 0, 0, 1))
        rate = F.softplus(self.rate) if self.rate is not None else None
        groups, sources = memory.shape[:2]
        chunk = min(self.chunk_size, max(1, self.score_budget // max(1, groups*self.heads*(sources+1))))
        outputs = []
        for start in range(0, query.shape[1], chunk):
            stop = min(start+chunk, query.shape[1])
            gap = qt[:, start:stop, None]-mt[:, None, :]
            legal = mvalid[:, None, :] & (gap >= 0)
            bias = query.new_zeros(groups, 1, stop-start, sources)
            bias = bias.masked_fill(~legal[:, None], -torch.inf)
            bias = F.pad(bias, (0, 1), value=0.)
            def attend(qq, kk, vv, mask, edge_gap, static_sources, decay_rate):
                if self.backend == 'sdpa' and decay_rate is None:
                    return F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, dropout_p=0.)
                weights = (qq@kk.transpose(-1, -2)/math.sqrt(self.head_dim)+mask).softmax(-1)
                if decay_rate is not None:
                    age = torch.where(static_sources[:,None,:],0.,edge_gap.clamp_min(0))
                    decay = torch.exp(-decay_rate[None,:,None,None]*age[:,None])
                    # Null source has zero V. Keep weight=1 there, and do NOT
                    # normalize again: total real-message strength may decrease.
                    weights = weights*F.pad(decay,(0,1),value=1.)
                return weights@vv
            inputs = (q[:, :, start:stop], k, v, bias, gap, source_static, rate)
            message = checkpoint(attend, *inputs, use_reentrant=False) if (
                self.checkpoint_attention and self.training and torch.is_grad_enabled()) else attend(*inputs)
            message = message.transpose(1, 2).reshape(groups, stop-start, -1)
            original = query[:, start:stop]
            updated = original+self.dropout(self.out(message))
            updated = updated+self.dropout(self.ffn(self.ffn_norm(updated)))
            active = qvalid[:, start:stop] & legal.any(-1)
            if receiver_static is not None:
                active = active & ~receiver_static[:, start:stop]
            outputs.append(torch.where(active[..., None], updated, original))
        return torch.cat(outputs, 1)


class DirectedPrefixMPGNN(nn.Module):
    """M(h_X)=MLP(LN(h_X+type)); mean legal messages; residual MLP update.

    Sorted timestamp prefix sums implement exactly the directed edge reduction.
    No edge-by-channel tensor, attention normalization, lag gate or GRU.
    """
    def __init__(self, dim, dropout):
        super().__init__()
        self.source_norm = nn.LayerNorm(dim)
        self.message = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.receiver_norm = nn.LayerNorm(dim)
        self.update = nn.Sequential(nn.Linear(2*dim, 2*dim), nn.SiLU(), nn.Linear(2*dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, y, x, yt, xt, yvalid, historical_x, ytypes, xtypes):
        if not x.shape[1] or not y.shape[1]:
            return y
        messages = self.message(self.source_norm(x+xtypes))
        messages = torch.where(historical_x[..., None], messages, 0.)
        prefix = F.pad(messages.cumsum(1), (0, 0, 1, 0))
        count = F.pad(historical_x.long().cumsum(1), (1, 0))
        degree = torch.searchsorted(xt.contiguous(), yt.contiguous(), right=True)
        rows = torch.arange(len(y), device=y.device)[:, None]
        n = count[rows, degree]
        mean = prefix[rows, degree]/n.clamp_min(1)[..., None]
        update = self.update(torch.cat((self.receiver_norm(y+ytypes), mean), -1))
        return torch.where((yvalid & (n > 0))[..., None], y+self.dropout(update), y)


class CausalGraphMPGNN(nn.Module):
    def __init__(self, c_in=1, c_out=1, hid_dim=32, num_heads=4, n_layer=1,
                 dropout=.1, receiver_chunk_size=256, include_future_x=True,
                 static_var_indices=None, exogenous_var_indices=None, num_vars=None,
                 attention_backend='sdpa', checkpoint_messages=False,
                 attention_score_budget=4194304, use_time_value_gate=False,
                 use_temporal_graph=True, global_args=None):
        super().__init__()
        g = global_args or {}
        num_vars = num_vars or g.get('num_of_vals')
        if not num_vars or c_in != 1 or c_out != 1:
            raise ValueError('Supply num_vars and scalar input/output dimensions')
        if hid_dim < 2 or hid_dim % 2 or num_heads < 1 or hid_dim % num_heads:
            raise ValueError('Use an even hidden dimension divisible by num_heads')
        if min(n_layer, receiver_chunk_size, attention_score_budget) < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid depth, chunk size, score budget or dropout')
        if attention_backend not in ('sdpa', 'reference'):
            raise ValueError('attention_backend must be sdpa or reference')
        if use_temporal_graph and use_time_value_gate:
            raise ValueError('Use temporal graphs OR legacy time-value gates, not both')
        exo = list(exogenous_var_indices if exogenous_var_indices is not None else g.get('exogenous_var_indices', []))
        fixed = list(static_var_indices if static_var_indices is not None else g.get('static_var_indices', []))
        if any(i < 0 or i >= num_vars for i in exo+fixed) or not set(fixed) <= set(exo):
            raise ValueError('Static variables must be valid exogenous variables')
        self.num_vars, self.hid_dim = num_vars, hid_dim
        self.include_future_x = include_future_x
        self.use_time_value_gate = use_time_value_gate
        self.use_temporal_graph = use_temporal_graph
        self.register_buffer('is_exo', torch.tensor([i in exo for i in range(num_vars)]))
        self.register_buffer('is_static', torch.tensor([i in fixed for i in range(num_vars)]))
        self.time = FixedSineTime(hid_dim)
        self.encoder = nn.Linear(1+hid_dim, hid_dim)
        self.variable = nn.Embedding(num_vars, hid_dim)
        self.node_type = nn.Embedding(4, hid_dim)
        options = dict(dim=hid_dim, heads=num_heads, dropout=dropout, chunk_size=receiver_chunk_size,
                       score_budget=attention_score_budget, backend=attention_backend,
                       checkpoint_attention=checkpoint_messages)
        self.layers = nn.ModuleList([CausalGraphAttention(**options, time_decay=use_time_value_gate,
            temporal_context=use_temporal_graph) for _ in range(n_layer)])
        self.fusion = DirectedPrefixMPGNN(hid_dim, dropout)
        self.query_y = CausalGraphAttention(**options)
        self.query_x = CausalGraphAttention(**options)
        self.readout = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.SiLU(), nn.Linear(hid_dim, 1))
        self.temporal_graph = VariableTemporalGraph(hid_dim, num_heads, dropout,
            receiver_chunk_size, attention_score_budget, checkpoint_messages) if use_temporal_graph else None

    def protocol(self):
        return dict(architecture='CausalGraphMPGNN v1.8 separate temporal graph and relation attention',
            feature_operator='causal relation attention; Q/K conditioned on whole-segment variable time summaries; V=node only' if self.use_temporal_graph else 'legacy content attention',
            fusion='historical X -> historical Y ONLY; source-only MLP messages, legal-edge mean, residual MLP update',
            fusion_implementation='sorted timestamp prefix sums; no pairwise hidden features',
            decoder='future Y queries read fused history Y then time-visible history/known-future X',
            include_future_x=self.include_future_x, static_var_indices=torch.where(self.is_static)[0].tolist(),
            static='earliest baseline; unchanged as receiver; no source age penalty',
            future_x_to_historical_y=False, lag_relation=False, gru=False, no_top_k=True,
            feature_prefix_causal=not self.use_temporal_graph, prefix_causal=not self.use_temporal_graph, auxiliary_loss=False,
            time_decay=self.use_time_value_gate, time_encoding=True, history_bidirectional=False,
            time_value_gate=self.use_time_value_gate, time_key_gate=False, mpgnn_time_decay=False,
            time_decay_location='attention_message' if self.use_time_value_gate else 'none',
            attention_logit_time_bias=False, query_time_value_gate=False,
            message_gate='alpha=softmax(QK/sqrt(d)+mask); output=sum(alpha*exp(-softplus(rate)*age)*V); no renormalization' if self.use_time_value_gate else None,
            rate_initialization='per head, softplus(0)=log(2); static gate=1' if self.use_time_value_gate else None,
            temporal_graph=self.use_temporal_graph,
            temporal_graph_groups='sample x variable x segment (historical Y / historical X / known-future X)',
            temporal_graph_edges='same-variable, same-segment; signed real timestamp differences; bidirectional',
            temporal_graph_operator='learned per-head weights from 6 interval bases; node-value aggregation, residual FFN, masked mean',
            temporal_graph_passes=1 if self.use_temporal_graph else 0,
            temporal_graph_pooling='whole segment; no target-time prefix pooling',
            temporal_context_in='feature Q/K only; concat-equivalent factored projections',
            temporal_query_conditioning=False, future_query_prefix_causal=not self.use_temporal_graph,
            fusion_history_time_constraint=True, direct_historical_x_query=True,
            attention_layout='length-bucketed same-variable time graphs; chunked relation SDPA; fixed null source',
            parameter_count=sum(p.numel() for p in self.parameters()))

    def forward(self, batch_value, batch_timestamp, batch_var_idx, batch_node_type=None,
                batch_pred_mask=None, batch_pad_mask=None, **unused):
        if batch_node_type is None or batch_pred_mask is None or batch_value.ndim != 2:
            raise ValueError('Explicit [B,L] values, roles and target mask required')
        valid = torch.ones_like(batch_value, dtype=torch.bool) if batch_pad_mask is None else batch_pad_mask.bool()
        if any(x.shape != batch_value.shape for x in
               (batch_timestamp, batch_var_idx, batch_node_type, batch_pred_mask, valid)):
            raise ValueError('All node tensors must have shape [B,L]')
        for x, limit in ((batch_var_idx, self.num_vars), (batch_node_type, 4)):
            chosen = x[valid]
            if not torch.isfinite(chosen).all() or (chosen != chosen.long()).any() or ((chosen < 0) | (chosen >= limit)).any():
                raise ValueError('Invalid variable IDs or roles')
        ids = torch.where(valid, batch_var_idx, 0).long()
        roles = torch.where(valid, batch_node_type, 0).long()
        exo = (roles == 0) | (roles == 2)
        if (self.is_exo[ids][valid] != exo[valid]).any():
            raise ValueError('Observation roles disagree with variable metadata')
        target = valid & (roles == 3)
        if not torch.equal(target, valid & batch_pred_mask.bool()):
            raise ValueError('Targets must be exactly future Y rows')
        observed = valid & ((roles == 0) | (roles == 1) | ((roles == 2) & self.include_future_x))
        values = torch.where(observed, batch_value, 0.)
        times = torch.where(observed | target, batch_timestamp, 0.)
        if not torch.isfinite(values).all() or not torch.isfinite(times).all():
            raise ValueError('Known values and timestamps must be finite')
        # Transfer scheduling metadata once per batch, never per observation/edge.
        tm, im, rm, om, qm = [x.detach().cpu().tolist() for x in (times, ids, roles, observed, target)]
        fixed_ids = set(torch.where(self.is_static)[0].cpu().tolist())
        width = batch_value.shape[1]
        groups, queries, temporal_groups = [], [], []
        for b in range(len(values)):
            hist = [tm[b][i] for i in range(width) if om[b][i] and rm[b][i] in (0, 1)]
            dst = [i for i in range(width) if qm[b][i]]
            if dst and hist and min(tm[b][i] for i in dst) <= max(hist):
                raise ValueError('Forecast targets must follow the complete history')
            sources = [i for i in range(width) if om[b][i]]
            sources.sort(key=lambda i: tm[b][i])
            seen = set(); selected = []
            for i in sources:
                if im[b][i] in fixed_ids:
                    if im[b][i] in seen:
                        continue
                    seen.add(im[b][i])
                selected.append(i)
            for x_role in (True, False):
                groups.append([b*width+i for i in selected if (rm[b][i] in (0, 2)) == x_role])
            if self.use_temporal_graph:
                by_variable_segment = {}
                for i in selected:
                    by_variable_segment.setdefault((im[b][i], rm[b][i]), []).append(b*width+i)
                temporal_groups.extend(by_variable_segment.values())
            queries.append([b*width+i for i in dst])
        def plan(rows):
            length = max(map(len, rows), default=0)
            index = torch.tensor([r+[0]*(length-len(r)) for r in rows], device=values.device, dtype=torch.long)
            mask = torch.arange(length, device=values.device)[None] < torch.tensor(list(map(len, rows)), device=values.device)[:, None]
            return index, mask
        oi, ov = plan(groups); qi, qv = plan(queries)
        static = self.is_static[ids]
        types = self.node_type((~self.is_exo[ids]).long()+2*static.long())
        h0 = self.encoder(torch.cat((values[..., None], self.time(times)*(~static)[..., None]), -1))+self.variable(ids)
        temporal_features = context_index = None
        if self.use_temporal_graph:
            # Sort by a power-of-two length bucket. No observation is truncated;
            # short variables need not pad to the longest variable in the batch.
            buckets = {}
            for row in temporal_groups:
                buckets.setdefault((len(row)-1).bit_length(), []).append(row)
            summaries, node_to_group = [], [0]*(len(values)*width)
            offset = 0
            for rows in buckets.values():
                ti, tv = plan(rows)
                summaries.append(self.temporal_graph(h0.flatten(0, 1)[ti], times.flatten()[ti], tv))
                for local, row in enumerate(rows):
                    for node in row:
                        node_to_group[node] = offset+local
                offset += len(rows)
            temporal_features = torch.cat(summaries) if summaries else h0.new_zeros(1, self.hid_dim)
            context_index = torch.tensor(node_to_group, device=values.device, dtype=torch.long)[oi]
        h = h0.flatten(0, 1)[oi]
        tt = times.flatten()[oi]
        # Infinity padding maintains sorted source arrays for prefix search.
        sorted_times = torch.where(ov, tt, float('inf'))
        st = static.flatten()[oi] & ov
        ty = types.flatten(0, 1)[oi]
        for layer in self.layers:
            h = layer(h, h, tt, tt, ov, ov, ty, ty, st, st,
                      temporal_features=temporal_features, query_context_index=context_index,
                      memory_context_index=context_index)
        hx, hy = h[0::2], h[1::2]
        xt, yt = sorted_times[0::2], tt[1::2]
        xv, yv = ov[0::2], ov[1::2]
        xtypes, ytypes = ty[0::2], ty[1::2]
        historical_x = xv & (roles.flatten()[oi[0::2]] == 0)
        fused = self.fusion(hy, hx, yt, xt, yv, historical_x, ytypes, xtypes)
        query_times, query_ids = times.flatten()[qi], ids.flatten()[qi]
        query = self.time(query_times)+self.variable(query_ids)
        query_types = self.node_type(torch.ones_like(query_ids))
        query = self.query_y(query, fused, query_times, yt, qv, yv, query_types, ytypes, st[1::2])
        query = self.query_x(query, hx, query_times, tt[0::2], qv, xv, query_types, xtypes, st[0::2])
        prediction = torch.where(qv, self.readout(query).squeeze(-1), 0.)
        output = values.new_zeros(values.numel()).scatter_add(0, qi.flatten(), prediction.flatten())
        return output.reshape_as(values)[..., None]

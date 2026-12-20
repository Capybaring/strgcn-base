"""Variable-local temporal attention -> three independently parameterized MPGNNs."""
import math
import torch
from .TemporalAttentionMPGNN import TemporalAttentionMPGNN, LateVariablePrefixMPGNN
from .LateVariableAttentionMPGNN import LateVariableAttentionMPGNN
from .LateVariableHierarchicalMeanMPGNN import LateVariableHierarchicalMeanMPGNN
from .SparseRelationMPGNN import HardConcreteRelations, SparseRelationFusion, RelationQueryAttention


class TemporalTripleMPGNN(TemporalAttentionMPGNN):
    def __init__(self, *args, fusion_aggregation='mean', within_aggregation='mean',
                 checkpoint_aggregation=True, relation_learning='none', sparse_lambda=1e-4,
                 relation_temperature=2/3, relation_gamma=-.1, relation_zeta=1.1,
                 relation_init_logit=2., **kwargs):
        choices = ('mean', 'attention', 'hierarchical_mean')
        if fusion_aggregation not in choices or within_aggregation not in choices:
            raise ValueError('Aggregation must be mean, attention or hierarchical_mean')
        if relation_learning not in ('none','hard_concrete'):
            raise ValueError('relation_learning must be none or hard_concrete')
        if relation_learning=='hard_concrete' and fusion_aggregation!='hierarchical_mean':
            raise ValueError('Sparse X-Y relations require hierarchical_mean fusion')
        if not math.isfinite(sparse_lambda) or sparse_lambda<0:
            raise ValueError('sparse_lambda must be finite and nonnegative')
        super().__init__(*args, **kwargs)
        self.within_x = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)
        self.within_y = LateVariablePrefixMPGNN(self.hid_dim, self.fusion.dropout.p)
        self.fusion_aggregation = fusion_aggregation
        self.within_aggregation = within_aggregation
        names = (['within_x', 'within_y'] if within_aggregation != 'mean' else [])
        if fusion_aggregation != 'mean':
            names.append('fusion')
        # Independent Q/K draws per branch, without changing the mean model's
        # common weights or the RNG stream used by the rest of training.
        with torch.random.fork_rng(devices=[]):
            for name in names:
                aggregation = fusion_aggregation if name == 'fusion' else within_aggregation
                if aggregation == 'attention':
                    op = LateVariableAttentionMPGNN(getattr(self, name), self.hid_dim,
                        self.query_y.chunk_size, self.query_y.score_budget,
                        self.query_y.backend, checkpoint_aggregation, preserve_rng=False)
                else:
                    op = LateVariableHierarchicalMeanMPGNN(getattr(self, name), self.hid_dim,
                        self.num_vars, self.query_y.chunk_size, self.query_y.score_budget,
                        checkpoint_aggregation, preserve_rng=False)
                setattr(self, name, op)
        self.relation_learning=relation_learning
        self.sparse_lambda=sparse_lambda
        if relation_learning=='hard_concrete':
            self.relations=HardConcreteRelations(self.is_exo,self.is_static,relation_temperature,
                relation_gamma,relation_zeta,relation_init_logit)
            self.fusion=SparseRelationFusion(self.fusion)
            self.query_x=RelationQueryAttention(self.query_x)
            self.query_x.checkpoint_attention=checkpoint_aggregation
        self._sparse_sources_present=False

    def _propagate(self, op, y, x, yt, xt, yvalid, source_valid, ytypes, xtypes, yvar, xvar):
        inputs = (y, x, yt, xt, yvalid, source_valid, ytypes, xtypes)
        return op(*inputs, yvar, xvar, self.is_static[xvar]) if isinstance(op, LateVariableHierarchicalMeanMPGNN) else op(*inputs)

    def role_features(self, hy, hx, yt, xt, yv, ytypes, xtypes, yvar, xvar):
        # Time arrays have inf in X padding, so every finite timestamp is valid.
        xv = torch.isfinite(xt)
        ey, ex = self.variable(yvar), self.variable(xvar)
        y, x = torch.cat((hy, ey), -1), torch.cat((hx, ex), -1)
        # Parallel branches: Y never reads X here. All same-role variables
        # participate; same-variable/self messages are retained as in TripleMPGNN.
        x_new = self._propagate(self.within_x, x, x, xt, xt, xv, xv, xtypes, xtypes, xvar, xvar)
        y_source_times = torch.where(yv, yt, float('inf'))
        y_new = self._propagate(self.within_y, y, y, yt, y_source_times, yv, yv, ytypes, ytypes, yvar, yvar)
        # Static baseline features remain unchanged as receivers. Duplicate
        # static observations were already removed by the inherited packer.
        x_new = torch.where((self.is_static[xvar] | ~xv)[..., None], hx, x_new)
        y_new = torch.where(yv[..., None], y_new, hy)
        # Reattach identity explicitly; each MPNN emits D-dimensional points.
        x, y = torch.cat((x_new, ex), -1), torch.cat((y_new, ey), -1)
        return y, x

    def fuse_features(self, hy, hx, yt, xt, yv, historical_x, ytypes, xtypes,
                      lag, yvar, xvar):
        y, x = self.role_features(hy,hx,yt,xt,yv,ytypes,xtypes,yvar,xvar)
        fused = self._propagate(self.fusion, y, x, yt, xt, yv, historical_x, ytypes, xtypes, yvar, xvar)
        return fused, self.x_memory(x)

    def fuse_for_queries(self, hy, hx, yt, xt, yv, historical_x, ytypes, xtypes, lag, yvar, xvar):
        if self.relation_learning=='none':
            return super().fuse_for_queries(hy,hx,yt,xt,yv,historical_x,ytypes,xtypes,lag,yvar,xvar)
        y,x=self.role_features(hy,hx,yt,xt,yv,ytypes,xtypes,yvar,xvar)
        # One differentiable draw, local to this forward. Checkpoint replay never resamples A.
        self._sparse_sources_present=bool((torch.isfinite(xt) & ~self.is_static[xvar]).any())
        matrix=self.relations() if self._sparse_sources_present else torch.zeros_like(self.relations.logits)
        fused=self.fusion(y,x,yt,xt,yv,historical_x,ytypes,xtypes,yvar,xvar,
            self.is_static[xvar],matrix,self.relations)
        return fused,self.x_memory(x),dict(matrix=matrix,raw_x=x)

    def query_exogenous(self, query, memory, qt, mt, qvalid, mvalid, qtypes, mtypes,
                        static, query_ids, source_ids, context):
        if self.relation_learning=='none':
            return super().query_exogenous(query,memory,qt,mt,qvalid,mvalid,qtypes,mtypes,
                static,query_ids,source_ids,context)
        return self.query_x(query,memory,qt,mt,qvalid,mvalid,qtypes,mtypes,static,
            query_ids,source_ids,context['raw_x'],self.variable(query_ids),context['matrix'],
            self.fusion,self.relations)

    def auxiliary_loss(self):
        if self.relation_learning=='hard_concrete' and self._sparse_sources_present:
            return self.sparse_lambda*self.relations.penalty()
        return self.readout[0].weight.sum()*0

    def protocol(self):
        result = super().protocol()
        result.update(
            architecture='variable-local temporal attention + X-X/Y-Y mean MPGNN + directed X-Y mean MPGNN',
            mpgnn_operator_count=3, within_role_mpgnn=True,
            within_role_parameter_sharing=False,
            within_role_sources='all valid same-role observations, including self/same-variable; source time <= receiver time',
            stage_order='temporal attention; concatenate variable embedding; parallel X-X/Y-Y; directed historical X-Y; Y then X queries',
            variable_embedding_scope='after temporal attention; explicitly concatenated into all three MPGNN inputs and X query memory',
            fusion='updated historical X -> updated historical Y only; prefix mean; no future X -> historical Y',
            parameter_count=sum(p.numel() for p in self.parameters()))
        result['fusion_aggregation'] = self.fusion_aggregation
        result['within_role_aggregation'] = self.within_aggregation
        result['attention_mpgnn_count'] = 2*int(self.within_aggregation == 'attention') + int(self.fusion_aggregation == 'attention')
        scopes = {
            ('mean', 'mean'): 'variable_temporal_attention_then_triple_mean_mpgnn',
            ('mean', 'attention'): 'variable_temporal_attention_mean_within_role_attention_xy_fusion',
            ('attention', 'mean'): 'variable_temporal_attention_attention_within_role_mean_xy_fusion',
            ('attention', 'attention'): 'variable_temporal_attention_then_triple_attention_mpgnn',
            ('hierarchical_mean', 'hierarchical_mean'): 'variable_temporal_attention_then_triple_hierarchical_gated_mean_mpgnn',
        }
        result['relation_scope'] = scopes.get((self.within_aggregation, self.fusion_aggregation),
            f'variable_temporal_attention_within_{self.within_aggregation}_fusion_{self.fusion_aggregation}')
        if self.fusion_aggregation == 'attention':
            result.update(
                architecture='variable temporal attention; X-X/Y-Y mean MPGNN; X-Y attention-aggregation MPGNN',
                fusion='historical X -> historical Y only; single-head attention over unchanged MLP messages',
                within_role_aggregation='mean',
                attention_layout='variable-local temporal attention; prefix means for X-X/Y-Y; chunked single-head SDPA for X-Y',
                fusion_implementation='cropped valid source/query columns; chunked attention; optional mask recomputation inside checkpoint',
                fusion_attention_initialization='zero Q, random K; uniform real-neighbor weights; common weights and initialization RNG unchanged',
                checkpoint_aggregation=self.fusion.checkpoint_aggregation,
                checkpoint_scope='fusion aggregation plus existing optional temporal/query checkpointing')
        if self.within_aggregation == 'attention':
            result.update(
                architecture=f'variable temporal attention; X-X/Y-Y attention-aggregation MPGNN; X-Y {self.fusion_aggregation} MPGNN',
                within_role_aggregation='attention',
                within_role_implementation='independent single-head Q/K over unchanged MLP messages; valid-column cropping; chunked attention',
                attention_layout=f'variable-local temporal attention; chunked single-head attention for X-X/Y-Y; {self.fusion_aggregation} X-Y fusion',
                mpgnn_attention_initialization='independent random K per branch, zero Q; initially uniform over legal neighbors; shared mean weights and RNG unchanged',
                checkpoint_aggregation=self.within_x.checkpoint_aggregation,
                checkpoint_scope='MPGNN attention aggregations plus existing optional temporal/query checkpointing')
        count = 2*int(self.within_aggregation == 'hierarchical_mean')+int(self.fusion_aggregation == 'hierarchical_mean')
        result['hierarchical_mean_mpgnn_count'] = count
        if count:
            result.update(
                architecture=f'variable temporal attention; {self.within_aggregation} X-X/Y-Y; {self.fusion_aggregation} X-Y',
                within_role_aggregation=self.within_aggregation,
                attention_layout=f'variable-local temporal attention; within-role {self.within_aggregation}; fusion {self.fusion_aggregation}',
                hierarchical_mean='variable sigmoid gate; receiver-state/source-state/time-gap sigmoid node gate; arithmetic mean within each variable then across nonempty variables',
                gate_normalization='divide by legal node counts and nonempty variable counts, never gate sums; no softmax or hard threshold',
                gate_initialization='zero query projections, zero biases/time weights; variable/node gates initially 0.5 each',
                checkpoint_aggregation=getattr(self.within_x if self.within_aggregation == 'hierarchical_mean' else self.fusion, 'checkpoint_aggregation'),
                checkpoint_scope='gated-mean pair scores, masks and counts recomputed inside receiver chunks')
            if self.fusion_aggregation == 'hierarchical_mean':
                result['fusion'] = 'historical X -> historical Y only; variable selection then state/time-dependent node gates and two arithmetic means'
        if not self.is_exo.any():
            result.update(active_mpgnn_message_branches=['Y-Y'],
                inactive_message_branches=['X-X', 'X-Y', 'query-X'],
                empty_exogenous=True,
                fusion_fallback='existing residual projection of [updated Y || variable identity]; no X messages')
        if self.relation_learning=='hard_concrete':
            result.update(architecture='TemporalTripleMPGNN with shared sparse X-Y relations',
                relation_scope='sparse_xy_hierarchical_mean_and_shared_relation_query',
                relation_learning=self.relation_learning,relation_shape=list(self.relations.logits.shape),
                relation_target_ids=self.relations.target_ids.tolist(),relation_source_ids=self.relations.source_ids.tolist(),
                relation_gate='Hard Concrete, one global Y-by-dynamic-X sample reused per forward; deterministic eval',
                relation_temperature=self.relations.temperature,relation_gamma=self.relations.gamma,
                relation_zeta=self.relations.zeta,sparse_lambda=self.sparse_lambda,
                fusion='A_uv times original state/time node gate; node and variable COUNT denominators unchanged',
                hierarchical_mean='X-Y Hard Concrete variable relation and sigmoid node gate; within-role operators unchanged',
                gate_normalization='legal node counts and nonempty variable counts; never gate sums; Hard Concrete A=0 masks query edges',
                query_x='log(A_uv)+logsigmoid(shared B score), original null logit zero; closed graph returns query unchanged',
                static_relations='unpenalized A=1 for static baselines; node time score zero',
                auxiliary_loss=True,auxiliary_objective='lambda * mean Hard Concrete nonzero probability',
                historical_auxiliary_loss=False,stop_gradient=False,additional_lag_kernel=False,
                within_role_relations_unchanged=True,
                gate_initialization='relation logits configured separately; original node gates start at 0.5')
        return result

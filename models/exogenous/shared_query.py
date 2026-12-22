"""Native irregular feature encoders with the current model's exact query head.

Only the query edges are time-constrained. Native encoders may mix all supplied
history and known-future X; this experiment does not assert prefix-causal memories.
"""
import math

import torch
from torch import nn

from models.STRGCN.CausalGraphMPGNN import CausalGraphMPGNN


class BackboneQueryForecast(CausalGraphMPGNN):
    def __init__(self, *, backbone, backbone_params=None, patch_fraction=1/6, kl_weight=0.001, **kwargs):
        if backbone not in ('tpatchgnn', 'hipatch', 'mtan'):
            raise ValueError('Expected tpatchgnn, hipatch or mtan backbone')
        if not math.isfinite(patch_fraction) or not 0 < patch_fraction <= .5:
            raise ValueError('patch_fraction must be in (0,.5]')
        if isinstance(kl_weight,bool) or not math.isfinite(kl_weight) or kl_weight < 0:
            raise ValueError('kl_weight must be finite and nonnegative')
        for option in ('use_dcf_lag','use_time_decay'):
            if kwargs.pop(option,False):
                raise ValueError('Shared query experiments require DCF and time decay off')
        super().__init__(use_dcf_lag=False, use_time_decay=False, **kwargs)
        self.backbone = backbone
        self.kl_weight = float(kl_weight) if backbone == 'mtan' else 0.
        self.patch_fraction = patch_fraction
        self.npatch = math.ceil(1/patch_fraction)
        # These belong to the replaced backbone, not the shared query head.
        del self.encoder, self.layers, self.fusion
        params = dict(backbone_params or {})
        if backbone == 'mtan':
            from baseline.mtan.core import MTANCore
            self.core = MTANCore(self.num_vars, **params)
            width = self.core.query_dim
            del self.core.decoder.z0_to_obs
        else:
            from baseline.patch_fusion.adapter import PatchFusion
            g = dict(num_of_vals=self.num_vars, fusion_target_ids=torch.where(~self.is_exo)[0].tolist(),
                fusion_exogenous_ids=torch.where(self.is_exo)[0].tolist(),
                fusion_backbone_ids=list(range(self.num_vars)), fusion_num_patches=self.npatch,
                device=(kwargs.get('global_args') or {}).get('device', 'cpu'))
            params.setdefault('hid_dim', self.hid_dim)
            shim = PatchFusion(g, backbone=backbone, **params)
            self.core = shim.core
            if backbone == 'hipatch':
                from baseline.patch_fusion.vendor.hipatch import Intra_Inter_Patch_Graph_Layer
                for layer in self.core.modules():
                    if isinstance(layer,Intra_Inter_Patch_Graph_Layer):
                        layer.torch_reductions = True
            self.native_hidden = params['hid_dim']
            width = self.core.decoder[0].in_features
            del self.core.decoder
        # Native feature width and variable identity are mapped to the same D.
        self.memory_adapter = nn.Linear(width+self.hid_dim, self.hid_dim)

    def build_feature_layers(self, depth, options, time_decay):
        return nn.ModuleList()

    def encode_nodes(self, values, times, ids, static):
        # The inherited packer supplies the raw scalars again to encode_features.
        return values[..., None].expand(*values.shape, self.hid_dim)

    def encode_features(self, h, times, valid, types, static, var, values):
        rows, slots = valid.shape
        n = rows//2
        tm, vm, masks = [x.detach().cpu().tolist() for x in (times, var, valid)]
        observations = [[] for _ in range(n)]
        positions, batches, ids = [], [], []
        for row in range(rows):
            for slot in range(slots):
                if masks[row][slot]:
                    pos = row*slots+slot
                    observations[row//2].append((tm[row][slot], vm[row][slot], pos))
                    positions.append(pos); batches.append(row//2); ids.append(vm[row][slot])
        if not positions:
            if self.backbone == 'mtan':
                self.core.kl = values.new_zeros(())
            return h.new_zeros(h.shape)
        device = values.device
        ix = torch.tensor(positions, device=device)
        bi = torch.tensor(batches, device=device)
        vi = torch.tensor(ids, device=device)
        if self.backbone == 'mtan':
            features = self._mtan_features(observations, values, times, positions)
        else:
            features = self._patch_features(observations, values, times, bi, vi, ix)
        features = self.memory_adapter(torch.cat((features, self.variable(vi)), -1))
        output = features.new_zeros(rows*slots, self.hid_dim).index_copy(0, ix, features)
        return output.reshape(rows, slots, self.hid_dim)

    def _patch_features(self, observations, values, times, bi, vi, ix):
        assignments = []
        width = 1
        for b, obs in enumerate(observations):
            counts = {}
            for t, v, pos in obs:
                patch = min(self.npatch-1, max(0, math.floor(t/self.patch_fraction)))
                slot = counts.get((patch, v), 0)
                counts[patch, v] = slot+1
                width = max(width, slot+1)
                assignments.append((b, patch, slot, v, pos))
        a = torch.tensor(assignments, device=values.device).T
        b, p, s, v, source = a
        shape = (len(observations), self.npatch, width, self.num_vars)
        x, t, mask = (values.new_zeros(shape) for _ in range(3))
        x[b,p,s,v] = values.flatten()[source]
        t[b,p,s,v] = times.flatten()[source]
        mask[b,p,s,v] = 1
        # A single dummy query exposes the native encoder summary. Its appended
        # query time feature is discarded and recomputed at actual source times.
        native = self.core.encode_queries(values.new_zeros(len(observations),1), x,t,mask)
        memory = native[:,:,0,:self.native_hidden][bi,vi]
        te = self.core.LearnableTE(times.flatten()[ix,None])
        return torch.cat((memory,te),-1)

    def _mtan_features(self, observations, values, times, positions):
        clocks = [sorted({t for t,_,_ in obs}) for obs in observations]
        width = max(1,max(map(len,clocks)))
        assignments = []
        source_to_time = {}
        time = values.new_zeros(len(observations),width)
        for b, (clock,obs) in enumerate(zip(clocks,observations)):
            lookup = {t:j for j,t in enumerate(clock)}
            if clock: time[b,:len(clock)] = time.new_tensor(clock)
            for t,v,pos in obs:
                slot = lookup[t]
                assignments.append(((b*width+slot)*self.num_vars+v,pos))
                source_to_time[pos] = (b,slot)
        a = torch.tensor(assignments,device=values.device).T
        index,source = a
        size = len(observations)*width*self.num_vars
        sums = values.new_zeros(size).index_add(0,index,values.flatten()[source])
        count = values.new_zeros(size).index_add(0,index,torch.ones_like(index,dtype=values.dtype))
        x = (sums/count.clamp_min(1)).reshape(len(observations),width,self.num_vars)
        mask = (count>0).reshape_as(x)
        z = self.core.encode(x,time,mask,self.training)
        native = self.core.query_features(z,time)
        selected = torch.tensor([source_to_time[pos] for pos in positions],device=values.device).T
        return native[selected[0],selected[1]]

    def fuse_features(self, hy, hx, *unused):
        # All native interactions are already part of the backbone. No triple
        # MPGNN and no extra output-level X fusion are added to the baselines.
        return hy,hx

    def auxiliary_loss(self):
        """Keep the native mTAN variational regularizer; other encoders add zero."""
        if self.backbone != 'mtan':
            return self.variable.weight.new_zeros(())
        if self.core.kl is None:
            raise RuntimeError('mTAN must run forward before requesting its KL loss')
        if self.kl_weight == 0:
            return self.core.kl.new_zeros(())
        return self.kl_weight*self.core.kl

    def protocol(self):
        return dict(architecture=f'{self.backbone} + shared Y-then-X attention + shared prediction MLP',
            backbone=self.backbone, relation_scope='native_backbone_shared_query_head',
            decoder='CausalGraphAttention query-Y then query-X; original readout MLP',
            query_aggregation='node_attention', query_relation_reuse=False,
            query_null_source=True, query_direct_time_mask='source_time <= query_time',
            query_y_sources='historical Y only', query_x_sources='history and supplied known-future X',
            future_y_used_as_features=False, backbone_inputs='raw observed history Y and history/known-future X',
            backbone_evaluations_per_batch=1, feature_prefix_causal=False, prefix_causal=False,
            indirect_backbone_paths='allowed by experiment; query mask only constrains direct read edges',
            memory_adapter='Linear([native pre-output features || variable embedding]) -> shared hidden width',
            patch_fraction=self.patch_fraction if self.backbone!='mtan' else None,
            patch_count=self.npatch if self.backbone!='mtan' else None,
            mtan_latent='native reparameterized sample in training; posterior mean in eval' if self.backbone=='mtan' else None,
            native_reductions='torch-native sum; obey strict deterministic algorithms' if self.backbone=='hipatch' else 'native torch',
            auxiliary_loss=self.backbone=='mtan' and self.kl_weight>0, native_kl_weight=self.kl_weight,
            native_kl_reduction='sum over latent dimensions; mean over batch and reference times' if self.backbone=='mtan' else None,
            training_objective='variable-macro masked MSE + kl_weight * native KL(q||N(0,I))' if self.backbone=='mtan' else 'variable-macro masked MSE',
            forecast_loss='common variable-macro masked MSE',
            original_output_head=False, mpgnn_operator_count=0,
            parameter_count=sum(p.numel() for p in self.parameters()))


def initialize_shared_query_head(model, seed):
    """Identical head initialization without disturbing backbone RNG streams.

    Call before moving the complete model to its training device.
    """
    modules = (model.variable, model.node_type, model.query_y, model.query_x, model.readout)
    if any(p.device.type!='cpu' for module in modules for p in module.parameters()):
        raise ValueError('Initialize the shared query head before .to(device)')
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
        for module in modules:
            for child in module.modules():
                reset = getattr(child,'reset_parameters',None)
                if reset is not None: reset()

"""Serve shared offline grids and raw histories to existing unmodified cores."""
import math
import numpy as np
import torch
from .MTANQueryDataset import MTANQueryDataset
from .TPatchFusionDataset import TPatchFusionDataset
from .ExEnPredictionDataset import ExEnPredictionDataset


class PreparedLinearDataset(MTANQueryDataset):
    def __init__(self, data, type, global_args, backbone='regular', patch_size=1.,
                 use_exogenous=True, normalization='train_minmax', **kwargs):
        self.packet = data.get(type+'_data', data)
        self.a, self.meta = self.packet['arrays'], self.packet['meta']
        self.global_args, self.type, self.backbone = global_args, type, backbone
        self.use_exogenous = use_exogenous
        self.exogenous_var_ids = set(self.packet['exogenous_ids'])
        self.known_future_exogenous_var_ids = self.exogenous_var_ids.copy() if use_exogenous else set()
        self.var2col = {i:i for i in range(len(self.packet['names']))}
        self.enable_agg_mask = False
        self.pack_attention = False
        self.rolling_window_size = None
        self.time_scale = self.packet['duration_seconds']
        self.include_future_x = False
        self.backbone_history = 'yx'
        self.homogeneous_plugin = False
        self.patch_size = patch_size
        self.npatch = math.ceil(self.packet['history_seconds']/patch_size)
        Y = self.packet['target_ids']; X = self.packet['exogenous_ids'] if use_exogenous else []
        self.backbone_ids = Y+X
        self.local_id = {vid:j for j,vid in enumerate(self.backbone_ids)}
        lo, hi = self.meta['train_minimum'], self.meta['train_maximum']
        ranges = np.where(hi>lo,hi-lo,1.)
        if normalization == 'clinical_seen':
            lo = self.meta['clinical_minimum']
            ranges = self.meta['clinical_ranges']
        elif normalization != 'train_minmax':
            raise ValueError('Unsupported normalization')
        self.normalization = normalization
        if not np.isfinite(lo).all() or not np.isfinite(hi).all():
            raise ValueError('Training statistics absent for a prepared variable')
        self.minimum = lo.astype(np.float64)
        self.scale = ranges.astype(np.float64)
        global_args.update(num_of_vals=len(self.var2col),exogenous_var_indices=sorted(self.exogenous_var_ids),
            static_var_indices=self.packet['baseline_ids'], fusion_target_ids=Y, fusion_exogenous_ids=X,
            fusion_backbone_ids=self.backbone_ids,fusion_num_patches=self.npatch,
            fusion_future_alignment='offline_linear',fusion_future_fill='precomputed; endpoint hold, empty zero',
            native_future_x_input=False)
        global_args['query_fusion_protocol'] = dict(backbone_history='yx',source='frozen raw history',
            future_alignment='offline_linear_at_original_Y_queries',supervision='original observed Y only')
        global_args['fusion_inputs']='base Y predictions plus precomputed aligned X'
        global_args['fusion_future_fill']='precomputed linear; endpoint hold, empty zero'
        global_args['regular_grid'] = dict(target_ids=Y,exogenous_ids=X,
            seq_len=len(self.meta['history_grid']),pred_len=len(self.meta['future_grid']),
            future_times=self.meta['future_grid'].tolist(),interpolation='offline_linear',
            output_alignment='piecewise linear at actual frozen future-grid times, including short final interval')

    def __len__(self):
        return len(self.packet['windows'])

    def __getitem__(self, index):
        return index

    def normalized(self, value, ids, status=None):
        value = (value-self.minimum[ids])/self.scale[ids]
        return np.where(status==0,0,value).astype(np.float32) if status is not None else value.astype(np.float32)

    def nodes(self, i, prefix):
        s=slice(*self.a[prefix+'_offsets'][i:i+2])
        return self.a[prefix+'_time'][s],self.a[prefix+'_value'][s],self.a[prefix+'_var_id'][s]

    def raw_sample(self, i):
        parts=[]
        for prefix,future in [('history',False),('future_x',True),('target',True)]:
            t,v,ids=self.nodes(i,prefix)
            keep=np.isin(ids,self.backbone_ids)
            if prefix=='future_x' and not self.use_exogenous: keep[:]=False
            t,v,ids=t[keep],v[keep],ids[keep]
            parts.append(np.column_stack([t/self.time_scale,self.normalized(v,ids),ids,
                                           np.full(len(t),future)]))
        sample=np.concatenate(parts)
        return torch.tensor(sample[np.argsort(sample[:,0],kind='stable')],dtype=torch.float32),torch.tensor(0.)

    def align_future_x(self, out, b, q):
        i=self._batch_indices[b]
        s=slice(*self.a['query_offsets'][i:i+2])
        times=torch.tensor(self.a['query_time'][s]/self.time_scale,dtype=torch.float32)
        # At float32 duplicate query times, pick the first original query row.
        ix=torch.searchsorted(times,q).clamp_max(len(times)-1).numpy()
        X=self.packet['exogenous_ids']
        values=self.normalized(self.a['aligned_future_x'][s],X,self.a['aligned_future_x_status'][s])
        return torch.tensor(values[ix] if self.use_exogenous else np.zeros((len(q),0),np.float32))

    def collate_fn(self, indices):
        self._batch_indices=indices
        pairs=[self.raw_sample(i) for i in indices]
        if self.backbone in ('tpatch','hipatch'):
            return TPatchFusionDataset.long_collate_fn(self,pairs)
        if self.backbone=='mtan':
            return MTANQueryDataset.long_collate_fn(self,pairs)
        out=ExEnPredictionDataset.long_collate_fn(self,pairs)
        if self.backbone=='raw':return out
        Y=self.packet['target_ids'];X=self.packet['exogenous_ids'] if self.use_exogenous else []
        columns=Y+X
        h=self.normalized(self.a['regular_history'][indices][:,:,columns],columns,
                          self.a['regular_history_status'][indices][:,:,columns])
        fx=self.normalized(self.a['regular_future_x'][indices],self.packet['exogenous_ids'],
                           self.a['regular_future_x_status'][indices])
        if not self.use_exogenous:fx=fx[:,:,:0]
        out.update(batch_backbone_regular_history=torch.tensor(h),batch_backbone_regular_future=torch.tensor(fx))
        mask=out['batch_pred_mask'].bool();width=mask.shape[1]
        left=np.zeros((len(indices),width),int);right=left.copy();weight=np.zeros_like(left,dtype=np.float32)
        fg=self.meta['future_grid'];lookup={v:i for i,v in enumerate(Y)}
        for b,i in enumerate(indices):
            take=np.flatnonzero(mask[b].numpy());t=out['batch_timestamp'][b,take].double().numpy()*self.time_scale
            t=np.clip(t,fg[0],fg[-1]);lo=np.searchsorted(fg,t,side='right')-1;lo=lo.clip(0,len(fg)-2)
            hi=lo+1;col=np.array([lookup[int(v)] for v in out['batch_var_idx'][b,take]])
            left[b,take]=lo*len(Y)+col;right[b,take]=hi*len(Y)+col
            weight[b,take]=(t-fg[lo])/(fg[hi]-fg[lo])
        out.update(batch_backbone_regular_position=torch.zeros_like(out['batch_timestamp']),
            batch_backbone_regular_left_index=torch.tensor(left),batch_backbone_regular_right_index=torch.tensor(right),
            batch_backbone_regular_weight=torch.tensor(weight),batch_backbone_regular_mask=mask)
        return out

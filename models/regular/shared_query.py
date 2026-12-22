"""Regular native feature cores + unchanged Y/X query attention and scalar head."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from models.STRGCN.CausalGraphMPGNN import CausalGraphMPGNN
from . import RegularForecast


class _FeatureTap(nn.Module):
    """Replace an unused final prediction projection, keeping native aux heads."""
    def __init__(self,pred_len,layout):
        super().__init__();self.pred_len=pred_len;self.layout=layout;self.features=[]

    def forward(self,x):
        self.features.append(x)
        return (x.new_zeros(x.shape[0],x.shape[1],self.pred_len) if self.layout=='tc'
                else x.new_zeros(x.shape[0],self.pred_len,1))


class RegularBackboneQueryForecast(CausalGraphMPGNN):
    def __init__(self,*,method,backbone_params=None,**kwargs):
        if method not in ('DAG','CrossLinear','XLinears'):
            raise ValueError('Expected DAG, CrossLinear or XLinears')
        for flag in ('use_dcf_lag','use_time_decay'):
            if kwargs.pop(flag,False):raise ValueError('DCF and time decay must be off')
        super().__init__(use_dcf_lag=False,use_time_decay=False,**kwargs)
        del self.encoder,self.layers,self.fusion
        self.method=method
        self.grid=dict(kwargs['global_args']['regular_grid'])
        self.targets=list(self.grid['target_ids']);self.exo=list(self.grid['exogenous_ids'])
        if not self.exo:raise ValueError('The shared regular experiment currently requires FullExo inputs')
        params=dict(backbone_params or {})
        params.setdefault('d_model',64);params.setdefault('d_ff',128)
        params.setdefault('patch_len',min(16,max(1,self.grid['seq_len']//2)))
        params['patch_len']=min(params['patch_len'],self.grid['seq_len'])
        self.native_params=params
        self.native=RegularForecast(kwargs['global_args'],method,future_fusion=False,**params)
        self.d_model=params['d_model']
        s=self.grid['seq_len'];p=params['patch_len']
        if method=='DAG':
            patches=int((s-p)/max(1,p//2)+2)
            self.native.core.temporal_encoder.x_head=_FeatureTap(self.grid['pred_len'],'tc')
            self.native.core.cov_encoder.future_projection=_FeatureTap(self.grid['pred_len'],'cc')
            ywidth=self.d_model*(patches+len(self.exo))
            xwidth=self.d_model*(patches+1)
        elif method=='CrossLinear':
            ywidth=math.ceil(s/p)*self.d_model;xwidth=2*ywidth
            for core in self.native.core:del core.head
        else:
            ywidth=xwidth=2*self.d_model
            for core in self.native.core:del core.head
        self.y_adapter=nn.Linear(ywidth+2*self.hid_dim+2,self.hid_dim)
        self.x_adapter=nn.Linear(xwidth+2*self.hid_dim+3,self.hid_dim)
        columns=torch.full((self.num_vars,),-1,dtype=torch.long)
        columns[self.targets]=torch.arange(len(self.targets))
        self.register_buffer('target_columns',columns)
        xcolumns=torch.full_like(columns,-1);xcolumns[self.exo]=torch.arange(len(self.exo))
        self.register_buffer('exogenous_columns',xcolumns)
        self._memory=None
        self._regular_inputs=None
        kwargs['global_args']['regular_grid'].update(model=method,future_fusion=False,
            future_extension='native backbone features then shared query-X; no external MLP',
            prediction_interpolation='none',output_alignment='direct original Y queries')

    def build_feature_layers(self,depth,options,time_decay):return nn.ModuleList()

    def encode_nodes(self,values,times,ids,static):
        return values[...,None].expand(*values.shape,self.hid_dim)

    @staticmethod
    def _future_length(future,length):
        # Original cores project fixed-length trajectories. Fit the supplied X
        # trajectory to that width, preserving endpoints; never construct Y.
        return F.interpolate(future.transpose(1,2),size=length,mode='linear',align_corners=True).transpose(1,2)

    def _linear_features(self,history,future):
        n=len(self.targets);ys=[];xs=[];means=[];scales=[]
        for j,core in enumerate(self.native.core):
            order=[k for k in range(history.shape[-1]) if k!=j]+[j]
            data=history[...,order]
            if self.method=='XLinears':
                mean=data.mean(1,keepdim=True).detach()
                std=(data.var(1,keepdim=True,unbiased=False)+1e-5).sqrt()
                norm=(data-mean)/std
                projection=core.backbone.projection
                embedded=[]
                hook=projection.register_forward_hook(lambda module,args,out:embedded.append(out))
                try:encoded=core.backbone(norm.transpose(1,2)).squeeze(1)
                finally:hook.remove()
                # Reuse the exact historical embedding/dropout realization already
                # computed by the native backbone, rather than encoding it twice.
                hx=embedded[0][:,-1-len(self.exo):-1]
                # Exogenous channels occur at the end of order[:-1].
                fx=(future-mean[:,:,n-1:-1])/std[:,:,n-1:-1]
                fx=projection(self._future_length(fx,history.shape[1]).transpose(1,2))
            else:
                raw=data.transpose(1,2)
                mean=raw[:,-1:].mean(-1,keepdim=True).transpose(1,2)
                std=raw[:,-1:].std(-1,keepdim=True).transpose(1,2)
                norm=(raw-raw.mean(-1,keepdim=True))/(raw.std(-1,keepdim=True)+core.EPS)
                target=core.alpha*norm[:,-1:]+(1-core.alpha)*core.correlation_embedding(norm)
                encoded=(core.beta*core.value_embedding(target)+(1-core.beta)*core.pos_embedding).flatten(1)
                rawx=norm[:,-1-len(self.exo):-1]
                b,x,s=rawx.shape
                hx=(core.beta*core.value_embedding(rawx.reshape(b*x,1,s))+(1-core.beta)*core.pos_embedding).reshape(b,x,-1)
                exomean=raw[:,-1-len(self.exo):-1].mean(-1).unsqueeze(1)
                exostd=raw[:,-1-len(self.exo):-1].std(-1).unsqueeze(1)
                fx=self._future_length((future-exomean)/(exostd+core.EPS),history.shape[1]).transpose(1,2)
                fx=(core.beta*core.value_embedding(fx.reshape(b*x,1,s))+(1-core.beta)*core.pos_embedding).reshape(b,x,-1)
            ys.append(encoded);xs.append(torch.cat((hx,fx),-1))
            means.append(mean[:,0,-1]);scales.append(std[:,0,-1])
        return torch.stack(ys,1),torch.stack(xs).mean(0),torch.stack(means,1),torch.stack(scales,1)

    def _dag_features(self,history,future):
        core=self.native.core
        tc=core.temporal_encoder.x_head;cc=core.cov_encoder.future_projection
        tc.features.clear();cc.features.clear()
        captured=[]
        hook=core.temporal_encoder.exog_head.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
        try:
            _,self.native.additional_loss=core(history,future)
            temporal=tc.features[0].flatten(2)
            covariance=torch.stack(cc.features,1) # B,Y,D,X
            y=torch.cat((core.alpha*temporal,(1-core.alpha)*covariance.flatten(2)),-1)
            x=torch.cat((captured[0].flatten(2),covariance.mean(1).transpose(1,2)),-1)
        finally:
            hook.remove();tc.features.clear();cc.features.clear()
        target=history[:,:,:len(self.targets)]
        return y,x,target.mean(1).detach(),(target.var(1,unbiased=False)+1e-5).sqrt().detach()

    def forward(self,*,batch_backbone_regular_history,batch_backbone_regular_future,**batch):
        history=batch_backbone_regular_history;future=batch_backbone_regular_future
        if not torch.isfinite(history).all() or not torch.isfinite(future).all():
            raise ValueError('Regular inputs must be finite')
        features=(self._dag_features(history,future) if self.method=='DAG' else self._linear_features(history,future))
        exog=history[:,:,len(self.targets):]
        exostd=(exog.var(1,unbiased=False)+1e-5).sqrt() if self.method!='CrossLinear' else exog.std(1)
        self._memory=(*features,exog.mean(1),exostd)
        self._regular_inputs=(history,future)
        try:
            out=super().forward(**batch)
            _,_,mean,std,_,_=self._memory
            selected=batch['batch_pred_mask'].bool() & batch['batch_pad_mask'].bool()
            ids=torch.where(selected,batch['batch_var_idx'],0).long()
            columns=self.target_columns[ids].clamp_min(0)
            shift=mean.gather(1,columns);scale=std.gather(1,columns)
            return torch.where(selected[...,None],out*scale[...,None]+shift[...,None],0.)
        finally:
            self._memory=None;self._regular_inputs=None

    def encode_features(self,h,times,valid,types,static,var,values):
        y,x,ym,ys,xm,xs=self._memory
        rows,slots=valid.shape
        safe=torch.where(valid,var,0)
        b=torch.arange(rows,device=var.device)//2
        identities=self.variable(safe)
        clock=self.time(times)
        ycols=self.target_columns[safe].clamp_min(0)
        xcols=self.exogenous_columns[safe].clamp_min(0)
        ystats=torch.stack((ym[b[:,None],ycols],ys[b[:,None],ycols]),-1)
        xstats=torch.stack((xm[b[:,None],xcols],xs[b[:,None],xcols]),-1)
        yh=self.y_adapter(torch.cat((y[b[:,None],ycols],identities,clock,ystats),-1))
        point=self._x_grid_value(times,b[:,None],xcols)[...,None]
        xh=self.x_adapter(torch.cat((x[b[:,None],xcols],identities,clock,xstats,point),-1))
        source=torch.where((torch.arange(rows,device=var.device)%2==0)[:,None,None],xh,yh)
        return torch.where(valid[...,None],source,0.)

    def _x_grid_value(self,times,batches,columns):
        history,future=self._regular_inputs
        fraction=self.grid['history_native']/self.grid['duration_native']
        scale=history.shape[1]/fraction
        def sample(grid,positions):
            positions=positions.clamp(0,grid.shape[1]-1)
            left=positions.floor().long();right=(left+1).clamp_max(grid.shape[1]-1)
            weight=(positions-left).to(grid.dtype)
            return grid[batches,left,columns]*(1-weight)+grid[batches,right,columns]*weight
        past=sample(history[:,:,len(self.targets):],times*scale)
        known=sample(future,(times-fraction)*scale)
        return torch.where(times<fraction,past,known)

    def fuse_features(self,hy,hx,*unused):return hy,hx

    def auxiliary_loss(self):return self.native.auxiliary_loss()

    def protocol(self):
        return dict(architecture=f'{self.method} regular features + shared Y/X queries + shared readout',
            backbone=self.method,relation_scope='regular_backbone_shared_query_head',query_aggregation='node_attention',
            query_relation_reuse=False,query_null_source=True,query_direct_time_mask='source_time <= query_time',
            feature_prefix_causal=False,indirect_backbone_paths='allowed; direct query masks only',
            backbone_inputs='linear-interpolated history Y/X and supplied future X; no future Y',
            output_alignment='direct original Y query timestamps; no prediction interpolation',
            source_memories='native Y features; X native context plus corresponding regular-grid source value; no raw-value bypass (DAG uses native TC/CC X features)',
            native_auxiliary_loss='beta * (native temporal L1 + native covariate-history L1)' if self.method=='DAG' else None,
            auxiliary_loss=self.method=='DAG',native_auxiliary_weight=self.native.core.beta if self.method=='DAG' else 0.,
            normalization='native per-window history statistics; mean/std retained in memory adapters; shared outputs restored per target',
            regular_grid=dict(self.grid),native_parameters=dict(self.native_params),
            mpgnn_operator_count=0,parameter_count=sum(p.numel() for p in self.parameters()))

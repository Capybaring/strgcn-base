"""Hard Concrete X->Y relations reused by hierarchical means and query attention."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class HardConcreteRelations(nn.Module):
    def __init__(self, is_exo, is_static, temperature=2/3, gamma=-.1, zeta=1.1, init_logit=2.):
        super().__init__()
        if not all(math.isfinite(v) for v in (temperature,gamma,zeta,init_logit)) or not (
            temperature>0 and gamma<0 and zeta>1):
            raise ValueError('Hard Concrete requires finite temperature>0, gamma<0, zeta>1')
        self.temperature,self.gamma,self.zeta=temperature,gamma,zeta
        yids=torch.where(~is_exo)[0];xids=torch.where(is_exo & ~is_static)[0]
        self.register_buffer('target_ids',yids);self.register_buffer('source_ids',xids)
        self.register_buffer('is_static',is_static.clone())
        yi=torch.full_like(is_exo,-1,dtype=torch.long);xi=yi.clone()
        yi[yids]=torch.arange(len(yids));xi[xids]=torch.arange(len(xids))
        self.register_buffer('target_index',yi);self.register_buffer('source_index',xi)
        self.logits=nn.Parameter(torch.full((len(yids),len(xids)),float(init_logit)))

    def forward(self):
        if self.training:
            eps=torch.finfo(self.logits.dtype).eps
            u=torch.rand_like(self.logits).clamp(eps,1-eps)
            s=torch.sigmoid((u.log()-torch.log1p(-u)+self.logits)/self.temperature)
        else:
            s=torch.sigmoid(self.logits)
        return ((self.zeta-self.gamma)*s+self.gamma).clamp(0,1)

    def nonzero_probability(self):
        return torch.sigmoid(self.logits-self.temperature*math.log(-self.gamma/self.zeta))

    def penalty(self):
        return self.nonzero_probability().mean() if self.logits.numel() else self.logits.sum()*0

    def edges(self, matrix, receiver_ids, source_ids):
        """[Y,X] -> [B,Q,S]; static baselines bypass dynamic-relation sparsity."""
        shape=(len(receiver_ids),receiver_ids.shape[1],source_ids.shape[1])
        if not matrix.numel():
            return matrix.new_zeros(shape)+self.is_static[source_ids][:,None,:].to(matrix.dtype)
        yi=self.target_index[receiver_ids];xi=self.source_index[source_ids]
        a=matrix[yi.clamp_min(0)[:,:,None],xi.clamp_min(0)[:,None,:]]
        a=torch.where((yi>=0)[:,:,None] & (xi>=0)[:,None,:],a,0.)
        return torch.where(self.is_static[source_ids][:,None,:],1.,a)


class SparseRelationFusion(nn.Module):
    def __init__(self, original):
        super().__init__()
        for name in ('source_norm','message','receiver_norm','update','residual','dropout',
                     'node_q','node_k'):
            setattr(self,name,getattr(original,name))
        self.node_bias=original.node_bias;self.gap_weight=original.gap_weight
        self.register_buffer('frequency',original.frequency.clone())
        for name in ('num_vars','dim','chunk_size','score_budget','checkpoint_aggregation',
                     'lag_strength','lag_bandwidth_bins'):
            setattr(self,name,getattr(original,name))
        # No original variable_q/key/bias: A replaces that gate, not multiplies it.

    def node_scores(self, q, k, qt, st, source_static):
        qp,sp=qt[...,None]*self.frequency,st[...,None]*self.frequency
        qs,qc,ss,sc=qp.sin(),qp.cos(),sp.sin(),sp.cos()
        ws,wc=self.gap_weight[0::2],self.gap_weight[1::2]
        time=qs@(sc*ws+ss*wc).transpose(-1,-2)+qc@(sc*wc-ss*ws).transpose(-1,-2)
        if source_static is not None:time=torch.where(source_static[:,None,:],0.,time)
        return q@k.transpose(-1,-2)/math.sqrt(self.dim)+time+self.node_bias

    def _aggregate(self,q,k,messages,qt,st,valid,source_ids,source_static,matrix,yids,xids,relations):
        legal=valid[:,None,:] & (st[:,None,:]<=qt[:,:,None])
        a=relations.edges(matrix,yids,xids)
        b=self.node_scores(q,k,qt,st,source_static).sigmoid()
        index=source_ids[:,None,:].expand_as(legal)
        counts=q.new_zeros(len(q),q.shape[1],self.num_vars).scatter_add(2,index,legal.to(q.dtype))
        degree=counts.gather(2,index).clamp_min(1)
        variables=(counts>0).sum(-1,keepdim=True).clamp_min(1)
        return (a*b*legal/degree/variables)@messages

    def forward(self,y,x,yt,xt,yvalid,source_valid,ytypes,xtypes,yvar,xvar,source_static,matrix,relations):
        base=self.residual(y)
        if not y.shape[1] or not x.shape[1]:return base
        qi,si=torch.where(yvalid.any(0))[0],torch.where(source_valid.any(0))[0]
        if not len(qi) or not len(si):return base
        valid=source_valid[:,si]
        receiver=self.receiver_norm(y[:,qi]+F.pad(ytypes[:,qi],(0,self.dim)))
        source=self.source_norm(x[:,si]+F.pad(xtypes[:,si],(0,self.dim)))
        source=torch.where(valid[...,None],source,0.)
        messages=torch.where(valid[...,None],self.message(source),0.)
        q,k=self.node_q(receiver),self.node_k(source)
        qt=torch.where(yvalid[:,qi],yt[:,qi],0.)
        st=torch.where(valid,xt[:,si],0.)
        active=yvalid[:,qi] & (qt>=st.masked_fill(~valid,float('inf')).amin(1)[:,None])
        chunk=min(self.chunk_size,max(1,self.score_budget//max(1,len(y)*(len(si)+self.num_vars))))
        summaries=[]
        for start in range(0,len(qi),chunk):
            stop=min(start+chunk,len(qi))
            inputs=(q[:,start:stop],k,messages,qt[:,start:stop],st,valid,xvar[:,si],
                    source_static[:,si],matrix,yvar[:,qi[start:stop]],xvar[:,si],relations)
            z=checkpoint(self._aggregate,*inputs,use_reentrant=False) if (
                self.checkpoint_aggregation and self.training and torch.is_grad_enabled()) else self._aggregate(*inputs)
            summaries.append(z)
        delta=self.update(torch.cat((receiver,torch.cat(summaries,1)),-1))
        delta=base.new_zeros(base.shape).index_copy(1,qi,delta)
        full_active=yvalid.new_zeros(yvalid.shape).index_copy(1,qi,active)
        return torch.where(full_active[...,None],base+self.dropout(delta),base)


class RelationQueryAttention(nn.Module):
    """Original query attention plus log(A*b), with the original zero-score null."""
    def __init__(self,original):
        super().__init__()
        for name in ('norm','q','k','v','out','ffn_norm','ffn','dropout'):
            setattr(self,name,getattr(original,name))
        for name in ('heads','head_dim','chunk_size','score_budget','backend','checkpoint_attention'):
            setattr(self,name,getattr(original,name))

    def split(self,x):
        return x.reshape(*x.shape[:2],self.heads,self.head_dim).transpose(1,2)

    def _attend(self,q,k,v,nq,nk,qt,st,valid,static,matrix,yids,xids,op,relations):
        a=relations.edges(matrix,yids,xids)
        legal=valid[:,None,:] & (st[:,None,:]<=qt[:,:,None]) & (a>0)
        log_a=a.clamp_min(torch.finfo(a.dtype).tiny).log()
        bias=log_a+F.logsigmoid(op.node_scores(nq,nk,qt,st,static))
        bias=bias.masked_fill(~legal,-torch.inf)
        bias=F.pad(bias[:,None],(0,1),value=0.)
        if self.backend=='sdpa':
            message=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=0.)
        else:
            score=q@k.transpose(-1,-2)/math.sqrt(self.head_dim)+bias
            message=score.softmax(-1)@v
        return message,legal.any(-1)

    def forward(self,query,memory,qt,mt,qvalid,mvalid,qtypes,mtypes,static,
                query_ids,source_ids,raw_x,identity,matrix,op,relations):
        if not query.shape[1] or not memory.shape[1]:return query
        # Crop columns before building pairwise scalar masks/gates.
        qi,si=torch.where(qvalid.any(0))[0],torch.where(mvalid.any(0))[0]
        if not len(qi) or not len(si):return query
        original=query[:,qi]
        q=self.split(self.q(self.norm(original+qtypes[:,qi])))
        normalized=self.norm(memory[:,si]+mtypes[:,si])
        k,v=self.split(self.k(normalized)),self.split(self.v(normalized))
        k,v=F.pad(k,(0,0,0,1)),F.pad(v,(0,0,0,1))
        # Shared B operator sees [query-Y state || target identity], never future Y values.
        r=op.receiver_norm(torch.cat((original,identity[:,qi]),-1)+F.pad(qtypes[:,qi],(0,op.dim)))
        s=op.source_norm(raw_x[:,si]+F.pad(mtypes[:,si],(0,op.dim)))
        valid=mvalid[:,si]
        s=torch.where(valid[...,None],s,0.)
        nq,nk=op.node_q(r),op.node_k(s)
        query_t=torch.where(qvalid[:,qi],qt[:,qi],0.)
        source_t=torch.where(valid,mt[:,si],0.)
        # Gates and all head scores fit the same budget; no [B,Q,S,D] edge tensor.
        chunk=min(self.chunk_size,max(1,self.score_budget//max(1,len(query)*self.heads*(len(si)+1))))
        outputs=[]
        for start in range(0,len(qi),chunk):
            stop=min(start+chunk,len(qi))
            args=(q[:,:,start:stop],k,v,nq[:,start:stop],nk,query_t[:,start:stop],source_t,
                  valid,static[:,si],matrix,query_ids[:,qi[start:stop]],source_ids[:,si],op,relations)
            message,active=checkpoint(self._attend,*args,use_reentrant=False) if (
                self.checkpoint_attention and self.training and torch.is_grad_enabled()) else self._attend(*args)
            message=message.transpose(1,2).reshape(len(query),stop-start,-1)
            before=original[:,start:stop]
            updated=before+self.dropout(self.out(message))
            updated=updated+self.dropout(self.ffn(self.ffn_norm(updated)))
            outputs.append(torch.where((active & qvalid[:,qi[start:stop]])[...,None],updated,before))
        return query.index_copy(1,qi,torch.cat(outputs,1))

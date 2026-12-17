#!/usr/bin/env python3
"""Synthetic architecture throughput comparison; no dataset or checkout needed."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models import CausalGraphMPGNN, DecayMPGNN, JointGraphTransformer, TripleMPGNN, TTCNMPGNN, TemporalAttentionMPGNN, TemporalTripleMPGNN


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--history-points',type=int,default=24)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--variants',nargs='+',choices=['graph_only_no_r','decay_mpgnn_v2','causal_graph_mpgnn','no_lag','dcf_lag','triple_mpgnn','triple_attention_aggregation','ttcn_mpgnn','temporal_attention_mpgnn','temporal_triple_mean','temporal_triple_attention_fusion','temporal_triple_all_attention'],
        default=['graph_only_no_r','decay_mpgnn_v2','causal_graph_mpgnn'])
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if min(args.batch_size,args.history_points,args.repeats)<1:p.error('Positive sizes required')
    torch.set_num_threads(1);device=torch.device(args.device)
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    torch.manual_seed(47)
    n=args.history_points;t=torch.arange(n+max(1,n//3),device=device).float()*.75/n
    ids=torch.arange(12,device=device).repeat(len(t));times=t.repeat_interleave(12)
    roles=torch.where(times>=.75,torch.where(ids>=6,2,3),torch.where(ids>=6,0,1))
    expand=lambda x:x[None].repeat(args.batch_size,1)
    batch=dict(batch_value=torch.randn(args.batch_size,len(ids),device=device),batch_timestamp=expand(times),
        batch_var_idx=expand(ids),batch_node_type=expand(roles),batch_pred_mask=expand(roles==3),
        batch_pad_mask=expand(torch.ones_like(ids,dtype=torch.bool)))
    kw=dict(num_vars=12,exogenous_var_indices=list(range(6,12)),hid_dim=32,num_heads=4,n_layer=1,dropout=.1)
    variants=[('graph_only_no_r',JointGraphTransformer,dict(receiver_chunk_size=256,
        use_association=False,selection_top_k=None,memory_level='observation',decoder_association=False,
        use_variable_bias=False,use_time_bias=False,checkpoint_attention=True)),
        ('decay_mpgnn_v2',DecayMPGNN,dict(receiver_chunk_size=64,checkpoint_messages=True)),
        ('causal_graph_mpgnn',CausalGraphMPGNN,dict(receiver_chunk_size=256,checkpoint_messages=False)),
        ('no_lag',CausalGraphMPGNN,dict(use_dcf_lag=False)),
        ('dcf_lag',CausalGraphMPGNN,dict(use_dcf_lag=True)),
        ('triple_mpgnn',TripleMPGNN,dict(use_dcf_lag=False)),
        ('triple_attention_aggregation',TripleMPGNN,dict(use_dcf_lag=False,fusion_aggregation='attention')),
        ('ttcn_mpgnn',TTCNMPGNN,dict(ttcn_window_size=300/4000)),
        ('temporal_attention_mpgnn',TemporalAttentionMPGNN,dict(use_dcf_lag=False)),
        ('temporal_triple_mean',TemporalTripleMPGNN,dict(fusion_aggregation='mean')),
        ('temporal_triple_attention_fusion',TemporalTripleMPGNN,dict(fusion_aggregation='attention')),
        ('temporal_triple_all_attention',TemporalTripleMPGNN,dict(within_aggregation='attention',fusion_aggregation='attention'))]
    variants=[v for v in variants if v[0] in args.variants]
    result=dict(torch=torch.__version__,device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        synthetic=True,batch_size=args.batch_size,history_points=n,observed_nodes_per_sample=int((roles!=3).sum()),
        query_nodes_per_sample=int((roles==3).sum()),
        scope='model forward + masked MSE + backward; excludes data/optimizer/validation; different architectures/weights, not numerical parity',
        timings={})
    for name,cls,options in variants:
        torch.manual_seed(47);m=cls(**kw,**options).to(device).train()
        def step():
            m.zero_grad(set_to_none=True);pred=m(**batch).squeeze(-1);mask=batch['batch_pred_mask']
            (pred[mask]-batch['batch_value'][mask]).square().mean().backward()
        step();sync()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        trials=[]
        for _ in range(args.repeats):
            sync();start=time.perf_counter();step();sync();trials.append((time.perf_counter()-start)*1000)
        result['timings'][name]=dict(median_ms=statistics.median(trials),trials_ms=trials,
            parameter_count=sum(p.numel() for p in m.parameters()),settings=options,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
        print(name,result['timings'][name]['median_ms'],flush=True)
        del m
        if device.type=='cuda':torch.cuda.empty_cache()
    if {'decay_mpgnn_v2','causal_graph_mpgnn'} <= result['timings'].keys():
        result['speedup_vs_decay_v2']=result['timings']['decay_mpgnn_v2']['median_ms']/result['timings']['causal_graph_mpgnn']['median_ms']
    rendered=json.dumps(result,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(rendered+'\n')
    print(rendered)


if __name__=='__main__':main()

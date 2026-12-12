import json,sys,torch,functools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import TTCNMPGNN,TripleMPGNN
from torch.profiler import profile,ProfilerActivity,record_function

torch.set_num_threads(1)
torch.manual_seed(47)
n=24;b=32
t=torch.arange(n+n//3).float()*.75/n
ids=torch.arange(12).repeat(len(t));times=t.repeat_interleave(12)
roles=torch.where(times>=.75,torch.where(ids>=6,2,3),torch.where(ids>=6,0,1))
expand=lambda x:x[None].repeat(b,1)
batch=dict(batch_value=torch.randn(b,len(ids)),batch_timestamp=expand(times),batch_var_idx=expand(ids),
    batch_node_type=expand(roles),batch_pred_mask=expand(roles==3),batch_pad_mask=expand(torch.ones_like(ids,dtype=torch.bool)))
def wrap(fn,label):
    @functools.wraps(fn)
    def run(*a,**kw):
        with record_function(label):return fn(*a,**kw)
    return run
results={}
for cls in [TripleMPGNN,TTCNMPGNN]:
    torch.manual_seed(47)
    model=cls(num_vars=12,exogenous_var_indices=list(range(6,12)),hid_dim=32,num_heads=4,n_layer=1,dropout=.1,
              **(dict(ttcn_window_size=.075) if cls is TTCNMPGNN else {})).train()
    def step():
        model.zero_grad(set_to_none=True)
        with record_function('stage.forward'):
            pred=model(**batch).squeeze(-1);loss=(pred[batch['batch_pred_mask']]-batch['batch_value'][batch['batch_pred_mask']]).square().mean()
        with record_function('stage.backward'):loss.backward()
    for _ in range(2):step()
    model.encode_features=wrap(model.encode_features,'stage.features')
    for name in ['fusion','query_y','query_x']:
        module=getattr(model,name);module.forward=wrap(module.forward,'stage.'+name)
    if cls is TTCNMPGNN:
        for role in ['x','y']:
            layer=model.layers[0][role]
            layer.forward=wrap(layer.forward,'stage.ttcn_'+role)
            layer.filter.forward=wrap(layer.filter.forward,'stage.filter_'+role)
    with profile(activities=[ProfilerActivity.CPU],profile_memory=True) as prof:
        for _ in range(3):step()
    events=prof.key_averages()
    stages={e.key:dict(total_ms_per_step=e.cpu_time_total/3000,self_ms_per_step=e.self_cpu_time_total/3000) for e in events if e.key.startswith('stage.')}
    ops=[dict(op=e.key,self_ms_per_step=e.self_cpu_time_total/3000,calls_per_step=e.count/3,net_self_allocated_bytes=e.self_cpu_memory_usage) for e in sorted(events,key=lambda e:e.self_cpu_time_total,reverse=True)[:18]]
    results[cls.__name__]=dict(stages=stages,top_ops=ops)
Path('/tmp/ttcn_stage_profile.json').write_text(json.dumps(dict(scope='CPU synthetic B32, three profiled steps after two warmups; profiler adds overhead',results=results),indent=2))
print(json.dumps(results,indent=2))

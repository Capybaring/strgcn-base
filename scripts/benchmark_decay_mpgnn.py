#!/usr/bin/env python3
"""Compare the same synthetic batch/weights with pre-optimization DecayMPGNN.

Reads baseline source with git show; never checks out files or touches datasets.
Run on the training GPU to measure actual speed; CPU results do not predict CUDA.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import DecayMPGNN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', default='3e5c37d')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--history-points', type=int, default=24)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--no-checkpoint', action='store_true')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if min(args.batch_size, args.history_points, args.repeats) < 1:
        p.error('Sizes and repeats must be positive')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    source = subprocess.check_output(['git', 'show', f'{args.baseline}:models/STRGCN/DecayMPGNN.py'],
                                     cwd=ROOT, text=True)
    name = 'models.STRGCN._decay_benchmark_baseline'
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, f'git:{args.baseline}:DecayMPGNN.py', 'exec'), module.__dict__)
    torch.manual_seed(47)
    kw = dict(num_vars=12, exogenous_var_indices=list(range(6,12)), hid_dim=32,
              num_heads=4, dropout=.1, checkpoint_messages=not args.no_checkpoint)
    baseline = module.DecayMPGNN(**kw).to(device)
    optimized = DecayMPGNN(**kw).to(device)
    optimized.load_state_dict(baseline.state_dict(), strict=True)
    n = args.history_points
    t = torch.arange(n+max(1,n//3),device=device).float()*.75/n
    ids = torch.arange(12,device=device).repeat(len(t))
    times = t.repeat_interleave(12)
    roles = torch.where(times >= .75, torch.where(ids>=6,2,3), torch.where(ids>=6,0,1))
    expand = lambda x: x[None].repeat(args.batch_size,1)
    batch = dict(batch_value=torch.randn(args.batch_size,len(ids),device=device),
        batch_timestamp=expand(times), batch_var_idx=expand(ids), batch_node_type=expand(roles),
        batch_pred_mask=expand(roles==3), batch_pad_mask=expand(torch.ones_like(ids,dtype=torch.bool)))
    mask = batch['batch_pred_mask']
    # Deterministic prediction/parameter-gradient parity; dropout disabled only
    # for this check. Timings below use train mode, dropout and checkpoints.
    outputs=[]
    for model in (baseline, optimized):
        model.eval(); model.zero_grad(set_to_none=True)
        outputs.append(model(**batch))
        outputs[-1].square().sum().backward()
    torch.testing.assert_close(outputs[0],outputs[1],atol=2e-5,rtol=2e-4)
    max_grad=0.
    for (name,a),(other,b) in zip(baseline.named_parameters(),optimized.named_parameters()):
        assert name == other and (a.grad is None) == (b.grad is None),name
        if a.grad is not None:
            torch.testing.assert_close(a.grad,b.grad,atol=2e-4,rtol=2e-3,msg=name)
            max_grad=max(max_grad,float((a.grad-b.grad).abs().max()))
    result=dict(baseline=args.baseline,torch=torch.__version__,device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        synthetic=True,batch_size=args.batch_size,history_points=n,
        observed_nodes_per_sample=int((roles!=3).sum()),query_nodes_per_sample=int((roles==3).sum()),
        checkpoint=not args.no_checkpoint,max_prediction_abs_difference=float((outputs[0]-outputs[1]).detach().abs().max()),
        max_parameter_gradient_abs_difference=max_grad,
        scope='model forward + masked MSE + backward; excludes optimizer/data/validation',timings={})
    del outputs
    for name,model in [('baseline',baseline),('optimized',optimized)]:
        model.train()
        def step():
            model.zero_grad(set_to_none=True)
            pred=model(**batch).squeeze(-1)
            (pred[mask]-batch['batch_value'][mask]).square().mean().backward()
        for _ in range(2): step()
        sync()
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        trials=[]
        for _ in range(args.repeats):
            sync(); start=time.perf_counter(); step(); sync()
            trials.append((time.perf_counter()-start)*1000)
        result['timings'][name]=dict(median_ms=statistics.median(trials),trials_ms=trials,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
    result['speedup']=result['timings']['baseline']['median_ms']/result['timings']['optimized']['median_ms']
    rendered=json.dumps(result,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+'\n')
    print(rendered)


if __name__ == '__main__':
    main()

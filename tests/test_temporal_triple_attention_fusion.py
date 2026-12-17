"""Only X->Y aggregation changes: formulas, gradients, isolation and execution."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F
import yaml

from models import TemporalTripleMPGNN
from models.STRGCN.TemporalAttentionMPGNN import LateVariablePrefixMPGNN
from models.STRGCN.LateVariableAttentionMPGNN import LateVariableAttentionMPGNN
from test_decay_mpgnn import batch
from test_tpatch_records import make_data
import test_triple_mpgnn as baseline

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    torch.manual_seed(5)
    y = torch.randn(2, 5, 16, dtype=torch.double, requires_grad=True)
    x = torch.randn(2, 6, 16, dtype=torch.double, requires_grad=True)
    yt = torch.tensor([[.1,.2,.8,0.,0.],[0.,.4,.8,0.,0.]], dtype=torch.double)
    xt = torch.tensor([[.2,.2,.7,1.,float('inf'),float('inf')],
                       [.1,.3,.6,1.,float('inf'),float('inf')]], dtype=torch.double)
    yv = torch.tensor([[1,1,1,0,0],[1,1,1,0,0]], dtype=torch.bool)
    xv = torch.tensor([[1,1,0,1,0,0],[0,0,0,0,0,0]], dtype=torch.bool)
    return y,x,yt,xt,yv,xv,torch.randn(2,5,8,dtype=torch.double),torch.randn(2,6,8,dtype=torch.double)


@pytest.mark.parametrize('backend', ['sdpa', 'reference'])
@pytest.mark.parametrize('checkpoint', [False, True])
def test_attention_matches_dense_values_and_all_gradients(backend, checkpoint):
    torch.manual_seed(17)
    op = LateVariableAttentionMPGNN(LateVariablePrefixMPGNN(8,0.),8,
        chunk_size=2,score_budget=28,backend=backend,checkpoint_aggregation=checkpoint).double()
    torch.nn.init.normal_(op.q.weight)  # Exercise learned non-uniform weights.
    ref = copy.deepcopy(op)
    a = inputs()
    b = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in a)
    actual = op(*a)
    y,x,yt,xt,yv,xv,ty,tx = b
    source = ref.source_norm(x+F.pad(tx,(0,8)))
    receiver = ref.receiver_norm(y+F.pad(ty,(0,8)))
    messages = ref.message(source)
    legal = xv[:,None,:] & (xt[:,None,:] <= yt[:,:,None])
    scores = ref.q(receiver) @ ref.k(source).transpose(-1,-2) / 8**.5
    active = legal.any(-1)
    scores = scores.masked_fill(~legal,-torch.inf)
    scores = torch.where(active[...,None],scores,0.)
    weights = torch.where(legal,scores.softmax(-1),0.)
    summary = weights@messages
    base = ref.residual(y)
    expected = torch.where((yv&active)[...,None],
        base+ref.update(torch.cat((receiver,summary),-1)),base)
    torch.testing.assert_close(actual,expected)
    actual.square().sum().backward(); expected.square().sum().backward()
    torch.testing.assert_close(a[0].grad,b[0].grad);torch.testing.assert_close(a[1].grad,b[1].grad)
    for (name,p),(_,q) in zip(op.named_parameters(),ref.named_parameters()):
        torch.testing.assert_close(p.grad,q.grad,msg=name)


def model(aggregation='attention', **kwargs):
    torch.manual_seed(47)
    return TemporalTripleMPGNN(num_vars=4,exogenous_var_indices=[0,2,3],
        hid_dim=8,num_heads=2,dropout=0.,fusion_aggregation=aggregation,**kwargs)


def test_initial_uniform_fusion_and_unchanged_xx_yy_parameters_and_rng():
    mean = model('mean').eval(); rng = torch.random.get_rng_state().clone()
    attention = model().eval()
    torch.testing.assert_close(rng,torch.random.get_rng_state(),rtol=0,atol=0)
    mean_params = dict(mean.named_parameters())
    for name,p in attention.named_parameters():
        if name in mean_params:
            torch.testing.assert_close(p,mean_params[name],rtol=0,atol=0,msg=name)
    assert isinstance(attention.within_x,LateVariablePrefixMPGNN)
    assert isinstance(attention.within_y,LateVariablePrefixMPGNN)
    assert isinstance(attention.fusion,LateVariableAttentionMPGNN)
    torch.testing.assert_close(attention(**batch()),mean(**batch()))
    captures = {'x':[], 'y':[]}
    for m in (mean,attention):
        m.within_x.register_forward_hook(lambda mod,args,out:captures['x'].append(out.detach()))
        m.within_y.register_forward_hook(lambda mod,args,out:captures['y'].append(out.detach()))
    torch.nn.init.normal_(attention.fusion.q.weight)
    mean(**batch());attention(**batch())
    for values in captures.values():
        torch.testing.assert_close(values[0],values[1],rtol=0,atol=0)


@pytest.mark.parametrize('mode', ['FullExo','HistExo','NoExo'])
def test_static_padding_labels_permutation_and_batch_independence(monkeypatch, mode):
    monkeypatch.setattr(baseline,'model',model)
    baseline.test_modes_padding_static_baseline_permutation_gradients_and_batch_independence(mode)


def test_future_x_is_not_a_historical_fusion_source():
    m = model().eval();torch.nn.init.normal_(m.fusion.q.weight)
    captures=[]
    h=m.fusion.register_forward_hook(lambda mod,args,out:captures.append(out.detach().clone()))
    before=m(**batch())
    changed=batch();changed['batch_value'][0,10]+=100
    after=m(**changed)
    torch.testing.assert_close(captures[0],captures[1])
    torch.testing.assert_close(before[:,9],after[:,9])
    assert not torch.allclose(before[:,11],after[:,11])
    h.remove()


def test_shell_plans_attention_fusion_only_for_all_seeds_and_datasets(tmp_path):
    out=tmp_path/'plan'
    env=dict(os.environ,PYTHON=sys.executable,DRY_RUN='1',RUN_DIR=str(out),
             FUSION_AGGREGATION='attention',JOBS='1')
    p=subprocess.run(['bash','scripts/run_temporal_triple_mpgnn_multiseed.sh','records','--device','cuda:2'],
        cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    assert p.returncode==0,p.stdout+p.stderr
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['fusion_aggregation']=='attention'
    paths=list(out.glob('seed_*/FullExo/*/config.yaml'));assert len(paths)==12
    for path in paths:
        config=yaml.safe_load(path.read_text())
        assert config['model_config']['model_params']['fusion_aggregation']=='attention'
        assert config['train_config']['batch_size']==(192 if path.parent.name=='ushcn' else 32)
        single=json.loads((path.parents[2]/'manifest.json').read_text())
        assert single['architecture_version']=='temporal_triple_mpgnn_attention_fusion_v1'


def test_four_dataset_tiny_training(tmp_path):
    for d in ('activity','mimic','physionet','ushcn'):
        make_data(tmp_path/'data',d,n=5)
    out=tmp_path/'run'
    p=subprocess.run([sys.executable,'scripts/run_temporal_triple_mpgnn.py',
        '--output',str(out),'--data-root',str(tmp_path/'data'),'--device','cpu',
        '--datasets','activity','mimic','physionet','ushcn','--seed','2025',
        '--fusion-aggregation','attention','--epochs','1','--small-model',
        '--max-samples-per-split','1'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(x.read_text()[-1800:] for x in out.glob('FullExo/*/run.log'))
    assert p.returncode==0,p.stdout+p.stderr+logs
    paths=list(out.glob('FullExo/*/results/metrics.json'));assert len(paths)==4
    for path in paths:
        protocol=json.loads(path.read_text())['protocol']['graph_operator']
        assert protocol['fusion_aggregation']=='attention'
        assert protocol['within_role_aggregation']=='mean'
        assert protocol['checkpoint_aggregation']


def test_single_runner_can_disable_fusion_recomputation(tmp_path):
    out=tmp_path/'plan'
    p=subprocess.run([sys.executable,'scripts/run_temporal_triple_mpgnn.py',
        '--output',str(out),'--datasets','mimic','--device','cpu',
        '--fusion-aggregation','attention','--no-checkpoint','--plan-only'],
        cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert p.returncode==0,p.stdout+p.stderr
    config=yaml.safe_load((out/'FullExo/mimic/config.yaml').read_text())
    assert config['model_config']['model_params']['checkpoint_aggregation'] is False


def test_checkpoint_does_not_retain_pairwise_attention_masks():
    op=LateVariableAttentionMPGNN(LateVariablePrefixMPGNN(8,0.),8,
        chunk_size=2,score_budget=16,checkpoint_aggregation=True).double().train()
    shapes=[]
    def save(tensor):
        shapes.append((tensor.dtype,tuple(tensor.shape)))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(save,lambda x:x):
        result=op(*inputs())
    assert not any(dtype==torch.bool and len(shape)==4 for dtype,shape in shapes)
    result.square().sum().backward()


def test_uniform_training_preserves_full_shape_dropout_assignment():
    torch.manual_seed(18)
    mean=LateVariablePrefixMPGNN(8,.2).double().train()
    attention=LateVariableAttentionMPGNN(copy.deepcopy(mean),8,
        chunk_size=2,score_budget=16).double().train()
    a=inputs()
    torch.manual_seed(29)
    expected=mean(*a)
    state=torch.random.get_rng_state().clone()
    torch.manual_seed(29)
    actual=attention(*a)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.random.get_rng_state(),state,rtol=0,atol=0)

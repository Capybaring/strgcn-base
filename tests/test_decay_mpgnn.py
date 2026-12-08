"""Mathematical reference, causal paths, gradients and actual CLI training."""
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from models import DecayMPGNN
from models.STRGCN.DecayMPGNN import RoutedAttention, SoftLagCorrelation
from test_tpatch_records import make_data
from test_exen_processed import archive

ROOT = Path(__file__).resolve().parents[1]


def model(**kwargs):
    torch.manual_seed(47)
    return DecayMPGNN(num_vars=4, exogenous_var_indices=[0, 2, 3], hid_dim=8,
                     num_heads=2, dropout=0., **kwargs)


def batch():
    return dict(
        batch_value=torch.tensor([[1., 2., 3., 1., 2., 4., 2., 5., 6., 123., 7., 456., float('nan')]]),
        batch_timestamp=torch.tensor([[0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, float('nan')]]),
        batch_var_idx=torch.tensor([[0, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, -99]]),
        batch_node_type=torch.tensor([[0, 1, 0, 1, 0, 1, 0, 1, 0, 3, 2, 3, -99]]),
        batch_pred_mask=torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0]]),
        batch_pad_mask=torch.tensor([[1]*12+[0]]))


def test_standard_time_encoding_and_shared_initial_projection():
    m = model()
    t = torch.tensor([0., .3, 2.])
    p = m.time(t)
    freq = 10000. ** (-torch.arange(0, 8, 2) / 8.)
    torch.testing.assert_close(p[:, 0::2], torch.sin(t[:, None]*freq))
    torch.testing.assert_close(p[:, 1::2], torch.cos(t[:, None]*freq))
    assert m.encoder.in_features == 9


def test_soft_correlation_matches_direct_weighted_pearson_at_each_prefix():
    torch.manual_seed(0)
    lag = SoftLagCorrelation(8, 2, 2, False).double()
    values = torch.tensor([1., 3., 2., 2., 6., 4.], dtype=torch.float64)
    times = torch.tensor([0., 2., 5., 1., 3., 6.], dtype=torch.float64)
    ids = torch.tensor([0, 0, 0, 1, 1, 1])
    roles = torch.tensor([0, 0, 0, 1, 1, 1])
    identity = torch.randn(2, 8, dtype=torch.float64)
    table = lag.build(values, times, ids, roles, torch.zeros(6, dtype=torch.bool), identity)[(0, 1)]
    cutoffs = torch.tensor([-.1, 1., 3., 6.], dtype=torch.float64)
    actual, supported = lag.evaluate(table, cutoffs)
    for i, cutoff in enumerate(cutoffs):
        gap = times[3:, None] - times[None, :3]
        w = torch.exp(-.5*((gap[..., None]-table.center)/table.width).square())
        w *= ((gap >= 0) & (times[3:, None] <= cutoff))[..., None]
        mass = w.sum((0, 1))
        z = mass.clamp_min(1e-8)
        x, y = values[None, :3, None], values[3:, None, None]
        mx, my = (w*x).sum((0, 1))/z, (w*y).sum((0, 1))/z
        vx = ((w*x*x).sum((0, 1))/z-mx.square()).clamp_min(0)
        vy = ((w*y*y).sum((0, 1))/z-my.square()).clamp_min(0)
        rho = (((w*x*y).sum((0, 1))/z-mx*my)/(vx*vy).clamp_min(1e-16).sqrt()).clamp(-1, 1)
        effective = mass.square()/w.square().sum((0, 1)).clamp_min(1e-16)
        expected = torch.nn.functional.logsigmoid(lag.strength(torch.stack(
            (rho, rho.square(), effective.log1p(), mass.log1p()), -1)).squeeze(-1))
        torch.testing.assert_close(actual[:, i], expected)
        assert torch.equal(supported[:, i], (mass > 1e-8) & (vx > 1e-8) & (vy > 1e-8))


def test_routing_prior_is_inside_standard_attention_with_null_not_output_gate():
    torch.manual_seed(3)
    lag = SoftLagCorrelation(8, 2, 8, False)
    values, times = torch.tensor([1., 2., 3., 4.]), torch.tensor([0., .1, .2, .3])
    ids, roles = torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, 0, 1])
    tables = lag.build(values, times, ids, roles, torch.zeros(4, dtype=torch.bool), torch.randn(2, 8))
    layer = RoutedAttention(8, 2, 0., 8, 'reference')
    query, memory = torch.randn(2, 8), torch.randn(2, 8)
    qt, mt = torch.tensor([.4, .5]), torch.tensor([0., .2])
    qtypes, mtypes = torch.randn(2, 8), torch.randn(2, 8)
    q = layer.split(layer.q(layer.norm(query+qtypes)))
    k = layer.split(layer.k(layer.norm(memory+mtypes)))
    v = layer.split(layer.v(layer.norm(memory+mtypes)))
    table = tables[(0, 1)]
    score, valid = lag.evaluate(table, qt)
    logprior = score[..., None]-.5*((qt[None, :, None]-mt[None, None]-table.center[:, None, None])
                                  /table.width[:, None, None]).square()
    logprior = torch.where(valid[..., None], logprior, 0.)
    logits = torch.cat((q@k.transpose(-1,-2)/2.+logprior, torch.zeros(2,2,1)), -1)
    value = torch.cat((v, torch.zeros(2,1,4)), 1)
    message = (logits.softmax(-1)@value).transpose(0,1).reshape(2,8)
    expected = query+layer.out(message)
    expected = expected+layer.ffn(layer.ffn_norm(expected))
    actual = layer(query,memory,qt,mt,torch.ones(2,dtype=torch.long),torch.zeros(2,dtype=torch.long),
                   qtypes,mtypes,torch.zeros(2,dtype=torch.bool),lag,tables)
    torch.testing.assert_close(actual,expected)


@pytest.mark.parametrize('checkpoint', [False, True])
def test_sdpa_reference_chunking_and_gradients(checkpoint):
    a = model(receiver_chunk_size=2, checkpoint_messages=checkpoint)
    b = model(receiver_chunk_size=64, checkpoint_messages=False, attention_backend='reference')
    b.load_state_dict(a.state_dict())
    x, y = a(**batch()), b(**batch())
    torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
    x.square().sum().backward()
    y.square().sum().backward()
    for (name,p),(other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name == other
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
            torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=2e-3,msg=name)
    assert a.lag.pair[-1].weight.grad.abs().sum() > 0
    assert a.memory.rate.grad.abs().sum() > 0


def test_labels_padding_late_future_x_and_query_independence():
    m = model().eval()
    inputs = batch()
    expected = m(**inputs)
    altered = {k:v.clone() for k,v in inputs.items()}
    altered['batch_value'][:, [9,11,12]] = float('nan')
    torch.testing.assert_close(m(**altered), expected)
    altered['batch_value'][0,10] = 1000.
    actual = m(**altered)
    torch.testing.assert_close(actual[:,9],expected[:,9])
    assert not torch.allclose(actual[:,11],expected[:,11])
    keep = torch.tensor([i for i in range(13) if i != 11])
    torch.testing.assert_close(m(**{k:v[:,keep] for k,v in inputs.items()})[:,9],expected[:,9])
    values = inputs['batch_value'].clone().requires_grad_()
    m(**dict(inputs,batch_value=values))[:,9].sum().backward()
    assert (values.grad[0,[9,10,11,12]] == 0).all()


def test_history_prefix_relation_and_separate_role_encoders():
    m = model().eval()
    inputs = batch()
    values,times,ids,roles = (inputs[k][0,:9] for k in
        ('batch_value','batch_timestamp','batch_var_idx','batch_node_type'))
    h,static,types = m.encode_observations(values,times,ids,roles)
    tables = m.lag.build(values,times,ids,roles,static,m.variable.weight)
    altered = values.clone()
    altered[times >= .5] += 100
    hh,_,_ = m.encode_observations(altered,times,ids,roles)
    torch.testing.assert_close(h[times < .5],hh[times < .5])
    other = m.lag.build(altered,times,ids,roles,static,m.variable.weight)
    for key in tables:
        for x,y in zip(m.lag.evaluate(tables[key],torch.tensor([.3])),
                       m.lag.evaluate(other[key],torch.tensor([.3]))):
            torch.testing.assert_close(x,y)
    changed_y = values.clone(); changed_y[roles == 1] += 20
    other,_,_ = m.encode_observations(changed_y,times,ids,roles)
    torch.testing.assert_close(h[roles == 0],other[roles == 0])
    changed_x = values.clone(); changed_x[ids == 0] += 20
    other,_,_ = m.encode_observations(changed_x,times,ids,roles)
    assert not torch.allclose(h[(ids == 2)&(times > .2)],other[(ids == 2)&(times > .2)])


def test_permutation_tied_times_batch_independence_and_empty_inputs():
    m = model().eval()
    inputs = batch()
    # Duplicate a same-variable observation at exactly the same physical time.
    inputs = {k:torch.cat((v,v[:,2:3]),1) for k,v in inputs.items()}
    expected = m(**inputs)
    order = torch.randperm(14)
    torch.testing.assert_close(m(**{k:v[:,order] for k,v in inputs.items()}),expected[:,order])
    torch.testing.assert_close(m(**{k:v.repeat(2,1) for k,v in inputs.items()}),expected.repeat(2,1,1))
    for remove in ([0,2,4,6,8,10,13], list(range(9))+[10,13]):
        missing = {k:v.clone() for k,v in inputs.items()}
        missing['batch_pad_mask'][:,remove] = 0
        assert torch.isfinite(m(**missing)).all()


def test_static_baseline_duplicate_bypass_and_finite_metadata_validation():
    m = model(static_var_indices=[2]).eval()
    inputs = batch()
    expected = m(**inputs)
    inputs['batch_value'][0,8] = 9999.  # later static copy must never be consumed
    torch.testing.assert_close(m(**inputs),expected)
    with pytest.raises(ValueError,match='roles'):
        bad = {k:v.clone() for k,v in inputs.items()}; bad['batch_node_type'][0,0] = 1
        m(**bad)


def test_history_only_ignores_future_x_and_future_x_never_estimates_relations():
    m = model(include_future_x=False).eval()
    inputs = batch()
    before = m(**inputs)
    changed = {k:v.clone() for k,v in inputs.items()}
    changed['batch_value'][0,10] = float('inf')
    changed['batch_timestamp'][0,10] = float('nan')
    torch.testing.assert_close(m(**changed),before)
    captured = []
    original = m.lag.build
    def build(*args):
        table = original(*args)
        captured.append(table)
        return table
    m.lag.build = build
    m.include_future_x = True
    m(**inputs)
    changed = {k:v.clone() for k,v in inputs.items()}
    changed['batch_value'][0,10] += 1000.
    m(**changed)
    for key in captured[0]:
        torch.testing.assert_close(captured[0][key].prefix,captured[1][key].prefix)


@pytest.mark.parametrize('mode',['HistExo','NoExo'])
def test_cli_input_ablations_train_with_same_targets(tmp_path,mode):
    make_data(tmp_path/'data','activity',n=5)
    output=tmp_path/'run'
    result=subprocess.run([sys.executable,'scripts/run_decay_mpgnn.py','--output',str(output),
        '--datasets','activity','--data-root',str(tmp_path/'data'),'--input-mode',mode,
        '--epochs','1','--batch-size','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    assert result.returncode == 0,result.stdout+result.stderr
    metrics=json.loads((output/mode/'activity/results/metrics.json').read_text())
    assert metrics['protocol']['known_future_exogenous_var_ids']==[]
    assert math.isfinite(metrics['test']['mse'])


@pytest.mark.parametrize('dataset',['activity','mimic','physionet','ushcn'])
def test_cli_actual_train_validation_test_and_exports(tmp_path,dataset):
    make_data(tmp_path/'data',dataset,n=5)
    output=tmp_path/'run'
    command=[sys.executable,'scripts/run_decay_mpgnn.py','--output',str(output),
             '--datasets',dataset,'--data-root',str(tmp_path/'data'),'--device','cpu',
             '--epochs','1','--batch-size','1','--small-model','--max-samples-per-split','1']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=180)
    assert result.returncode == 0, result.stdout+result.stderr
    metrics=json.loads((output/'FullExo'/dataset/'results/metrics.json').read_text())
    protocol=metrics['protocol']['graph_operator']
    assert protocol['prefix_causal'] and protocol['no_top_k']
    assert math.isfinite(metrics['test']['mse'])
    assert protocol['static_var_indices'] == ([0,1,2,3] if dataset=='physionet' else [])
    assert (output/'FullExo'/dataset/'results/test_y_mask.npy').exists()


def test_launcher_dry_run_modes_and_isolated_configs(tmp_path):
    output=tmp_path/'plan'
    result=subprocess.run([sys.executable,'scripts/run_decay_mpgnn.py','--output',str(output),
        '--datasets','activity','BE','--compare-exogenous','--plan-only'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode == 0,result.stderr
    for mode in ('FullExo','NoExo'):
        for dataset in ('activity','BE'):
            config=yaml.safe_load((output/mode/dataset/'config.yaml').read_text())
            assert config['model_config']['model_name']=='DecayMPGNN'
            assert config['model_config']['model_params']['include_future_x'] == (mode=='FullExo')
            assert config['data_config']['dataset_params']['use_exogenous'] == (mode=='FullExo')


def test_processed_dag_cli_training_metrics_and_protocol(tmp_path):
    path, _, _ = archive(tmp_path)
    config = yaml.safe_load((ROOT/'config/DecayMPGNN/processed/BE.yaml').read_text())
    config['global_config']['exen_data_path'] = str(path)
    config['data_config']['data_processor_params'].update(history_len=7,forecast_len=3,target_names=['Y'],
                                                         max_windows_per_split=1)
    config['model_config']['model_params'].update(hid_dim=8,num_heads=2,dropout=0.)
    config['train_config']['trainer_params']['max_epoch_num'] = 1
    config['train_config']['batch_size'] = 1
    cfg = tmp_path/'config.yaml'; cfg.write_text(yaml.safe_dump(config))
    out = tmp_path/'results'
    result = subprocess.run([sys.executable,'main.py','--config_path',str(cfg),'--device','cpu',
        '--model_save_dir_path',str(tmp_path/'checkpoints'),'--result_save_dir_path',str(out)],
        cwd=ROOT,capture_output=True,text=True,timeout=120)
    assert result.returncode == 0,result.stdout+result.stderr
    metrics = json.loads((out/'metrics.json').read_text())
    assert math.isfinite(metrics['test']['mse_norm'])
    assert metrics['protocol']['primary_space']=='train_standardized'
    assert metrics['protocol']['graph_operator']['prefix_causal']
    assert (out/'test_window_id.npy').exists()

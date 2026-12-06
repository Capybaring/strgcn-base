"""No S/selection parameters; full time-prefix graph; same known-X readout."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from test_selected_joint_graph import batch, model
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


def graph_model(**kwargs):
    return model(use_association=False, selection_top_k=None,
                 memory_level='observation', decoder_association=False, **kwargs)


@pytest.mark.parametrize('backend', ['reference', 'sdpa'])
def test_graph_matches_dense_all_variable_time_prefix_attention(backend):
    m = graph_model(attention_backend=backend).double().eval()
    assert m.association is None and m.history_encoder is None
    assert not any('association' in name for name, _ in m.named_parameters())
    x = batch()
    times = x['batch_timestamp'][:, :8].double()
    ids = x['batch_var_idx'][:, :8]
    roles = x['batch_node_type'][:, :8]
    values = x['batch_value'][:, :8].double().requires_grad_()
    h0 = m.encoder(values[..., None]) + m.time_embedding(times) + m.variable(ids)
    if h0.ndim == 2:
        h0 = h0[None]
    layer = m.layers[0]
    n = layer.norm_attention(h0)
    q, k, v = [layer._heads(p[0](n)) for p in (layer.q_proj, layer.k_proj, layer.v_proj)]
    score = q @ k.transpose(-1, -2) / math.sqrt(layer.head_dim)
    u = layer.adj_U(ids).reshape(1, 8, 2, -1).transpose(1, 2)
    w = layer.adj_V(ids).reshape(1, 8, 2, -1).transpose(1, 2)
    score = score + layer.variable_strength[None, :, None, None] * (u @ w.transpose(-1, -2))
    legal = times[0][None, :] <= times[0][:, None]
    weights = score.masked_fill(~legal[None, None], -torch.inf).softmax(-1)
    expected = h0 + layer.out_proj[0]((weights @ v).transpose(1, 2).reshape_as(h0))
    expected = expected + layer.ffn(layer.norm_ffn(expected))
    actual = m.encode_observations(values, times, ids, roles)
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
    ga, = torch.autograd.grad(actual.square().sum(), values, retain_graph=True)
    ge, = torch.autograd.grad(expected.square().sum(), values)
    torch.testing.assert_close(ga, ge, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize('revin', [False, True])
def test_future_x_used_labels_ignored_and_plain_fast_readout(revin):
    m = graph_model(use_revin=revin).eval()
    x = batch()
    values = x['batch_value'].clone().requires_grad_()
    out = m(**dict(x, batch_value=values))
    out.square().sum().backward()
    # Each future X is later than the first target but remains an allowed key.
    assert (values.grad[:, 5:8].abs() > 0).all()
    assert (values.grad[:, 8:] == 0).all()
    changed = {k: v.clone() for k, v in x.items()}
    changed['batch_value'][:, 8:] = float('nan')
    torch.testing.assert_close(m(**changed), out)
    order = torch.tensor([10, 9, 4, 7, 0, 5, 8, 1, 6, 3, 2])
    torch.testing.assert_close(m(**{k: v[:, order] for k, v in x.items()}), out[:, order])
    changed['batch_pad_mask'][:, :8] = 0
    assert m(**changed).isfinite().all()
    p = m.protocol()
    assert p['selection_top_k'] is None and p['use_association'] is False
    assert p['variable_pooling_stages'] == 0 and p['encoder_mean_pooling'] is False
    assert p['decoder_association'] is False and p['optimized_observation'] is True
    assert p['use_variable_bias'] is True and p['use_time_bias'] is False


def test_launcher_matches_old_training_inputs_and_isolates_outputs(tmp_path):
    folders = {}
    for launcher in ('run_graph_only.sh', 'run_mlp_r_graph.sh'):
        output = tmp_path / launcher
        env = dict(os.environ, PYTHON=sys.executable, INPUT_MODE='compare', DRY_RUN='1',
                   RUN_DIR=str(output), BATCH_SIZE='32', USE_REVIN='0')
        run = subprocess.run(['bash', f'scripts/{launcher}', 'records', '--device', 'cuda:2'],
                             cwd=ROOT, env=env, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        folders[launcher] = output
    new = folders['run_graph_only.sh']
    manifest = json.loads((new / 'manifest.json').read_text())
    assert manifest['use_association'] is False and manifest['selection_top_k'] is None
    assert manifest['execution_order'] == ['FullExo', 'NoExo']
    for path in new.glob('*/*/config.yaml'):
        c = yaml.safe_load(path.read_text())
        old = yaml.safe_load((folders['run_mlp_r_graph.sh'] / path.relative_to(new)).read_text())
        assert c['data_config'] == old['data_config']
        assert c['train_config'] == old['train_config']
        p = c['model_config']['model_params']
        assert p['selection_top_k'] is None and p['use_association'] is False
        assert p['use_variable_bias'] is True and p['optimize_observation'] is True
        assert p['memory_level'] == 'observation' and p['decoder_association'] is False


def test_four_datasets_train_full_and_no_exogenous_with_graph_only(tmp_path):
    for ds in ('activity', 'mimic', 'physionet', 'ushcn'):
        make_data(tmp_path, ds)
    output = tmp_path / 'run'
    run = subprocess.run([sys.executable, 'scripts/run_joint_graph_transformer.py',
        '--output', str(output), '--data-root', str(tmp_path), '--datasets',
        'activity', 'mimic', 'physionet', 'ushcn', '--no-association', '--compare-exogenous',
        '--epochs', '1', '--batch-size', '1', '--small-model', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    logs = '\n'.join(p.read_text()[-2000:] for p in output.glob('*/*/run.log'))
    assert run.returncode == 0, run.stdout + run.stderr + logs
    rows = json.loads((output / 'summary.json').read_text())
    assert len(rows) == 8
    for r in rows:
        assert r['exit_code'] == 0 and np.isfinite(r['mse']) and np.isfinite(r['mae'])
        assert r['selection_top_k'] is None and r['use_association'] is False
        p = json.loads((output / r['input_mode'] / r['dataset'] /
                        'results/evaluation_protocol.json').read_text())
        assert p['graph_operator']['use_association'] is False
        assert p['graph_operator']['variable_pooling_stages'] == 0
        assert p['use_exogenous'] is (r['input_mode'] == 'FullExo')
        assert bool(p['known_future_exogenous_var_ids']) is (r['input_mode'] == 'FullExo')

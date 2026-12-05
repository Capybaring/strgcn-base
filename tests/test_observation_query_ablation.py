"""Decoder-only ablation: unchanged encoder, plain attention over known points."""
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


@pytest.mark.parametrize('backend', ['sdpa', 'reference'])
@pytest.mark.parametrize('chunk', [1, 128])
def test_plain_decoder_matches_independent_dense_attention(backend, chunk):
    m = model(memory_level='observation', decoder_association=False,
              attention_backend=backend, receiver_chunk_size=chunk).double().eval()
    h = torch.randn(7, 8, dtype=torch.double, requires_grad=True)
    ids = torch.tensor([0, 1, 2, 3, 0, 1, 2])
    # All future X keys are later than the query; FullExo still permits access.
    times = torch.tensor([0., 0., 1., 1., 4., 5., 6.], dtype=torch.double)
    roles = torch.tensor([0, 0, 0, 1, 2, 2, 2])
    context = m.association(h, ids, roles, m.variable.weight, m.exogenous_ids)
    target_ids = torch.tensor([3, 4])
    target_times = torch.tensor([2., 3.], dtype=torch.double)
    query = m.query_time_embedding(target_times[None]) + m.variable(target_ids)
    query = query[None] if query.ndim == 2 else query
    d = m.query_decoder
    q = d._heads(d.q_proj[0](d.norm_attention(query)))
    normalized = d.norm_history(h[None])
    k, v = [d._heads(p[0](normalized)) for p in (d.k_proj, d.v_proj)]
    weights = (q @ k.transpose(-1, -2) / math.sqrt(d.head_dim)).softmax(-1)
    out = query + d.out_proj[0]((weights @ v).transpose(1, 2).reshape_as(query))
    expected_hidden = out + d.ffn(d.norm_ffn(out))
    expected = m.readout(expected_hidden)[0, :, 0]
    actual = m.forecast_from_observations(h, times, ids, target_times, target_ids, context)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)
    # Altering S/Top-K after encoding has no effect on this decoder.
    context.scores = context.scores * 1000
    context.selected = ~context.selected
    context.source = context.source * 1000
    context.receiver = context.receiver * -1000
    again = m.forecast_from_observations(h, times, ids, target_times, target_ids, context)
    torch.testing.assert_close(again, actual)
    actual.square().sum().backward()
    assert h.grad[4:].abs().sum() > 0
    assert d.association_strength.grad is None


def test_encoder_and_random_initialization_unchanged_and_point_keys_not_pooled():
    associated = model().eval()
    plain = model(memory_level='observation', decoder_association=False).eval()
    assert associated.state_dict().keys() == plain.state_dict().keys()
    for key, value in associated.state_dict().items():
        torch.testing.assert_close(value, plain.state_dict()[key], rtol=0, atol=0)
    x = batch()
    values, times, ids, roles = [x[key][:, :8] for key in (
        'batch_value', 'batch_timestamp', 'batch_var_idx', 'batch_node_type')]
    a, ca = associated._encode_selected(values, times, ids, roles)
    b, cb = plain._encode_selected(values, times, ids, roles)
    # Merged attention groups can choose different floating-point kernel shapes.
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(ca.scores, cb.scores, rtol=0, atol=0)
    assert torch.equal(ca.selected, cb.selected)
    observed_keys = []
    hook = plain.query_decoder.k_proj[0].register_forward_pre_hook(
        lambda _, args: observed_keys.append(args[0].shape[1]))
    plain(**x)
    hook.remove()
    assert observed_keys == [8]  # All eight actual X/Y inputs; not four variable means.
    assert plain.history_encoder is None
    protocol = plain.protocol()
    assert protocol['encoder_mean_pooling'] is True
    assert protocol['decoder_mean_pooling'] is False
    assert protocol['decoder_association'] is False
    assert protocol['variable_pooling_stages'] == 1


@pytest.mark.parametrize('revin', [False, True])
def test_full_future_x_label_isolation_checkpoint_gradients_and_empty_memory(revin):
    a = model(memory_level='observation', decoder_association=False, use_revin=revin)
    b = model(memory_level='observation', decoder_association=False, use_revin=revin,
              attention_backend='reference', checkpoint_attention=False)
    b.load_state_dict(a.state_dict())
    x = batch()
    values = x['batch_value'].clone().requires_grad_()
    p = a(**dict(x, batch_value=values))
    q = b(**x)
    torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-5)
    p.square().sum().backward(); q.square().sum().backward()
    assert (values.grad[:, 5:8].abs() > 0).all()  # Every known future X is a decoder key.
    assert (values.grad[:, 8:] == 0).all()
    assert a.association.source.weight.grad.abs().sum() > 0  # Still trained by encoder.
    for (name, u), (_, v) in zip(a.named_parameters(), b.named_parameters()):
        if u.grad is None:
            assert v.grad is None, name
        else:
            torch.testing.assert_close(u.grad, v.grad, atol=3e-6, rtol=3e-4, msg=name)
    changed = {k: v.clone() for k, v in x.items()}
    changed['batch_value'][:, 8:] = float('nan')
    torch.testing.assert_close(a(**changed), p)
    changed['batch_pad_mask'][:, :8] = 0
    assert a(**changed).isfinite().all()


def test_launcher_changes_only_decoder_options_and_isolates_results(tmp_path):
    configs = []
    for mode in ('associated', 'observation'):
        output = tmp_path / mode
        subprocess.run(['bash', 'scripts/run_joint_graph_transformer.sh', 'records', '--device', 'cuda:3'],
            cwd=ROOT, env=dict(os.environ, PYTHON=sys.executable, DRY_RUN='1', RUN_DIR=str(output),
                DECODER_MODE=mode, TOP_K='2', BATCH_SIZE='32', INPUT_MODE='FullExo',
                NO_EXOGENOUS='0', USE_REVIN='0', MEMORY_LEVEL='variable'),
            capture_output=True, text=True, check=True)
        manifest = json.loads((output / 'manifest.json').read_text())
        assert manifest['decoder_mode'] == mode
        assert manifest['decoder_association'] is (mode == 'associated')
        assert manifest['future_exogenous'] is True and manifest['selection_top_k'] == 2
        configs.append({p.parent.name: yaml.safe_load(p.read_text()) for p in output.glob('*/config.yaml')})
    assert set(configs[0]) == {'activity', 'mimic', 'physionet', 'ushcn'}
    for dataset, original in configs[0].items():
        ablation = configs[1][dataset]
        assert original['data_config'] == ablation['data_config']
        assert original['train_config'] == ablation['train_config']
        a, b = [c['model_config']['model_params'] for c in (original, ablation)]
        assert a.pop('memory_level') == 'variable' and b.pop('memory_level') == 'observation'
        assert a.pop('decoder_association') is True and b.pop('decoder_association') is False
        assert a == b


def test_four_record_datasets_train_and_export_plain_decoder_protocol(tmp_path):
    for dataset in ('activity', 'mimic', 'physionet', 'ushcn'):
        make_data(tmp_path, dataset)
    output = tmp_path / 'run'
    run = subprocess.run([sys.executable, 'scripts/run_joint_graph_transformer.py',
        '--output', str(output), '--data-root', str(tmp_path), '--datasets',
        'activity', 'mimic', 'physionet', 'ushcn', '--decoder-mode', 'observation',
        '--epochs', '1', '--batch-size', '1', '--small-model', '--max-samples-per-split', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    logs = '\n'.join(p.read_text()[-3000:] for p in output.glob('*/run.log'))
    assert run.returncode == 0, run.stdout + run.stderr + logs
    rows = json.loads((output / 'summary.json').read_text())
    assert len(rows) == 4
    for row in rows:
        assert row['exit_code'] == 0 and np.isfinite(row['mse']) and np.isfinite(row['mae'])
        assert row['decoder_mode'] == 'observation' and row['memory_level'] == 'observation'
        protocol = json.loads((output / row['dataset'] / 'results/evaluation_protocol.json').read_text())
        assert protocol['known_future_exogenous_var_ids']
        assert protocol['forecast_inputs'] == 'Y_history_X_history_and_known_future'
        assert protocol['graph_operator']['decoder_association'] is False
        assert protocol['graph_operator']['decoder_mean_pooling'] is False
        assert protocol['graph_operator']['selection_top_k'] == 2

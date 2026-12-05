"""Selected graph math, full known-X availability, and Y-label isolation."""
import math

import pytest
import torch

from models import JointGraphTransformer
from models.STRGCN.VariableSelection import mean_variable_pool, selected_joint_plan


def model(**kwargs):
    torch.manual_seed(19)
    return JointGraphTransformer(num_vars=5, exogenous_var_indices=[0, 1, 2],
        hid_dim=8, num_heads=2, node_dim=4, dropout=0., **kwargs)


def batch():
    return dict(
        batch_value=torch.tensor([[1., 2., 3., 4., 5., 6., 7., 8., 999., 999., float('nan')]]),
        batch_timestamp=torch.tensor([[0., 1., 0., 0., 1., 3., 4., 5., 2., 3., float('nan')]]),
        batch_var_idx=torch.tensor([[0, 1, 2, 3, 3, 0, 1, 2, 3, 4, 0]]),
        batch_node_type=torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 0]]),
        batch_pred_mask=torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0]]),
        batch_pad_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]]),
    )


def test_mean_pool_counts_and_association_topk_independent_formula():
    m = model(selection_top_k=2).double()
    h = torch.randn(7, 8, dtype=torch.double, requires_grad=True)
    ids = torch.tensor([0, 2, 3, 1, 0, 3, 2])
    roles = torch.tensor([0, 0, 1, 0, 2, 1, 2])
    pooled, variables = mean_variable_pool(h, ids)
    torch.testing.assert_close(pooled, torch.stack([h[ids == v].mean(0) for v in variables]))
    c = m.association(h, ids, roles, m.variable.weight, m.exogenous_ids)
    f = m.association.feature(h)
    features = torch.stack([
        f[ids == v].mean(0) if (ids == v).any() else m.variable.weight[v]
        for v in range(5)
    ])
    x = m.association.source(m.association.norm(features))
    y = m.association.receiver(m.association.norm(features))
    scores = x[:3] @ y[3:].T / math.sqrt(8)
    torch.testing.assert_close(c.scores[:3, 3:], scores)
    for v in (3, 4):
        expected = scores[:, v-3].argsort(descending=True, stable=True)[:2]
        assert set(torch.where(c.selected[:, v])[0].tolist()) == set(expected.tolist())
    assert not c.selected[3:].any() and not c.selected[:, :3].any()
    c.scores[c.selected].square().sum().backward()
    assert h.grad.abs().sum() > 0
    assert m.association.source.weight.grad.abs().sum() > 0


def test_sparse_graph_matches_explicit_topk_time_and_variable_bias_attention():
    m = model().double().eval()
    x = batch()
    ids, tt, roles = [x[name][:, :8] for name in ('batch_var_idx', 'batch_timestamp', 'batch_node_type')]
    tt = tt.double()
    h = torch.randn(1, 8, 8, dtype=torch.double)
    c = m.association(h[0], ids[0], roles[0], m.variable.weight, m.exogenous_ids)
    layer = m.layers[0]
    assert layer.time_embedding is None and not hasattr(layer, 'time_strength')
    n = layer.norm_attention(h)
    q, k, v = [layer._heads(proj[0](n)) for proj in (layer.q_proj, layer.k_proj, layer.v_proj)]
    scores = q @ k.transpose(-1, -2) / math.sqrt(layer.head_dim)
    u = layer.adj_U(ids).reshape(1, 8, 2, -1).transpose(1, 2)
    w = layer.adj_V(ids).reshape(1, 8, 2, -1).transpose(1, 2)
    scores += layer.variable_strength[None, :, None, None] * (u @ w.transpose(-1, -2))
    pair = c.scores[ids[0]][:, ids[0]].T
    scores += layer.association_strength[None, :, None, None] * pair[None, None]
    legal = tt[0][None, :] <= tt[0][:, None]
    exo = c.exogenous[ids[0]]
    legal &= exo[:, None] | ~exo[None, :] | c.selected[ids[0]][:, ids[0]].T
    weights = scores.masked_fill(~legal[None, None], -torch.inf).softmax(-1)
    message = (weights @ v).transpose(1, 2).reshape_as(h)
    expected = h + layer.out_proj[0](message)
    expected = expected + layer.ffn(layer.norm_ffn(expected))
    plan = selected_joint_plan(tt, ids, roles, c)
    actual = layer(h, None, ids, None, torch.ones_like(ids, dtype=torch.bool), tt, roles,
                   2, sparse_plan=plan, window_state=c)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize('memory', ['variable', 'observation'])
@pytest.mark.parametrize('revin', [False, True])
def test_future_x_used_but_future_y_and_padding_are_never_inputs(memory, revin):
    m = model(memory_level=memory, use_revin=revin).eval()
    x = batch()
    values = x['batch_value'].clone().requires_grad_()
    pred = m(**dict(x, batch_value=values))
    assert pred.isfinite().all()
    pred[:, 8:10].square().sum().backward()
    # All future X occur after the first forecast, but the trajectory is known.
    assert values.grad[:, 5:8].abs().sum() > 0
    assert (values.grad[:, 8:] == 0).all()
    changed = {k: v.clone() for k, v in x.items()}
    changed['batch_value'][:, 8:] = float('nan')
    torch.testing.assert_close(m(**changed), pred)
    changed['batch_value'][:, 5:8] += torch.tensor([20., -30., 40.])
    assert not torch.allclose(m(**changed)[:, 8:10], pred[:, 8:10])
    assert m.association.source.weight.grad.abs().sum() > 0
    assert m.query_decoder.association_strength.grad.abs().sum() > 0
    assert m.protocol()['strict_node_causality'] is False


@pytest.mark.parametrize('layers', [1, 2])
@pytest.mark.parametrize('chunk', [1, 128])
def test_reference_sdpa_checkpoint_outputs_and_gradients(layers, chunk):
    a = model(n_layer=layers, receiver_chunk_size=chunk).double()
    b = model(n_layer=layers, attention_backend='reference', checkpoint_attention=False).double()
    b.load_state_dict(a.state_dict())
    x = batch()
    x = {k: v.double() if k in ('batch_value', 'batch_timestamp') else v for k, v in x.items()}
    p, q = a(**x), b(**x)
    torch.testing.assert_close(p, q, atol=1e-10, rtol=1e-8)
    p.square().sum().backward(); q.square().sum().backward()
    for (name, u), (_, v) in zip(a.named_parameters(), b.named_parameters()):
        if u.grad is None:
            assert v.grad is None, name
        else:
            assert u.grad.isfinite().all(), name
            torch.testing.assert_close(u.grad, v.grad, atol=1e-9, rtol=1e-7, msg=name)


def test_mean_decoder_matches_explicit_selected_variable_attention():
    m = model().double().eval()
    h = torch.randn(8, 8, dtype=torch.double)
    ids = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    roles = torch.tensor([0, 0, 0, 1, 2, 2, 2, 1])
    c = m.association(h, ids, roles, m.variable.weight, m.exogenous_ids)
    memory, variables = m.history_encoder(h, ids)
    torch.testing.assert_close(memory, torch.stack([h[ids == v].mean(0) for v in variables]))
    query = torch.randn(1, 2, 8, dtype=torch.double)
    target = torch.tensor([[3, 4]])
    decoder = m.query_decoder
    q = decoder._heads(decoder.q_proj[0](decoder.norm_attention(query)))
    norm = decoder.norm_history(memory[None])
    k, v = [decoder._heads(p[0](norm)) for p in (decoder.k_proj, decoder.v_proj)]
    score = q @ k.transpose(-1, -2) / math.sqrt(decoder.head_dim)
    score += decoder.association_strength[None, :, None, None] * c.scores[variables][:, target[0]].T[None, None]
    allowed = ~c.exogenous[variables][None] | c.selected[variables][:, target[0]].T
    weights = score.masked_fill(~allowed[None, None], -torch.inf).softmax(-1)
    out = query + decoder.out_proj[0]((weights @ v).transpose(1, 2).reshape_as(query))
    expected = out + decoder.ffn(decoder.norm_ffn(out))
    actual = decoder.forward_selected(query, memory[None], target, variables[None], c, 1)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)


def test_permutation_empty_sources_fewer_than_k_and_history_only():
    m = model(selection_top_k=9).eval()
    x = batch()
    p = m(**x)
    order = torch.tensor([10, 9, 4, 7, 0, 5, 8, 1, 6, 3, 2])
    torch.testing.assert_close(m(**{k: v[:, order] for k, v in x.items()}), p[:, order])
    # Empty / only Y / only X histories and no future Y requests remain finite.
    for omit in (range(8), [0, 1, 2, 5, 6, 7], [3, 4], [8, 9]):
        y = {k: v.clone() for k, v in x.items()}
        y['batch_pad_mask'][:, list(omit)] = 0
        assert m(**y).isfinite().all()
    hist = model(include_future_x=False).eval()
    before = hist(**x)
    x['batch_value'][:, 5:8] = float('nan')
    x['batch_timestamp'][:, 5:8] = float('nan')
    torch.testing.assert_close(hist(**x), before)


def test_stable_ties_missing_x_and_historical_revin_statistics():
    m = model(use_revin=True).eval()
    x = batch()
    with torch.no_grad():
        m.association.source.weight.zero_()
    ids, roles = x['batch_var_idx'][0, :5], x['batch_node_type'][0, :5]
    c = m.association(torch.randn(5, 8), ids, roles, m.variable.weight, m.exogenous_ids)
    assert torch.where(c.selected[:, 3])[0].tolist() == [0, 1]
    # X1 is absent: K=2 selects the two available X variables, not an empty ID.
    keep = ids != 1
    c = m.association(torch.randn(int(keep.sum()), 8), ids[keep], roles[keep], m.variable.weight, m.exogenous_ids)
    assert torch.where(c.selected[:, 4])[0].tolist() == [0, 2]
    captured = []
    original = m.revin.normalize
    def normalize(values, variables, observed):
        result, stats = original(values, variables, observed)
        captured.append(stats)
        return result, stats
    m.revin.normalize = normalize
    m(**x)
    x['batch_value'][:, 5:8] *= 100
    m(**x)
    for key in ('count', 'mean', 'scale'):
        torch.testing.assert_close(captured[0][key], captured[1][key])
    assert captured[0]['count'].tolist() == [[1., 1., 1., 2., 0.]]


def test_selected_model_validates_k_and_rejects_future_history_y():
    for value in (0, -1, True, 1.2):
        with pytest.raises(ValueError, match='selection_top_k'):
            model(selection_top_k=value)
    with pytest.raises(ValueError, match='time bias'):
        model(use_time_bias=True)
    x = batch()
    x['batch_timestamp'][:, 8] = .5
    with pytest.raises(ValueError, match='after all historical'):
        model()(**x)

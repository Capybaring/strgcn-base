"""Check the variable readout against explicit, independently grouped softmax."""

import pytest
import torch

from models.STRGCN.VariableHistoryEncoder import VariableHistoryEncoder


def test_grouped_attention_formula_and_gradients():
    torch.manual_seed(7)
    pool = VariableHistoryEncoder(8).double()
    h = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([2, 0, 2, 0, 0, 3, 2])
    identity = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    actual, variable_ids = pool(h, ids, identity[ids])
    assert variable_ids.tolist() == [0, 2, 3]  # Variable 1 has no usable history.
    u = pool.encode(pool.norm(h))
    logits = pool.score(torch.tanh(
        pool.score_content(u) + pool.score_variable(identity[ids])
    )).squeeze(-1)
    values = pool.value(u)
    expected = torch.stack([
        (logits[ids == c].softmax(0)[:, None] * values[ids == c]).sum(0)
        for c in variable_ids
    ])
    torch.testing.assert_close(actual, expected)
    params = (h, identity, *pool.parameters())
    a = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), params)
    for x, y in zip(a, b):
        assert torch.isfinite(x).all()
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-8)
    assert h.grad is None  # autograd.grad did not mutate leaf gradients.


@pytest.mark.parametrize("norm", [False, True])
def test_permutation_singleton_empty_and_within_variable_normalization(norm):
    torch.manual_seed(9)
    pool = VariableHistoryEncoder(8, use_norm=norm)
    h, identity = torch.randn(6, 8), torch.randn(3, 8)
    ids = torch.tensor([2, 0, 2, 0, 0, 2])
    before, variables = pool(h, ids, identity[ids])
    order = torch.tensor([5, 1, 3, 0, 4, 2])
    after, other = pool(h[order], ids[order], identity[ids[order]])
    torch.testing.assert_close(before, after)
    assert torch.equal(variables, other)
    # Repeating all observations of one variable does not give it more weight.
    repeats = torch.tensor([0, 1, 2, 3, 4, 5, 1, 3, 4])
    duplicated, _ = pool(h[repeats], ids[repeats], identity[ids[repeats]])
    torch.testing.assert_close(before, duplicated)
    singleton, _ = pool(h[:1], ids[:1], identity[ids[:1]])
    torch.testing.assert_close(singleton, pool.value(pool.encode(pool.norm(h[:1]))))
    empty, variables = pool(h[:0], ids[:0], identity[:0])
    assert empty.shape == (0, 8) and variables.shape == (0,)


def test_large_logits_remain_finite():
    pool = VariableHistoryEncoder(8)
    with torch.no_grad():
        pool.score.weight.fill_(1e5)
    h, ids = torch.randn(8, 8), torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
    tokens, _ = pool(h, ids, torch.randn_like(h))
    assert torch.isfinite(tokens).all()
    tokens.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pool.parameters())

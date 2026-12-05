"""Optimized observation execution preserves graph edges, predictions and gradients."""
import pytest
import torch

from test_selected_joint_graph import batch, model
from models.STRGCN.VariableSelection import selected_joint_plan, compact_selected_joint_plan


def adjacency(plan, n, device):
    result = torch.zeros(n, n, dtype=torch.bool, device=device)
    for group in plan:
        for receiver, degree in zip(group.receivers, group.degrees):
            result[receiver, group.sources[:int(degree)]] = True
    return result


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('k', [1, 2, 8])
def test_planner_edges_and_association_missing_variables_ties_and_duplicates(device, k):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA validation requires a GPU host')
    m = model(selection_top_k=k).to(device).double()
    for ids in ([0, 0, 1, 2, 3, 3], [0, 3, 3], [3, 4, 3], [0, 1, 2], []):
        ids = torch.tensor(ids, dtype=torch.long, device=device)
        roles = torch.where(ids < 3, 0, 1)
        h = torch.randn(len(ids), 8, dtype=torch.double, device=device, requires_grad=True)
        with torch.no_grad():
            m.association.source.weight.zero_()  # Stable tie selection too.
        a = m.association(h, ids, roles, m.variable.weight, m.exogenous_ids)
        b = m.association(h, ids, roles, m.variable.weight, m.exogenous_ids, optimized=True)
        torch.testing.assert_close(a.scores, b.scores)
        assert torch.equal(a.selected, b.selected)
        times = torch.randint(0, 4, (1, len(ids)), device=device).double()
        old = selected_joint_plan(times, ids[None], roles[None], a)
        fast = compact_selected_joint_plan(times, ids[None], roles[None], b)
        assert torch.equal(adjacency(old, len(ids), device), adjacency(fast, len(ids), device))
        assert len(fast) <= len(old)


@pytest.mark.parametrize('backend', ['sdpa', 'reference'])
@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('revin', [False, True])
def test_complete_model_matches_unoptimized_values_all_parameter_and_input_gradients(backend, checkpoint, revin):
    args = dict(memory_level='observation', decoder_association=False, attention_backend=backend,
                checkpoint_attention=checkpoint, use_revin=revin, n_layer=2)
    a = model(**args, optimize_observation=False).double()
    b = model(**args, optimize_observation=True).double()
    b.load_state_dict(a.state_dict(), strict=True)
    x = batch()
    x['batch_timestamp'] = x['batch_timestamp'].double()
    va = x['batch_value'].double().requires_grad_()
    vb = va.detach().clone().requires_grad_()
    pa = a(**dict(x, batch_value=va))
    pb = b(**dict(x, batch_value=vb))
    torch.testing.assert_close(pa, pb, atol=1e-10, rtol=1e-8)
    pa.square().sum().backward(); pb.square().sum().backward()
    torch.testing.assert_close(va.grad, vb.grad, atol=1e-9, rtol=1e-7)
    for (name, u), (_, v) in zip(a.named_parameters(), b.named_parameters()):
        if u.grad is None:
            assert v.grad is None, name
        else:
            torch.testing.assert_close(u.grad, v.grad, atol=1e-9, rtol=1e-7, msg=name)
    assert b.protocol()['optimized_observation'] is True


def test_associated_version_unchanged_and_attention_dropout_keeps_rng_assignment():
    a = model(optimize_observation=False)
    b = model(optimize_observation=True)
    assert b.optimized_observation is False
    torch.testing.assert_close(a(**batch()), b(**batch()), rtol=0, atol=0)
    for m in (a, b):
        assert m.protocol()['decoder_association'] is True
    args = dict(memory_level='observation', decoder_association=False, attention_dropout=.2)
    a = model(**args, optimize_observation=False)
    b = model(**args, optimize_observation=True)
    torch.manual_seed(64); pa = a(**batch())
    torch.manual_seed(64); pb = b(**batch())
    torch.testing.assert_close(pa, pb, atol=2e-6, rtol=2e-5)

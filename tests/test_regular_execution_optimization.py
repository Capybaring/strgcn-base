"""Execution-only optimizations preserve interpolation and all source policies."""
import copy
import pytest
import torch

from models.regular import align_regular_predictions, DAG, CrossLinear, XLinears
from datasets.RegularGridDataset import RegularGridDataset
from test_regular_baselines import packet


def legacy_align(out, ids, pred, pad, position, targets):
    result = out.new_zeros(ids.shape)
    for b in range(len(out)):
        for j, vid in enumerate(targets):
            take = pred[b].bool() & pad[b].bool() & (ids[b] == vid)
            pos = position[b, take]
            if not torch.isfinite(pos).all() or (pos < -1e-5).any() or (pos > out.shape[1]-1+1e-5).any():
                raise ValueError('Y queries outside regular forecast grid')
            pos = pos.clamp(0, out.shape[1]-1)
            left = pos.floor().long()
            right = (left+1).clamp_max(out.shape[1]-1)
            weight = (pos-left).to(out.dtype)
            result[b, take] = out[b, left, j]*(1-weight)+out[b, right, j]*weight
    return result


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_batched_alignment_matches_legacy_outputs_loss_and_gradients(dtype):
    torch.manual_seed(18)
    targets = [7, 0, 4]
    lookup = torch.full((8,), -1, dtype=torch.long)
    lookup[targets] = torch.arange(3)
    out = torch.randn(3, 9, 3, dtype=dtype, requires_grad=True)
    reference = out.detach().clone().requires_grad_()
    ids = torch.randint(0, 8, (3, 23))
    pred = torch.rand(3, 23) > .2
    pad = torch.rand(3, 23) > .1
    position = torch.rand(3, 23, dtype=torch.float64)*8
    ids[0, :5] = torch.tensor([7, 0, 4, -99, 100])
    pred[0, :5] = True
    position[0, :5] = torch.tensor([0., 8., 7.8, float('nan'), float('inf')])
    # Out-of-schema IDs are ignored, as in the original per-target selector.
    expected = legacy_align(reference, ids, pred, pad, position, targets)
    actual = align_regular_predictions(out, ids, pred, pad, position, lookup)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(out.grad, reference.grad)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -.1, 8.1])
def test_bad_selected_query_still_raises(bad):
    with pytest.raises(ValueError, match='outside regular'):
        align_regular_predictions(torch.zeros(1, 9, 1), torch.tensor([[0]]),
            torch.ones(1, 1), torch.ones(1, 1), torch.tensor([[bad]]), torch.tensor([0]))


@pytest.mark.parametrize('method', [DAG, CrossLinear, XLinears])
def test_old_checkpoint_has_identical_keys_and_loads(method):
    g = {}
    ds = RegularGridDataset(packet(), type='train', global_args=g, seq_len=6)
    m = method(g, d_model=8, d_ff=16, patch_len=2, n_heads=2, e_layers=1)
    state = m.state_dict()
    assert not any('target_columns' in key for key in state)
    m.load_state_dict(state, strict=True)
    assert m.target_columns.tolist() == [1, -1, 0]


@pytest.mark.parametrize('interpolation', ['linear', 'locf'])
@pytest.mark.parametrize('mode', ['FullExo', 'HistExo', 'NoExo'])
def test_cached_grids_equal_uncached_and_reuse_interpolation(interpolation, mode):
    kwargs = dict(type='train', seq_len=6, interpolation=interpolation,
        known_future_exogenous_var_ids='all' if mode == 'FullExo' else [],
        use_exogenous=mode != 'NoExo')
    ds = RegularGridDataset(packet(), global_args={}, **kwargs)
    plain = RegularGridDataset(copy.deepcopy(ds.packet), global_args={}, cache_grid=False, **kwargs)
    calls = []
    original = ds.interpolate
    def counted(*args):
        calls.append(1)
        return original(*args)
    ds.interpolate = counted
    first = ds.collate_fn([ds[0]])
    assert calls
    calls.clear()
    again = ds.collate_fn([ds[0]])
    assert not calls
    expected = plain.collate_fn([plain[0]])
    for key in expected:
        torch.testing.assert_close(first[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(again[key], expected[key], rtol=0, atol=0)
    # Returned batches cannot mutate the cached tensor contents.
    again['batch_backbone_regular_history'].fill_(9999)
    fresh = ds.collate_fn([ds[0]])
    torch.testing.assert_close(fresh['batch_backbone_regular_history'], expected['batch_backbone_regular_history'])
    # A changed source invalidates the content key automatically.
    ds.packet['values'][0, 0] += 10
    plain.packet['values'][0, 0] += 10
    changed = ds.collate_fn([ds[0]])
    assert calls
    for key, value in plain.collate_fn([plain[0]]).items():
        torch.testing.assert_close(changed[key], value, rtol=0, atol=0)
    ds.clear_grid_cache()
    assert not ds._grid_cache
    assert not plain._grid_cache


def test_cache_is_independent_of_batch_order_and_padding_width():
    ds = RegularGridDataset(packet(), type='train', global_args={}, seq_len=6, interpolation='linear')
    full, origin = ds[0]
    short = full[:4].clone()
    ds.collate_fn([(short, origin)])  # populate with one padding width
    cached = ds.collate_fn([(full, origin), (short, origin)])
    ds.cache_grid = False
    expected = ds.collate_fn([(full, origin), (short, origin)])
    for key in expected:
        torch.testing.assert_close(cached[key], expected[key], rtol=0, atol=0)
    ds.cache_grid = True
    reversed_batch = ds.collate_fn([(short, origin), (full, origin)])
    for key in expected:
        torch.testing.assert_close(reversed_batch[key], expected[key].flip(0), rtol=0, atol=0)

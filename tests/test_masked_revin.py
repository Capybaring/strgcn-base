"""History-only normalization math, inversion, and gradient isolation."""

import pytest
import torch

from models.STRGCN.MaskedRevIN import MaskedRevIN


def test_statistics_use_each_samples_own_valid_variable_observations():
    x = torch.tensor([[2., 10., 6., float('nan'), 99.],
                      [100., 20., 100., float('inf'), 99.]], requires_grad=True)
    ids = torch.tensor([[0, 1, 0, 1, 2], [0, 1, 0, 1, 2]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    norm = MaskedRevIN(3)
    z, stats = norm.normalize(x, ids, mask)
    torch.testing.assert_close(stats['mean'], torch.tensor([[4., 10., 0.], [100., 20., 0.]]))
    torch.testing.assert_close(stats['count'], torch.tensor([[2., 1., 0.], [2., 1., 0.]]))
    torch.testing.assert_close(stats['scale'], torch.tensor([[ (4. + 1e-5)**.5, 1., 1.],
                                                           [1e-5**.5, 1., 1.]]))
    restored = norm.denormalize(z, ids, stats)
    torch.testing.assert_close(restored[mask], x[mask])
    assert torch.isfinite(z).all() and (z[~mask] == 0).all()
    assert not stats['mean'].requires_grad and not stats['scale'].requires_grad
    z.sum().backward()
    torch.testing.assert_close(x.grad[mask], (1 / stats['scale'].gather(1, ids))[mask])
    assert (x.grad[~mask] == 0).all()
    # An absent variable is restored using neutral stats, never another variable.
    torch.testing.assert_close(norm.denormalize(torch.ones(2, 1), ids[:, -1:], stats), torch.ones(2, 1))


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
def test_empty_singleton_constant_and_large_offset_histories(dtype):
    norm = MaskedRevIN(3)
    x = torch.tensor([[10000., 10002., 7., -1.]], dtype=dtype)
    ids = torch.tensor([[0, 0, 1, 2]])
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    z, stats = norm.normalize(x, ids, mask)
    assert z.dtype == dtype and torch.isfinite(z).all()
    restored = norm.denormalize(z, ids, stats)
    torch.testing.assert_close(restored[mask], x[mask])
    empty, stats = norm.normalize(x, ids, torch.zeros_like(mask))
    assert (empty == 0).all() and (stats['mean'] == 0).all()
    assert (stats['scale'] == 1).all()


@pytest.mark.parametrize('eps', [0., -1., float('nan'), float('inf')])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError, match='eps'):
        MaskedRevIN(3, eps)

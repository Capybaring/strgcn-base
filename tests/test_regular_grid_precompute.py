"""Eager disk preprocessing, exact predictions/gradients and cache isolation."""
import copy
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from datasets.RegularGridDataset import RegularGridDataset
from models.regular import DAG, CrossLinear, XLinears
import models.regular as regular
from test_regular_baselines import packet


def dataset(directory, *, split='train', interpolation='linear', seq_len=6,
            known='all', use_exogenous=True, data=None, global_args=None):
    return RegularGridDataset(data if data is not None else packet(), type=split,
        global_args={} if global_args is None else global_args, seq_len=seq_len,
        interpolation=interpolation, known_future_exogenous_var_ids=known,
        use_exogenous=use_exogenous, grid_cache_dir=directory)


def test_eager_archive_is_reused_without_interpolating_or_changing_rng(tmp_path):
    ds = dataset(tmp_path)
    rng = torch.random.get_rng_state().clone()
    built = ds.prepare_grid_cache()
    torch.testing.assert_close(rng, torch.random.get_rng_state(), rtol=0, atol=0)
    assert built['status'] == 'built' and built['windows'] == len(ds)
    expected = ds.collate_fn([ds[0]])
    other = dataset(tmp_path, global_args={'device': 'cpu', 'random_seed': 2027})
    def forbidden(*args):
        raise AssertionError('Interpolation executed after precomputation')
    other.interpolate = forbidden
    loaded = other.prepare_grid_cache()
    assert loaded['status'] == 'loaded' and loaded['path'] == built['path']
    for key, value in other.collate_fn([other[0]]).items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


@pytest.mark.parametrize('change', ['values', 'scaler', 'grid', 'interpolation',
                                   'known', 'noexo', 'split', 'target_order'])
def test_archives_are_isolated_by_actual_inputs_and_rules(tmp_path, change):
    first = dataset(tmp_path).prepare_grid_cache()
    kwargs = {}
    data = packet()
    if change == 'values':
        data['values'][0, 0] += 1
    elif change == 'scaler':
        data['scale_min'] = torch.tensor([1., 2., 3.]).numpy()
        data['scale_range'] = torch.tensor([2., 2., 2.]).numpy()
    elif change == 'grid':
        kwargs['seq_len'] = 8
    elif change == 'interpolation':
        kwargs['interpolation'] = 'locf'
    elif change == 'known':
        kwargs['known'] = []
    elif change == 'noexo':
        kwargs['use_exogenous'] = False
    elif change == 'split':
        kwargs['split'] = 'valid'
    else:
        data['target_ids'] = [0, 2]
    second = dataset(tmp_path, data=data, **kwargs).prepare_grid_cache()
    assert second['status'] == 'built' and second['path'] != first['path']


def test_concurrent_builds_share_one_complete_archive(tmp_path):
    datasets = [dataset(tmp_path) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda ds: ds.prepare_grid_cache(), datasets))
    assert sorted(r['status'] for r in results) == ['built', 'loaded']
    assert results[0]['path'] == results[1]['path']
    assert len(list(tmp_path.glob('*.pt'))) == 1
    assert not list(tmp_path.glob('*.tmp'))
    a, b = (ds.collate_fn([ds[0]]) for ds in datasets)
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


@pytest.mark.parametrize('cls', [DAG, CrossLinear, XLinears])
def test_precomputed_alignment_matches_fallback_output_and_parameter_gradients(tmp_path, monkeypatch, cls):
    ds = dataset(tmp_path)
    ds.prepare_grid_cache()
    b = ds.collate_fn([ds[0]])
    torch.manual_seed(12)
    m = cls(ds.global_args, d_model=8, d_ff=16, patch_len=2, n_heads=2,
            e_layers=1, dropout=0.).eval()
    reference = copy.deepcopy(m)
    fallback = {k: v for k, v in b.items() if not k.endswith(('_left_index', '_right_index', '_weight', '_mask'))
                or not k.startswith('batch_backbone_regular_')}
    expected = reference(**fallback)
    def forbidden(*args):
        raise AssertionError('GPU-side interpolation geometry was recomputed')
    monkeypatch.setattr(regular, 'align_regular_predictions', forbidden)
    actual = m(**b)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for (name, p), (_, q) in zip(m.named_parameters(), reference.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, msg=name)


def test_disabled_cache_does_not_create_files(tmp_path):
    ds = dataset(tmp_path)
    ds.cache_grid = False
    assert ds.prepare_grid_cache()['status'] == 'disabled'
    assert not list(tmp_path.iterdir())


def test_archive_is_reused_in_a_fresh_process(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    ds = dataset(tmp_path)
    built = ds.prepare_grid_cache()
    root = Path(__file__).resolve().parents[1]
    child = '''
import sys
sys.path.insert(0, 'tests')
from test_regular_baselines import packet
from datasets.RegularGridDataset import RegularGridDataset
x = RegularGridDataset(packet(), type='train', global_args={'random_seed': 2027},
    seq_len=6, interpolation='linear', grid_cache_dir=sys.argv[1])
def forbidden(*args):
    raise AssertionError('A new training process recomputed interpolation')
x.interpolate = forbidden
result = x.prepare_grid_cache()
assert result['status'] == 'loaded'
assert result['path'] == sys.argv[2]
x.collate_fn([x[0]])
'''
    p = subprocess.run([sys.executable, '-c', child, str(tmp_path), built['path']],
                       cwd=root, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout+p.stderr

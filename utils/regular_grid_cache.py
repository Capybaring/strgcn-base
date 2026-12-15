"""Content fingerprints and atomic, process-safe CPU preprocessing archives."""
import hashlib
from pathlib import Path
import numpy as np
import torch

CACHE_VERSION = 2


def fingerprint(value):
    digest = hashlib.sha256()
    def add(obj):
        if isinstance(obj, torch.Tensor):
            obj = obj.detach().cpu().numpy()
        if isinstance(obj, np.ndarray):
            array = np.ascontiguousarray(obj)
            add(('array', str(array.dtype), tuple(array.shape)))
            digest.update(array.tobytes())
        elif isinstance(obj, dict):
            digest.update(b'{')
            for key in sorted(obj):
                add(key); add(obj[key])
            digest.update(b'}')
        elif isinstance(obj, (list, tuple)):
            digest.update(f'[{len(obj)}:'.encode())
            for item in obj:
                add(item)
            digest.update(b']')
        else:
            digest.update((type(obj).__name__+':'+repr(obj)+';').encode())
    add(value)
    return digest.hexdigest()


def prepare_archive(dataset, directory):
    """Called after scaling and BEFORE model construction / training.

    Independent runs with identical split content and input rules reuse a file.
    A lock plus atomic rename prevents parallel seeds observing partial files.
    No RNG is consumed and no model or optimizer state is cached.
    """
    import fcntl
    import os
    import tempfile
    import time
    start = time.perf_counter()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = fingerprint(dict(version=CACHE_VERSION, split=dataset.type,
        settings=dataset._grid_settings(), packet=dataset.packet))
    path = directory / f'{dataset.type}-{identity}.pt'
    print(f'REGULAR_GRID_CACHE preparing {dataset.type}: {len(dataset)} windows; {path}', flush=True)
    with path.with_suffix('.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            payload = torch.load(path, map_location='cpu', weights_only=True)
            if (payload.get('version') != CACHE_VERSION or payload.get('fingerprint') != identity
                    or payload.get('windows') != len(dataset)):
                raise ValueError(f'Incompatible regular-grid archive: {path}')
            dataset._grid_cache = payload['entries']
            status = 'loaded'
        else:
            dataset.clear_grid_cache()
            for i in range(len(dataset)):
                dataset.collate_fn([dataset[i]])
                if (i+1) % 1000 == 0:
                    print(f'REGULAR_GRID_CACHE {dataset.type}: {i+1}/{len(dataset)}', flush=True)
            payload = dict(version=CACHE_VERSION, fingerprint=identity,
                           windows=len(dataset), entries=dataset._grid_cache)
            with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                torch.save(payload, temp_path)
                os.replace(temp_path, path)
            finally:
                temp_path.unlink(missing_ok=True)
            status = 'built'
    result = dict(status=status, path=str(path.resolve()), windows=len(dataset),
                  seconds=time.perf_counter()-start, fingerprint=identity)
    dataset.global_args['regular_grid'].setdefault('cache_preparation', {})[dataset.type] = result
    print(f'REGULAR_GRID_CACHE {status} {dataset.type}: {result["seconds"]:.2f}s', flush=True)
    return result

"""Strict single-process reproducibility; bootstrap before importing torch.

No model operators are changed. Reproduction is scoped to identical source,
data, configuration, software and hardware. Unsupported deterministic kernels
raise rather than silently falling back to nondeterministic execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def strict_environment(seed, base=None):
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError('Strict reproducibility requires a seed in [0, 2**32)')
    env = dict(os.environ if base is None else base)
    env.update(PYTHONHASHSEED=str(seed), CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return env


def bootstrap_cli(default_config):
    """CLI only: establish hash seed/cuBLAS before imports, re-exec if needed."""
    if any(a in ('-h', '--help') for a in sys.argv[1:]):
        return None
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config_path', default=default_config)
    parser.add_argument('--strict-reproducibility', action=argparse.BooleanOptionalAction, default=None)
    args, _ = parser.parse_known_args()
    import yaml
    with open(args.config_path, encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    train = config['train_config']
    strict = train.get('strict_reproducibility', False) if args.strict_reproducibility is None else args.strict_reproducibility
    if not isinstance(strict, bool):
        raise ValueError('strict_reproducibility must be a boolean')
    if not strict:
        return None
    seed = int(train['random_seed'])
    env = strict_environment(seed)
    # Changing this variable after Python startup does not change hash randomization.
    if os.environ.get('PYTHONHASHSEED') != env['PYTHONHASHSEED']:
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    os.environ.update({k: env[k] for k in (
        'PYTHONHASHSEED', 'CUBLAS_WORKSPACE_CONFIG', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')})
    return seed


def configure(seed, strict=False):
    import random
    import numpy as np
    import torch
    if strict:
        expected = strict_environment(seed)
        if any(os.environ.get(k) != expected[k] for k in (
                'PYTHONHASHSEED', 'CUBLAS_WORKSPACE_CONFIG', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')):
            raise RuntimeError('Strict environment must be configured before Python/torch startup; use main.py CLI or strict_environment(seed) for a fresh child process')
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Do not mix the new precision API with legacy allow_tf32 setters.
        if hasattr(torch.backends.cuda.matmul, 'fp32_precision'):
            torch.backends.cuda.matmul.fp32_precision = 'ieee'
            torch.backends.cudnn.fp32_precision = 'ieee'
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def seed_worker(_worker_id):
    import random
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader_parameters(parameters, seed, stream, strict=False):
    """Separate train/valid/test streams from dropout and each other."""
    result = dict(parameters)
    if strict:
        import torch
        generator = torch.Generator().manual_seed(int(seed) + int(stream))
        result.update(generator=generator, worker_init_fn=seed_worker)
    return result


def state_dict_fingerprint(state):
    """Hash tensor VALUES, not archive bytes/path-specific serialization metadata."""
    import torch
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'Cannot fingerprint non-tensor checkpoint entry: {name}')
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def source_fingerprint(repo):
    repo = Path(repo)
    try:
        paths = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=repo).split(b'\0')
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True)
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, working_tree_dirty=None, source_sha256=None)
    digest, count = hashlib.sha256(), 0
    roots = {'models', 'trainers', 'datasets', 'data_processors', 'utils', 'config', 'scripts'}
    for raw in sorted(set(paths)):
        if not raw:
            continue
        rel = Path(os.fsdecode(raw))
        if (rel.name != 'main.py' and rel.parts[0] not in roots) or rel.suffix not in ('.py', '.yaml', '.yml', '.json', '.sh'):
            continue
        path = repo/rel
        if not path.is_file():
            continue
        digest.update(rel.as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
        count += 1
    return dict(commit=commit, working_tree_dirty=bool(status), source_sha256=digest.hexdigest(), source_files=count)


def runtime_manifest(seed, strict, device, repo):
    import numpy as np
    import torch
    cuda = torch.device(device).type == 'cuda'
    precision = (dict(api='fp32_precision', matmul=torch.backends.cuda.matmul.fp32_precision,
                      cudnn=torch.backends.cudnn.fp32_precision)
                 if hasattr(torch.backends.cuda.matmul, 'fp32_precision') else
                 dict(api='allow_tf32', matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32))
    return dict(enabled=bool(strict), seed=int(seed), device=str(device),
        python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
        numpy=np.__version__, cuda_runtime=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version() if cuda else None,
        gpu_name=torch.cuda.get_device_name(device) if cuda else None,
        gpu_capability=list(torch.cuda.get_device_capability(device)) if cuda else None,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
        precision=precision, cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        sdpa=dict(math=torch.backends.cuda.math_sdp_enabled(), flash=torch.backends.cuda.flash_sdp_enabled(),
                  memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                  cudnn=torch.backends.cuda.cudnn_sdp_enabled() if hasattr(torch.backends.cuda, 'cudnn_sdp_enabled') else None),
        environment={k: os.environ.get(k) for k in ('PYTHONHASHSEED', 'CUBLAS_WORKSPACE_CONFIG', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        loader_streams=dict(train=int(seed), validation=int(seed)+1, test=int(seed)+2) if strict else None,
        source=source_fingerprint(repo),
        scope='same source, input data, configuration, software and hardware; single-process training')

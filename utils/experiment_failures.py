"""Memory-failure policy for isolated experiment subprocesses (stdlib only)."""
import json
from pathlib import Path
import re
import sys

OOM_EXIT_CODE=86
QUEUE_MARKER='EXPERIMENT_QUEUE_RESULT '
_OOM=re.compile(r'(?:torch(?:\.cuda)?\.)?OutOfMemoryError\b|CUDA(?: error:)? out of memory|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|DefaultCPUAllocator[^\n]*(?:allocate|memory)|std::bad_alloc|(?:^|\n)MemoryError(?::|\s*$)|(?:^|\n)RuntimeError:[^\n]*out of memory',re.I)


def is_memory_error(error):
    if isinstance(error,MemoryError) or type(error).__name__ in ('OutOfMemoryError','CUDAOutOfMemoryError'):
        return True
    if isinstance(error,OSError) and error.errno==12:
        return True
    return isinstance(error,RuntimeError) and bool(_OOM.search('RuntimeError: '+str(error)))


def read_failure(code,log_path):
    if code==OOM_EXIT_CODE:return dict(kind='out_of_memory',oom=True)
    if code in (-2,130):return dict(kind='interrupted',oom=False)
    if code in (2,-9,137,-15,143):return dict(kind='error',oom=False)
    text=''
    try:
        with Path(log_path).open('rb') as stream:
            stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-1048576))
            text=stream.read().decode('utf-8',errors='replace')
    except (OSError,TypeError):pass
    # A nested queue's final footer is authoritative. In particular a mixed
    # OOM + configuration failure must not be mistaken for an OOM-only queue.
    footer=None
    for line in reversed(text.splitlines()):
        if line.startswith(QUEUE_MARKER):
            try:footer=json.loads(line[len(QUEUE_MARKER):]);break
            except (ValueError,TypeError):continue
    if footer is not None:
        if footer.get('failed_non_oom',0):return dict(kind='error',oom=False)
        if footer.get('oom_runs',0):return dict(kind='out_of_memory',oom=True)
        if code:return dict(kind='interrupted' if code in (-2,130) else 'error',oom=False)
        return dict(kind=None,oom=False)
    errors=re.findall(r'(?m)^\s*(?:\[rank\d+\]:\s*)?((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception)(?::[^\n]*)?)$',text)
    diagnostic=errors[-1] if errors else text
    allowed=not errors or diagnostic.split(':',1)[0].rsplit('.',1)[-1] in ('OutOfMemoryError','CUDAOutOfMemoryError','MemoryError','_ArrayMemoryError','RuntimeError','AcceleratorError','OSError')
    if code and allowed and _OOM.search(diagnostic):
        return dict(kind='out_of_memory',oom=True)
    return dict(kind=('interrupted' if code in (-2,130) else 'error') if code else None,oom=False)


def annotate_run(row,log_path):
    info=read_failure(row.get('exit_code',0),log_path)
    row.update(log_path=str(log_path),failure_kind=info['kind'],oom=info['oom'])
    row.setdefault('status',row.get('state','complete' if not row.get('exit_code') else 'failed'))
    if info['oom']:
        row['status']='oom'
        if 'state' in row:row['state']='oom'
        for metric in ('mse','mae','rmse'):
            if metric in row:row[metric]=None
        context={k:row[k] for k in ('model','backbone','dataset','seed','input_mode','stage','exit_code','log_path') if k in row}
        print('EXPERIMENT_OOM '+json.dumps(context)+': skipped; continuing the queue',flush=True)
    elif info['kind']:
        row['status']='interrupted' if info['kind']=='interrupted' else 'failed'
    return row


def _failed(row):
    return bool(row.get('oom')) or bool(row.get('exit_code')) or row.get('status') in ('oom','failed','missing','interrupted')


def queue_exit_code(rows,additional=()):
    """OOM-only incomplete queues exit 0 so outer shell/seed queues continue.

    Individual runs keep their real nonzero exit codes. Ordinary errors remain
    nonzero, and no missing result is promoted to a successful experiment.
    """
    rows=list(rows);all_rows=rows+list(additional)
    failed=[r for r in all_rows if _failed(r)]
    ordinary=[r for r in failed if not (r.get('oom') or r.get('exit_code')==OOM_EXIT_CODE)]
    code=130 if any(r.get('exit_code') in (-2,130) or r.get('status')=='interrupted' for r in ordinary) else int(bool(ordinary))
    print(QUEUE_MARKER+json.dumps(dict(returncode=code,oom_runs=sum(bool(r.get('oom') or r.get('exit_code')==OOM_EXIT_CODE) for r in rows),
        failed_non_oom=len(ordinary),complete=not failed)),flush=True)
    return code

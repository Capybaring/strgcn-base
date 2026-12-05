"""Restored MLP/R preset, exact old initialization, and NoExo input isolation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
import yaml

from models import JointGraphTransformer
from test_selected_joint_graph import batch
from test_tpatch_records import make_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('future_x', [False, True])
def test_restored_preset_matches_22a8149_weights_predictions_and_gradients(future_x):
    source = subprocess.check_output(['git', 'show', '22a8149:models/STRGCN/JointGraphTransformer.py'],
                                     cwd=ROOT, text=True)
    reference = types.ModuleType('models.STRGCN._reference_mlp_r_22a8149')
    exec(compile(source, '<JointGraphTransformer@22a8149>', 'exec'), reference.__dict__)
    args = dict(num_vars=5, exogenous_var_indices=[0, 1, 2], hid_dim=8, node_dim=4, num_heads=2,
                dropout=0., memory_level='observation', decoder_association=False,
                optimize_observation=True, use_variable_bias=True, include_future_x=future_x)
    torch.manual_seed(18); old = reference.JointGraphTransformer(**args).double()
    torch.manual_seed(18); new = JointGraphTransformer(**args, association_encoder='mlp_mean').double()
    assert old.state_dict().keys() == new.state_dict().keys()
    for key in old.state_dict():
        torch.testing.assert_close(old.state_dict()[key], new.state_dict()[key], rtol=0, atol=0)
    x = batch(); x['batch_timestamp'] = x['batch_timestamp'].double()
    a = x['batch_value'].double().requires_grad_()
    b = a.detach().clone().requires_grad_()
    p, q = old(**dict(x, batch_value=a)), new(**dict(x, batch_value=b))
    torch.testing.assert_close(p, q, atol=1e-11, rtol=1e-9)
    p.square().sum().backward(); q.square().sum().backward()
    torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-8)
    for (name, u), (_, v) in zip(old.named_parameters(), new.named_parameters()):
        if u.grad is None:
            assert v.grad is None, name
        else:
            torch.testing.assert_close(u.grad, v.grad, atol=1e-10, rtol=1e-8, msg=name)


@pytest.mark.parametrize('mode', ['compare', 'NoExo'])
def test_launcher_retains_r_and_fast_mlp_and_removes_all_x_only_in_noexo(tmp_path, mode):
    output = tmp_path/'plan'
    run = subprocess.run(['bash', 'scripts/run_mlp_r_graph.sh', 'records', '--device', 'cuda:2'],
        cwd=ROOT, env=dict(os.environ, INPUT_MODE=mode, PYTHON=sys.executable, RUN_DIR=str(output), DRY_RUN='1',
                          BATCH_SIZE='32', TOP_K='2', USE_REVIN='0'), capture_output=True, text=True)
    assert run.returncode == 0, run.stdout+run.stderr
    manifest=json.loads((output/'manifest.json').read_text())
    modes=['FullExo','NoExo'] if mode=='compare' else ['NoExo']
    assert [r['input_mode'] for r in manifest['run_order']] == [m for m in modes for _ in range(4)]
    configs=list(output.glob('**/config.yaml'))
    assert len(configs)==4*len(modes)
    for path in configs:
        c=yaml.safe_load(path.read_text());p=c['model_config']['model_params'];d=c['data_config']['dataset_params']
        assert p['association_encoder']=='mlp_mean' and p['use_variable_bias'] is True
        assert p['memory_level']=='observation' and p['decoder_association'] is False
        assert p['optimize_observation'] is True and p['use_time_bias'] is False
        assert p['selection_top_k']==2
        noexo= mode=='NoExo' or path.parent.parent.name=='NoExo'
        assert d['use_exogenous'] is not noexo
        assert d['known_future_exogenous_var_ids']==([] if noexo else 'all')
        assert p['include_future_x'] is not noexo


def test_noexo_four_datasets_train_and_export_y_only_protocol(tmp_path):
    for ds in ('activity','mimic','physionet','ushcn'):
        make_data(tmp_path,ds)
    output=tmp_path/'run'
    run=subprocess.run([sys.executable,'scripts/run_joint_graph_transformer.py','--output',str(output),
        '--data-root',str(tmp_path),'--datasets','activity','mimic','physionet','ushcn',
        '--association-encoder','mlp_mean','--decoder-mode','observation','--input-mode','NoExo',
        '--epochs','1','--batch-size','1','--small-model','--max-samples-per-split','1'],
        cwd=ROOT,capture_output=True,text=True,timeout=180)
    logs='\n'.join(p.read_text()[-2000:] for p in output.glob('*/run.log'))
    assert run.returncode==0,run.stdout+run.stderr+logs
    rows=json.loads((output/'summary.json').read_text())
    assert len(rows)==4
    for r in rows:
        assert r['exit_code']==0 and np.isfinite(r['mse']) and np.isfinite(r['mae'])
        folder=output/r['dataset']/'results'
        p=json.loads((folder/'evaluation_protocol.json').read_text())
        assert p['forecast_inputs']=='Y_history_only' and p['known_future_exogenous_var_ids']==[]
        assert p['use_exogenous'] is False
        assert p['graph_operator']['association_encoder']=='mlp_mean'
        assert p['graph_operator']['use_variable_bias'] is True
        assert p['graph_operator']['optimized_observation'] is True
        # Export contains neither historical nor future X as valid input rows.
        ids=np.load(folder/'test_var_idx.npy')
        assert not np.isin(ids,p['exogenous_var_ids']).any()

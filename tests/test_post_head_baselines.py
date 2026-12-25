import json
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch import nn

from models.exogenous.post_head import PostHeadExogenousForecast
from models.regular import DAG
from scripts.run_post_head_baselines import build_config
from scripts.run_shared_query_backbones import main


class FixedNativeForecast(nn.Module):
    def forward(self, batch_pred_mask, **batch):
        return batch_pred_mask.float().unsqueeze(-1)


def test_post_head_attention_reads_only_available_future_observations():
    model = PostHeadExogenousForecast(FixedNativeForecast(), attention_dim=1, seed=2024,
                                      chunk_size=1, score_budget=8, static_var_indices=[2])
    with torch.no_grad():
        model.query.weight.zero_()  # Valid observations receive equal weight.
        model.key.weight.fill_(1)
        model.value.weight.fill_(1)
        model.correction.weight.fill_(1)
    values = torch.tensor([[4., float('nan'), 8., 100., 500., float('nan')],
                           [float('nan'), float('nan'), 7., 20., 30., 40.]], requires_grad=True)
    batch = dict(
        batch_value=values,
        batch_timestamp=torch.tensor([[.1, .3, .3, .4, .1, .0], [.1, .3, .7, .8, .9, .9]]),
        batch_var_idx=torch.tensor([[2, 1, 0, 0, 2, 9], [1, 1, 0, 0, 0, 0]]),
        batch_node_type=torch.tensor([[0, 3, 2, 2, 2, 0], [3, 3, 2, 2, 2, 0]]),
        batch_pred_mask=torch.tensor([[0, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]),
        batch_pad_mask=torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]]),
    )

    result = model(**batch).squeeze(-1)

    # Equality is allowed. History, the static copy, later observations,
    # padding and Y labels contribute nothing. The second record reads no X.
    torch.testing.assert_close(result, torch.tensor([[0., 9., 0., 0., 0., 0.],
                                                     [1., 1., 0., 0., 0., 0.]]))
    result.sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([[0., 0., 1., 0., 0., 0.],
                                                          [0., 0., 0., 0., 0., 0.]]))


def test_only_dag_uses_its_native_full_exogenous_forecast(tmp_path):
    args = SimpleNamespace(data_root=tmp_path, dist_data=Path('DIST.npz'), ghl_data=Path('GHL.npz'),
                           max_samples_per_split=None, small_model=True, batch_size=2, device='cpu',
                           epochs=1, chunk_size=32, score_budget=8192, seq_len=4, grid_cache_dir=tmp_path)
    model_config = build_config(args, 'DAG', 'mimic', 2024)['model_config']
    assert 'post_head_exogenous' not in model_config
    for method in ('CrossLinear', 'XLinears', 'tpatchgnn', 'hipatch', 'mtan'):
        config = build_config(args, method, 'mimic', 2024)['model_config']
        assert 'post_head_exogenous' in config

    grid = dict(target_ids=[0], exogenous_ids=[1], seq_len=4, pred_len=3)
    native = DAG(dict(regular_grid=grid), **model_config['model_params']).eval()
    history = torch.tensor([[[1., .2], [2., .1], [3., .8], [4., .9]]])
    future_x = torch.tensor([[[1.], [2.], [3.]]], requires_grad=True)
    batch = dict(batch_value=torch.zeros(1, 1), batch_var_idx=torch.tensor([[0]]),
                 batch_pred_mask=torch.ones(1, 1, dtype=torch.bool),
                 batch_pad_mask=torch.ones(1, 1, dtype=torch.bool),
                 batch_backbone_regular_history=history, batch_backbone_regular_future=future_x,
                 batch_backbone_regular_position=torch.tensor([[.5]]))
    prediction = native(**batch)
    grid_prediction, auxiliary = native.core(history, future_x)
    torch.testing.assert_close(prediction, grid_prediction[:, :2].mean(1, keepdim=True))
    torch.testing.assert_close(native.auxiliary_loss(), auxiliary)
    prediction.sum().backward()
    assert future_x.grad.abs().sum() > 0


def test_cli_windows_reach_all_baseline_configs_and_reports(tmp_path):
    output = tmp_path/'plan'
    args = ['--dist-window', '600', '600', '--ghl-window', '600', '900',
            '--seeds', '2024', '--plan-only', '--output', str(output)]
    assert main(args, post_head=True, config_builder=build_config) == 0

    manifest = json.loads((output/'manifest.json').read_text())
    tasks = dict(physionet=[24, 24], mimic=[24, 24], dist=[600, 600], ghl=[600, 900])
    assert manifest['tasks'] == tasks
    assert manifest['total_runs'] == 24
    rows = json.loads((output/'summary_mean_std.json').read_text())
    assert len(rows) == 24
    for row in rows:
        dataset, model = row['dataset'], row['model']
        assert [row['history'], row['forecast']] == tasks[dataset]
        config = yaml.safe_load((output/'seed_2024'/dataset/model/'config.yaml').read_text())
        processor = config['data_config']['data_processor_params']
        if dataset in ('dist', 'ghl'):
            assert [processor['history_len'], processor['forecast_len']] == tasks[dataset]
        if dataset == 'mimic':
            assert [processor['history_hours'], processor['forecast_hours']] == tasks[dataset]

import torch
from torch import nn

from models.exogenous.post_head import PostHeadExogenousForecast
from models.regular import DAG


class FixedNativeForecast(nn.Module):
    def forward(self, batch_pred_mask, **batch):
        return batch_pred_mask.float().unsqueeze(-1)


def test_post_head_attention_masks_and_preserves_unmatched_native_prediction():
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

    # Equality is allowed. The static copy, later observations, padding and Y
    # labels contribute nothing. The second record has no eligible sources.
    torch.testing.assert_close(result, torch.tensor([[0., 7., 0., 0., 0., 0.],
                                                     [1., 1., 0., 0., 0., 0.]]))
    result.sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([[.5, 0., .5, 0., 0., 0.],
                                                          [0., 0., 0., 0., 0., 0.]]))


def test_native_dag_uses_observed_future_x_only_for_training_auxiliary_loss():
    grid = dict(target_ids=[0], exogenous_ids=[1], seq_len=4, pred_len=3)
    native = DAG(dict(regular_grid=grid), d_model=8, d_ff=16, patch_len=2,
                 n_heads=2, e_layers=1, dropout=0., dag_history_only=True).train()
    history = torch.tensor([[[1., .2], [2., .1], [3., .8], [4., .9]]])
    future_x = torch.tensor([[[10.], [11.], [12.]]])
    before, before_loss = native._dag_history_forecast(history, future_x)
    after, after_loss = native._dag_history_forecast(history, future_x+10.)
    torch.testing.assert_close(before, after, atol=0., rtol=0.)
    torch.testing.assert_close(after_loss-before_loss, torch.tensor(10.*native.core.beta))

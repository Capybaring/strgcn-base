"""Official regular-grid cores with an explicit irregular-data boundary adapter."""
from types import SimpleNamespace
import torch
from torch import nn
from baseline.dag_irregular.vendor.dag_model import DAGModel
from baseline.crosslinear_irregular.vendor.model import Model as CrossLinearCore
from .vendor.xlinear import Model as XLinearCore


def align_regular_predictions(out, var_idx, pred_mask, pad_mask, position, columns):
    """Same linear interpolation at original Y times, without B-by-Y loops.

    Ignore non-target/padded positions (which may contain NaNs) exactly as the
    original per-variable selector did. One bounds check replaces thousands of
    data-dependent CUDA scalar checks. Target order need not match variable IDs.
    """
    ids = var_idx.long()
    in_range = (ids >= 0) & (ids < len(columns))
    target = columns[ids.clamp(0, len(columns)-1)]
    selected = pred_mask.bool() & pad_mask.bool() & in_range & (target >= 0)
    pos = torch.where(selected, position, 0.)
    length = out.shape[1]
    invalid = ~torch.isfinite(pos) | (pos < -1e-5) | (pos > length-1+1e-5)
    if invalid.any():
        raise ValueError('Y queries outside regular forecast grid')
    pos = pos.clamp(0, length-1)
    left = pos.floor().long()
    right = (left+1).clamp_max(length-1)
    weight = (pos-left).to(out.dtype)
    target = target.clamp_min(0)
    flat = out.reshape(out.shape[0], -1)
    lo = flat.gather(1, left*out.shape[2]+target)
    hi = flat.gather(1, right*out.shape[2]+target)
    return torch.where(selected, lo*(1-weight)+hi*weight, 0.)


class RegularForecast(nn.Module):
    def __init__(self, global_args, method, d_model=64, d_ff=128, patch_len=16,
                 n_heads=4, e_layers=2, dropout=.1, future_fusion=True,
                 dag_history_only=False):
        super().__init__()
        g = global_args['regular_grid']
        self.targets, self.exo = g['target_ids'], g['exogenous_ids']
        self.length = g['pred_len']
        self.method = method
        self.dag_history_only = dag_history_only
        if patch_len is None:
            patch_len = min(16, max(1, g['seq_len']//2))
        n, x = len(self.targets), len(self.exo)
        # Derived metadata only: old model checkpoints remain loadable unchanged.
        columns = torch.full((max(self.targets+self.exo)+1,), -1, dtype=torch.long)
        columns[self.targets] = torch.arange(n)
        self.register_buffer('target_columns', columns, persistent=False)
        if min(d_model, d_ff, patch_len, n_heads, e_layers) < 1:
            raise ValueError('Model dimensions must be positive')
        if not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0,1)')
        self.additional_loss = None
        config = dict(seq_len=g['seq_len'], pred_len=self.length, d_model=d_model, d_ff=d_ff,
                      patch_len=patch_len, features='MS', task_name='long_term_forecast')
        if method == 'DAG':
            if patch_len > g['seq_len'] or d_model % n_heads:
                raise ValueError('DAG requires patch_len <= seq_len and d_model divisible by n_heads')
            self.core = DAGModel(SimpleNamespace(**config, stride=max(1,patch_len//2),
                series_dim=n, enc_in=n+max(1,x), use_c=True, use_t=True,
                use_c_exog=bool(x), use_t_exog=bool(x), infer_use_future=True,
                criterion=nn.L1Loss(), n_heads=n_heads, e_layers=e_layers, dropout=dropout,
                factor=1, activation='gelu', alpha=.2, beta=.1))
        else:
            # Official MS models use the LAST input channel as their sole target.
            # A separate head/core per Y preserves that contract for multivariate Y.
            core = CrossLinearCore if method == 'CrossLinear' else XLinearCore
            cfg = SimpleNamespace(**config, enc_in=n+x, dec_in=n+x, alpha=1., beta=1.,
                t_ff=d_ff, c_ff=d_ff, usenorm=True, embed_dropout=dropout,
                head_dropout=dropout, t_dropout=dropout, c_dropout=dropout)
            self.core = nn.ModuleList([core(cfg) for _ in self.targets])
        self.future_fusion = (nn.Sequential(nn.Linear(n+x,d_ff),nn.ReLU(),nn.Linear(d_ff,n))
                              if method != 'DAG' and x and future_fusion else None)
        global_args['regular_grid'].update(model=method, future_fusion=bool(self.future_fusion),
            future_extension='native TC/CC' if method == 'DAG' else 'external pointwise MLP' if self.future_fusion else 'history only')
        if method == 'DAG' and dag_history_only:
            global_args['regular_grid']['future_extension'] = 'native TC forecasts X for CC; observed future X used as TC supervision during training'

    def _dag_history_forecast(self, history, future):
        dag = self.core
        temporal, predicted_x, temporal_loss = dag.temporal_encoder(
            history, future if self.training else None, dag.use_t_exog)
        covariance, covariance_loss = dag.cov_encoder(history, predicted_x, dag.use_c_exog)
        prediction = dag.alpha*temporal + (1-dag.alpha)*covariance
        auxiliary = dag.beta*(temporal_loss + covariance_loss) if self.training else 0.
        return prediction, auxiliary

    def forward(self, batch_value, batch_var_idx, batch_pred_mask, batch_pad_mask,
                batch_backbone_regular_history, batch_backbone_regular_future,
                batch_backbone_regular_position,
                batch_backbone_regular_left_index=None, batch_backbone_regular_right_index=None,
                batch_backbone_regular_weight=None, batch_backbone_regular_mask=None, **unused):
        h, f = batch_backbone_regular_history, batch_backbone_regular_future
        n = len(self.targets)
        if self.method == 'DAG':
            if not self.exo:
                h = torch.cat([h, h.new_zeros(*h.shape[:2],1)], -1)
                f = f.new_zeros(*f.shape[:2],1)
            forecast = self._dag_history_forecast if self.dag_history_only else self.core
            out, self.additional_loss = forecast(h, f)
        else:
            outputs = []
            for j, core in enumerate(self.core):
                order = [k for k in range(h.shape[-1]) if k != j]+[j]
                data = h[..., order]
                outputs.append(core(data,None,None,None) if self.method == 'CrossLinear' else core(data))
            out = torch.cat(outputs, -1)
            if self.future_fusion is not None:
                out = self.future_fusion(torch.cat([out,f], -1))
        if all(v is not None for v in (batch_backbone_regular_left_index,
                batch_backbone_regular_right_index, batch_backbone_regular_weight,
                batch_backbone_regular_mask)):
            # Geometry was validated on CPU before training; only predictions
            # change, so reuse precomputed gather indices and linear weights.
            flat = out.reshape(out.shape[0], -1)
            lo = flat.gather(1, batch_backbone_regular_left_index)
            hi = flat.gather(1, batch_backbone_regular_right_index)
            w = batch_backbone_regular_weight.to(out.dtype)
            selected = (batch_backbone_regular_mask & batch_pred_mask.bool()
                        & batch_pad_mask.bool())
            return torch.where(selected, lo*(1-w)+hi*w, 0.).unsqueeze(-1)
        return align_regular_predictions(out, batch_var_idx, batch_pred_mask,
            batch_pad_mask, batch_backbone_regular_position, self.target_columns).unsqueeze(-1)

    def auxiliary_loss(self):
        return self.additional_loss if self.additional_loss is not None else 0.


class DAG(RegularForecast):
    def __init__(self, global_args, **kwargs):
        super().__init__(global_args, 'DAG', **kwargs)


class CrossLinear(RegularForecast):
    def __init__(self, global_args, **kwargs):
        super().__init__(global_args, 'CrossLinear', **kwargs)


class XLinears(RegularForecast):
    def __init__(self, global_args, **kwargs):
        super().__init__(global_args, 'XLinears', **kwargs)

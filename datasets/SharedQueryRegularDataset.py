"""Train-fitted regular input grids with original, unmodified Y query labels."""
import math
import numpy as np
from .RegularGridDataset import RegularGridDataset


def fit_history_grid(packet):
    """Mean count over nonempty training sample/dynamic-variable pairs only."""
    dynamic=[i for i in range(len(packet['names'])) if i not in packet.get('baseline_ids',[])]
    total=pairs=0
    record=packet.get('kind')=='tpatch_records'
    for window in packet['windows']:
        if record:
            r,a,h,_,_=window
            counts=packet['records'][r][3][a:h][:,dynamic].sum(0)
        else:
            a,h,_,_=window
            counts=packet['mask'][a:h][:,dynamic].sum(0)
        total+=int(counts.sum());pairs+=int(np.count_nonzero(counts))
    mean=total/pairs if pairs else 0.
    return dict(mean_history_count_nonempty=mean,nonempty_pairs=pairs,total_observations=total,
        fitted_split='train',static_variables_excluded=True,seq_len=max(2,math.floor(mean+.5)))


class SharedQueryRegularDataset(RegularGridDataset):
    def __init__(self,data,type,global_args,seq_len=None,**kwargs):
        if type=='train':
            packet=data.get('train_data',data)
            fitted=fit_history_grid(packet)
            if seq_len is not None:
                if isinstance(seq_len,bool) or not isinstance(seq_len,int) or seq_len<2:
                    raise ValueError('seq_len must be an integer >= 2')
                fitted.update(seq_len=seq_len,override=True)
            global_args['shared_regular_grid_fit']=fitted
        elif 'shared_regular_grid_fit' not in global_args:
            raise ValueError('Construct training dataset first; never fit the grid on validation/test')
        fitted=global_args['shared_regular_grid_fit']
        super().__init__(data,type=type,global_args=global_args,seq_len=fitted['seq_len'],**kwargs)
        global_args['regular_grid'].update(grid_fit=dict(fitted),
            output_alignment='shared query decoder directly predicts at original observed Y timestamps',
            prediction_interpolation='none',metric_alignment='original Y labels and masks; no prediction interpolation')

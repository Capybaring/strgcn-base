
from .STRGCN.STRGCN import STRGCN
from .STRGCN.ExEn import ExEn
from .STRGCN.STRGCNDirect import STRGCNDirect
from .STRGCN.ExEnAligned import ExEnAligned
from .STRGCN.ExEnGraphTransformer import ExEnGraphTransformer
from .STRGCN.JointGraphTransformer import JointGraphTransformer
from .STRGCN.DecayMPGNN import DecayMPGNN
from .STRGCN.CausalGraphMPGNN import CausalGraphMPGNN
from .STRGCN.TripleMPGNN import TripleMPGNN
from .STRGCN.TTCNMPGNN import TTCNMPGNN
from .STRGCN.TemporalAttentionMPGNN import TemporalAttentionMPGNN
from .STRGCN.TemporalTripleMPGNN import TemporalTripleMPGNN
from .STRGCN.TemporalJointMPGNN import TemporalJointMPGNN


def __getattr__(name):
    if name in ('DAG', 'CrossLinear', 'XLinears'):
        from . import regular
        return getattr(regular, name)
    if name in ('GraFITiQueryFusion', 'CRUQueryFusion', 'LatentODEQueryFusion'):
        from .exogenous import irregular_adapters
        return getattr(irregular_adapters, name)
    if name == 'RegularBackboneQueryForecast':
        from .regular.shared_query import RegularBackboneQueryForecast
        return RegularBackboneQueryForecast
    if name == 'BackboneQueryForecast':
        from .exogenous.shared_query import BackboneQueryForecast
        return BackboneQueryForecast
    if name == 'MTANQueryFusion':
        from .exogenous.mtan_adapter import MTANQueryFusion
        return MTANQueryFusion
    if name in ('TPatchQueryFusion', 'HiPatchQueryFusion'):
        from .exogenous import adapter
        return getattr(adapter, name)
    if name in ('TPatchGNNFusion', 'HiPatchFusion'):
        from baseline.patch_fusion import adapter
        return getattr(adapter, name)
    if name == 'STRGCNCLS':
        from .STRGCNCLS.STRGCNCLS import STRGCNCLS
        return STRGCNCLS
    # ExEn and non-aggregating STRGCN do not need GP dependencies.
    if name == 'GaussianBasedGraphAggregationMaskGenerator':
        from .STRGCN.GP_graph_aggr import GaussianBasedGraphAggregationMaskGenerator
        return GaussianBasedGraphAggregationMaskGenerator
    raise AttributeError(name)

__all__ = [
    "DAG", "CrossLinear", "XLinears",
    "TPatchGNNFusion",
    "HiPatchFusion",
    "STRGCN",
    "ExEn",
    "STRGCNDirect",
    "ExEnAligned",
    "ExEnGraphTransformer",
    "JointGraphTransformer",
    "DecayMPGNN",
    "CausalGraphMPGNN",
    "TripleMPGNN",
    "TTCNMPGNN",
    "TemporalAttentionMPGNN",
    "TemporalTripleMPGNN",
    "TemporalJointMPGNN",
    "STRGCNCLS",
    "GaussianBasedGraphAggregationMaskGenerator"
]

"""Native X+Y historical inputs with the same Y-only task as plugin runs."""

from .MTANQueryDataset import MTANQueryDataset
from .QueryFusionDataset import QueryFusionDataset


class AllVariableForecastMixin:
    def __init__(self, data, type, global_args, **kwargs):
        packet = data.get(f"{type}_data", data)
        # Reuse plugin roles, exclusions, static handling and Y query locations.
        # Only the historical encoder's X visibility changes. Keep source packets
        # untouched and don't promote X into supervised future query nodes.
        endogenous_ids = list(packet["target_ids"])
        packet = dict(
            packet,
            evaluation_target_ids=endogenous_ids,
            training_target_ids=endogenous_ids,
            role_exogenous_ids=list(packet["exogenous_ids"]),
        )
        kwargs.update(
            backbone_history="yx", known_future_exogenous_var_ids=[], use_exogenous=True
        )
        super().__init__(packet, type=type, global_args=global_args, **kwargs)
        global_args["original_baseline_protocol"] = {
            "input": "task Y and X histories; no future values",
            "protocol_version": "original_endogenous_supervision_v2",
            "input_variable_ids": list(self.backbone_ids),
            "training_target_ids": endogenous_ids,
            "prediction_head_ids": list(self.backbone_ids),
            "evaluation_target_ids": endogenous_ids,
            "role_exogenous_ids": packet["role_exogenous_ids"],
            "supervision": "endogenous variable-macro forecast MSE; native regularizers unchanged",
            "fusion": "none",
            "static_handling": "same task baseline conditions as plugin; no future copies",
            "windows": "same record splits and Y-eligible windows as plugin comparisons",
        }


class AllVariablePatchDataset(AllVariableForecastMixin, QueryFusionDataset):
    pass


class AllVariableMTANDataset(AllVariableForecastMixin, MTANQueryDataset):
    pass

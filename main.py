import json
import os
import sys
import random
from utils.reproducibility import bootstrap_cli, configure, loader_parameters, runtime_manifest

# Hash randomization and cuBLAS must be configured before the training process
# imports torch. The MIMIC runner normally supplies this environment already.
_bootstrap_seed = bootstrap_cli('./config/new_arch/STRGCN/FINALCONF/STRGCN_Physionet2012.yaml') if __name__ == '__main__' else None
import yaml
import argparse
import numpy as np
import torch
if _bootstrap_seed is not None:
    configure(_bootstrap_seed, strict=True)
import trainers
import models
import datasets
import data_processors
import warnings
from utils import scaler
from utils.json_serializable import json_serializable
from utils.balanced_batch_sampler import BalancedBatchSampler
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

def setup_distributed():
    try:  # try nccl else gloo
        dist.init_process_group("nccl")
    except:
        dist.init_process_group("gloo")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def cleanup_distributed():
    dist.destroy_process_group()


def set_seed(seed: int, strict=False) -> None:
    configure(seed, strict=strict)


def select_cuda_device(device, distributed=False):
    """Bind CUDA's current device as well as later tensor/model placements."""
    selected = torch.device(device)
    if selected.type == 'cuda' and not distributed:
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)


def load_config(data_path):
    with open(data_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    rank = int(os.environ["LOCAL_RANK"]) if args.distributed else 0
    world_size = int(os.environ["WORLD_SIZE"]) if args.distributed else 1
    result_save_dir_path = args.result_save_dir_path
    model_save_dir_path = args.model_save_dir_path
    if not os.path.exists(result_save_dir_path):
        os.makedirs(result_save_dir_path)
    if not os.path.exists(model_save_dir_path):
        os.makedirs(model_save_dir_path)

    config_all = load_config(args.config_path)

    global_args = config_all.get("global_config", {})
    train_config = config_all["train_config"]
    model_config = config_all["model_config"]
    data_config = config_all["data_config"]
    override = getattr(args, 'strict_reproducibility', None)
    strict = train_config.get('strict_reproducibility', False) if override is None else override
    if not isinstance(strict, bool):
        raise ValueError('strict_reproducibility must be a boolean')
    if strict and args.distributed:
        raise ValueError('Strict reproducibility currently supports single-process training only')
    train_config['strict_reproducibility'] = strict
    if model_config['model_name'] in ('JointGraphTransformer', 'DecayMPGNN', 'CausalGraphMPGNN', 'TripleMPGNN', 'TTCNMPGNN', 'TemporalAttentionMPGNN', 'TemporalTripleMPGNN', 'TemporalJointMPGNN', 'BackboneQueryForecast', 'RegularBackboneQueryForecast') and not model_config['model_params'].get('include_future_x', True):
        # History-only/legacy ablations must not expose real future covariates.
        data_config['dataset_params'] = dict(
            data_config.get('dataset_params', {}), known_future_exogenous_var_ids=[])
    profile_steps = getattr(args, 'profile_steps', 0)
    if profile_steps < 0:
        raise ValueError('--profile-steps must be nonnegative')
    if profile_steps:
        if train_config['trainer_name'] != 'TPatchForecastTrainer':
            raise ValueError('--profile-steps requires TPatchForecastTrainer')
        train_config['trainer_params']['profile_steps'] = profile_steps
    stage_overrides = {'n_layer': getattr(args, 'time_layers', None),
                       'n_variable_layer': getattr(args, 'variable_layers', None),
                       'n_cross_layer': getattr(args, 'cross_layers', None)}
    within = getattr(args, 'within_variables', None)
    if any(value is not None for value in stage_overrides.values()) or within is not None:
        if model_config['model_name'] != 'ExEnGraphTransformer':
            raise ValueError('Graph stage overrides require ExEnGraphTransformer')
        model_config['model_params'].update({k: v for k, v in stage_overrides.items() if v is not None})
        if within is not None:
            model_config['model_params'].update(within_exogenous=within in ('both', 'exogenous'),
                                                within_endogenous=within in ('both', 'endogenous'))
    if getattr(args, 'rolling_window_size', None) is not None:
        if model_config['model_name'] != 'ExEnGraphTransformer':
            raise ValueError('--rolling-window-size requires ExEnGraphTransformer')
        width = args.rolling_window_size
        if not np.isfinite(width) or width < 0:
            raise ValueError('--rolling-window-size must be finite and nonnegative')
        model_config['model_params']['rolling_window_size'] = width or None
    if model_config['model_name'] == 'ExEnGraphTransformer':
        params = model_config['model_params']
        if not params.get('within_exogenous', True) and not params.get('within_endogenous', True):
            params['n_variable_layer'] = 0
        if params.get('rolling_window_size') is not None:
            if train_config.get('trainer_name') != 'TPatchForecastTrainer':
                raise ValueError('Rolling graphs currently require TPatchForecastTrainer')
            global_args['rolling_window_size'] = params['rolling_window_size']
            global_args['rolling_within_relations'] = [r for r, enabled in (
                (3, params.get('within_exogenous', True)), (4, params.get('within_endogenous', True)))
                if enabled and params.get('n_variable_layer', 0) > 0]

    if model_config['model_name'] == 'ExEnGraphTransformer' and data_config['dataset_name'] == 'TPatchRecordDataset':
        params = model_config['model_params']
        data_config['dataset_params']['within_relations'] = [r for r, enabled in (
            (3, params.get('within_exogenous', True)), (4, params.get('within_endogenous', True)))
            if enabled and params.get('n_variable_layer', 0) > 0]
    if getattr(args,'attention_dtype',None) is not None:
        if model_config['model_name'] not in ('ExEnGraphTransformer', 'JointGraphTransformer'):
            raise ValueError('--attention-dtype requires a supported Graph Transformer')
        model_config['model_params']['attention_dtype']=args.attention_dtype
    if getattr(args, 'no_exogenous', False):
        if data_config['dataset_name'] not in ('ExEnProcessedDataset', 'TPatchRecordDataset', 'TPatchFusionDataset', 'QueryFusionDataset', 'MTANQueryDataset', 'RegularGridDataset'):
            raise ValueError('--no-exogenous requires a role-aware processed or tpatch dataset')
        data_config['dataset_params'] = dict(data_config.get('dataset_params', {}), use_exogenous=False)

    if getattr(args, 'history_only_exogenous', False):
        if getattr(args, 'no_exogenous', False):
            raise ValueError('Choose either --no-exogenous or --history-only-exogenous')
        if data_config['dataset_name'] not in ('ExEnProcessedDataset', 'TPatchRecordDataset', 'TPatchFusionDataset', 'QueryFusionDataset', 'MTANQueryDataset', 'RegularGridDataset'):
            raise ValueError('History-only X requires a role-aware dataset')
        data_config['dataset_params'] = dict(data_config.get('dataset_params', {}), known_future_exogenous_var_ids=[])

    if getattr(args, 'tpatch_data_root', None) is not None:
        global_args['tpatch_data_root'] = args.tpatch_data_root

    task_name = global_args.get("task_name")

    # basic config
    batch_size = train_config["batch_size"]
    use_balanced_sampler = train_config.get(
        "use_balanced_sampler", False
    )  # for cls task
    load_checkpoint = train_config["load_checkpoint"]
    metrics = train_config.get("metrics", ["mae", "rmse", "mape"])
    device = getattr(args, "device", None) or train_config.get("device", "cuda")
    set_seed(train_config["random_seed"], strict=strict)
    select_cuda_device(device, distributed=args.distributed)
    train_config["device"] = device
    global_args["device"] = device

    reproduction = runtime_manifest(train_config['random_seed'], strict, device, os.path.dirname(os.path.abspath(__file__)))
    global_args['reproducibility'] = reproduction
    with open(os.path.join(result_save_dir_path, 'reproducibility.json'), 'w') as stream:
        json.dump(reproduction, stream, indent=2)
    print('REPRODUCIBILITY ' + json.dumps(reproduction), flush=True)

    # ----------------------- Load data ------------------------
    data_processor_class = getattr(
        sys.modules["data_processors"], data_config["data_processor_name"]
    )
    data_processor = data_processor_class(
        task_name=global_args["task_name"], global_args=global_args,
        **data_config.get("data_processor_params", {})
    )
    processed_data = data_processor.process()
    if global_args.get('tpatch_protocol') is not None:
        split_ids = {split: np.asarray([r[0] for r in processed_data[f'{split}_data']['records']])
                     for split in ('train', 'valid', 'test')}
        np.savez(os.path.join(model_save_dir_path, 'record_splits.npz'), **split_ids)
    evaluation_scaler = None
    if train_config['trainer_name'] == 'ExEnDAGForecastTrainer':
        from utils.dag_evaluation import DAGEvaluationScaler
        # Fit independently on RAW training observations before model-input scaling.
        evaluation_scaler = DAGEvaluationScaler().fit(processed_data['train_data'])
        evaluation_scaler.save(os.path.join(model_save_dir_path, 'evaluation_scaler.npz'))


    train_data, valid_data, test_data = (
        {
            "train_data": processed_data["train_data"],
            "train_static_data": processed_data.get("train_static_data", None),
            "train_label": processed_data.get("train_label", None),
            "train_ts_ids": processed_data.get("train_ts_ids", None),
        },
        {
            "valid_data": processed_data["valid_data"],
            "valid_static_data": processed_data.get("valid_static_data", None),
            "valid_label": processed_data.get("valid_label", None),
            "valid_ts_ids": processed_data.get("valid_ts_ids", None),
        },
        {
            "test_data": processed_data["test_data"],
            "test_static_data": processed_data.get("test_static_data", None),
            "test_label": processed_data.get("test_label", None),
            "test_ts_ids": processed_data.get("test_ts_ids", None),
        },
    )

    # scale data
    scaler_name = data_config.get("scaler_name", None)
    if scaler_name is None:
        scaler = None
        warnings.warn(
            "scaler_name is not specified, no scaling will be applied to the data"
        )
    else:
        scaler_class = getattr(sys.modules["utils.scaler"], data_config["scaler_name"])
        scaler = scaler_class(**data_config["scaler_params"])
        if task_name == "prediction":
            seen_data = processed_data["seen_data"]
        else:
            seen_data = train_data
        # t-PatchGNN uses seen records; existing DAG protocols retain train-only fitting.
        scaler.fit(seen_data if scaler_name == 'TPatchInputScaler' else (
            train_data if model_config['model_name'] in ('ExEn', 'STRGCNDirect', 'ExEnAligned', 'ExEnGraphTransformer', 'JointGraphTransformer', 'DecayMPGNN', 'CausalGraphMPGNN', 'TripleMPGNN', 'TTCNMPGNN', 'TemporalAttentionMPGNN', 'TemporalTripleMPGNN', 'TemporalJointMPGNN', 'BackboneQueryForecast', 'RegularBackboneQueryForecast') or data_config['dataset_name'] == 'RegularGridDataset' else seen_data))
        # save scaler
        scaler.save(os.path.join(model_save_dir_path, "scaler"))

        train_data = scaler.transform(train_data)
        valid_data = scaler.transform(valid_data)
        test_data = scaler.transform(test_data)

    # dataset
    dataset_class = getattr(sys.modules["datasets"], data_config["dataset_name"])
    train_dataset = dataset_class(
        train_data,
        type="train",
        **data_config["dataset_params"],
        global_args=global_args,
    )
    valid_dataset = dataset_class(
        valid_data,
        type="valid",
        **data_config["dataset_params"],
        global_args=global_args,
    )
    test_dataset = dataset_class(
        test_data, type="test", **data_config["dataset_params"], global_args=global_args
    )

    if data_config['dataset_name'] in ('RegularGridDataset','SharedQueryRegularDataset'):
        # Materialize ALL splits after input scaling, before any model/training
        # work. Compatible models/seeds reuse these same disk archives.
        for regular_dataset in (train_dataset, valid_dataset, test_dataset):
            regular_dataset.prepare_grid_cache()

    if args.distributed:
        train_sampler = DistributedSampler(train_dataset)
        valid_sampler = DistributedSampler(valid_dataset, shuffle=False)
        test_sampler = DistributedSampler(test_dataset, shuffle=False)
    else:
        train_sampler, valid_sampler, test_sampler = None, None, None
    train_loader_params = loader_parameters(data_config['dataloader_params'], train_config['random_seed'], 0, strict)

    if use_balanced_sampler:
        train_labels = np.asarray(getattr(train_dataset, "_labels"), dtype=np.int64)

        repeat_minority = train_config.get("repeat_minority", 3)
        drop_last = data_config["dataloader_params"].get("drop_last", True)

        balanced_batch_sampler = BalancedBatchSampler(
            labels=train_labels,
            batch_size=batch_size,
            repeat_minority=repeat_minority,
            drop_last=drop_last,
        )

        _dl_params = {
            k: v
            for k, v in train_loader_params.items()
            if k not in ("batch_size", "shuffle", "drop_last")
        }
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=balanced_batch_sampler,
            collate_fn=train_dataset.collate_fn
            if hasattr(train_dataset, "collate_fn")
            else None,
            **_dl_params,
        )
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            collate_fn=train_dataset.collate_fn
            if hasattr(train_dataset, "collate_fn")
            else None,
            **train_loader_params,
        )

    eval_dataloader_params = dict(data_config['dataloader_params'])
    if evaluation_scaler is not None or train_config['trainer_name'] == 'TPatchForecastTrainer':
        eval_dataloader_params['shuffle'] = False
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        sampler=valid_sampler,
        collate_fn=valid_dataset.collate_fn
        if hasattr(valid_dataset, "collate_fn")
        else None,
        **loader_parameters(eval_dataloader_params, train_config['random_seed'], 1, strict),
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        sampler=test_sampler,
        collate_fn=test_dataset.collate_fn
        if hasattr(test_dataset, "collate_fn")
        else None,
        **loader_parameters(eval_dataloader_params, train_config['random_seed'], 2, strict),
    )

    # ------------------------- Model ---------------------------

    # Baseline metadata comes from the data protocol, never inferred from values.
    if model_config['model_name'] in ('DecayMPGNN', 'CausalGraphMPGNN', 'TripleMPGNN', 'TTCNMPGNN', 'TemporalAttentionMPGNN', 'TemporalTripleMPGNN', 'TemporalJointMPGNN', 'BackboneQueryForecast', 'RegularBackboneQueryForecast'):
        global_args['static_var_indices'] = list(getattr(train_dataset, 'packet', {}).get('baseline_ids', []))

    # model
    model_class = getattr(sys.modules["models"], model_config["model_name"])
    model = model_class(**model_config["model_params"], global_args=global_args)
    if 'shared_query_head_seed' in train_config:
        from models.exogenous.shared_query import initialize_shared_query_head
        initialize_shared_query_head(model, train_config['shared_query_head_seed'])
    post_head = model_config.get('post_head_exogenous')
    if post_head is not None:
        from models.exogenous.post_head import PostHeadExogenousForecast
        if model_config['model_name'] == 'HiPatchQueryFusion':
            from baseline.patch_fusion.vendor.hipatch import Intra_Inter_Patch_Graph_Layer
            for layer in model.modules():
                if isinstance(layer, Intra_Inter_Patch_Graph_Layer):
                    layer.torch_reductions = True
        model = PostHeadExogenousForecast(model, seed=train_config['random_seed'],
            static_var_indices=train_dataset.packet.get('baseline_ids', ()), **post_head)
        if 'regular_grid' in global_args:
            global_args['regular_grid'].update(prediction_interpolation='linear',
                output_alignment='native grid predictions interpolated at original observed Y timestamps')
    if args.distributed:
        model = model.to(torch.device("cuda", rank))
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    else:
        model = model.to(device)

    # ------------------------- Trainer -------------------------
    # only train the parameters that require grad
    trained_parameters = []
    for p in model.parameters():
        if p.requires_grad is True:
            trained_parameters.append(p)

    # Optimizer
    optimizer_class = getattr(
        sys.modules["torch.optim"], train_config["optimizer_name"]
    )
    optimizer = optimizer_class(trained_parameters, **train_config["optimizer_params"])

    # scheduler
    scheduler_class = getattr(
        sys.modules["torch.optim.lr_scheduler"], train_config["scheduler_name"]
    )
    if train_config["scheduler_name"] == "OneCycleLR":
        # pct_start and max_lr are required for OneCycleLR
        assert "pct_start" in train_config["scheduler_params"]
        assert "max_lr" in train_config["scheduler_params"]

        scheduler = scheduler_class(
            optimizer=optimizer,
            steps_per_epoch=len(train_dataloader),
            epochs=train_config["trainer_params"]["max_epoch_num"],
            **train_config["scheduler_params"],
        )
    else:
        scheduler = scheduler_class(optimizer, **train_config["scheduler_params"])

    # trainer
    trainer_class = getattr(sys.modules["trainers"], train_config["trainer_name"])

    trainer = trainer_class(
        model,
        optimizer,
        scheduler,
        scaler,
        model_save_dir_path,
        result_save_dir_path,
        enable_distributed=args.distributed,
        global_args=global_args,
        **train_config["trainer_params"],
        **({"evaluation_scaler": evaluation_scaler} if evaluation_scaler is not None else {}),
    )

    # load checkpoint
    if load_checkpoint:
        trainer.load_checkpoint()

    # ------------------------- Train & Test ------------------------
    if rank == 0:
        config = {
            "args": vars(args),
            "config": config_all,
            "global_args": global_args,
        }
        print("Configuration: ", config)
        config = json_serializable(config)
        with open(os.path.join(model_save_dir_path, "config.json"), "w") as f:
            json.dump(config, f, indent=4)

        print("Start training.")

    best_eval_result, epoch_results = trainer.train(
        train_dataloader, valid_dataloader, metrics=metrics
    )
    # wait for all processes to finish training
    if args.distributed:
        dist.barrier()

    test_result, y_pred, y_true = trainer.test(test_dataloader, metrics=metrics)
    reproduction['best_epoch'] = trainer.best_epoch
    reproduction['best_validation_score'] = trainer.best_score
    reproduction['test_checkpoint'] = getattr(trainer, 'test_checkpoint_info', None)
    with open(os.path.join(result_save_dir_path, 'reproducibility.json'), 'w') as stream:
        json.dump(reproduction, stream, indent=2)

    result = {}
    if rank == 0:
        # save y_pred, y_true to self.result_save_dir/y_pred.npy, y_true.npy
        np.save(os.path.join(result_save_dir_path, "test_y_pred.npy"), y_pred)
        np.save(os.path.join(result_save_dir_path, "test_y_true.npy"), y_true)
        if data_config["dataset_name"] in ("RegularGridDataset", "SharedQueryRegularDataset", "PreparedLinearDataset") or model_config["model_name"] in ("ExEn", "STRGCNDirect", "ExEnAligned", "ExEnGraphTransformer", "JointGraphTransformer", "DecayMPGNN", "CausalGraphMPGNN", "TripleMPGNN", "TTCNMPGNN", "TemporalAttentionMPGNN", "TemporalTripleMPGNN", "TemporalJointMPGNN", "BackboneQueryForecast", "RegularBackboneQueryForecast", "TPatchGNNFusion", "HiPatchFusion", "TPatchQueryFusion", "HiPatchQueryFusion", "MTANQueryFusion"):
            np.save(os.path.join(result_save_dir_path, "test_y_mask.npy"), trainer.last_eval_mask)
            np.save(os.path.join(result_save_dir_path, "test_var_idx.npy"), trainer.last_eval_var_idx)
        if evaluation_scaler is not None:
            np.save(os.path.join(result_save_dir_path, "test_window_id.npy"), trainer.last_eval_window_id)
            packet = test_dataset.packet
            is_record = packet.get('kind') == 'tpatch_records'
            if packet.get('kind') == 'prepared_linear':
                np.save(os.path.join(result_save_dir_path, 'test_window_start_native.npy'),
                        packet['arrays']['sample_start'][:len(test_dataset)])
                np.save(os.path.join(result_save_dir_path, 'test_record_id.npy'),
                        packet['arrays']['sample_record_id'][:len(test_dataset)])
            elif is_record:
                np.save(os.path.join(result_save_dir_path, 'test_window_start_native.npy'),
                        np.asarray([w[4] for w in packet['windows']]))
                np.save(os.path.join(result_save_dir_path, 'test_record_id.npy'),
                        np.asarray([packet['records'][w[0]][0] for w in packet['windows']]))
            else:
                np.save(os.path.join(result_save_dir_path, 'test_window_start_seconds.npy'),
                        np.asarray([w[3] for w in packet['windows']]))
            relation_scopes = dict(STRGCNDirect='all_known_variables_to_all_receivers_causal',
                                   ExEn='role_constrained_exen', ExEnAligned='role_constrained_exen_staged_aligned',
                                   ExEnGraphTransformer='role_constrained_exen_staged_attention',
                                   JointGraphTransformer='joint_causal_historical_observations_only')
            protocol = dict(model_name=model_config['model_name'],
                relation_scope=relation_scopes.get(model_config['model_name'],model_config['model_name']),
                reference='decisionintelligence/DAG@0758990',
                primary_metric='mse_norm', primary_space='train_standardized',
                aggregation='mean_of_forecast_window_metrics', prediction_space='original_units',
                evaluation_scaler=evaluation_scaler.manifest(),
                model_input_scaler=data_config['scaler_name'],
                evaluation_scaler_file='evaluation_scaler.npz (model directory)',
                metric_spaces={name: ('train_standardized' if name.endswith('_norm') else 'original_units')
                               for name in train_config['metrics']},
                split=global_args.get('exen_processed_summary'),
                use_exogenous=train_dataset.use_exogenous,
                forecast_inputs=("Y_history_only" if not train_dataset.use_exogenous else
                                 "Y_history_X_history_and_known_future" if train_dataset.known_future_exogenous_var_ids else
                                 "Y_history_and_X_history"),
                known_future_exogenous_var_ids=sorted(train_dataset.known_future_exogenous_var_ids),
                missingness=('original_mask & finite(raw_value); observed zeros retained; invalid PhysioNet negatives masked'
                             if is_record else ('original_mask & finite(raw_value) & (raw_value != 0); legacy opt-in'
                             if global_args.get('exen_zero_as_missing', False) else
                             'original_mask & finite(raw_value); observed zeros retained')),
                irregular_extension='mean over valid target cells within each window; equal weight per window')
            if is_record:
                protocol.update(tpatch=global_args['tpatch_protocol'],
                                native_time_unit=packet['time_unit'],
                                baseline_exogenous_var_ids=packet['baseline_ids'],
                                input_scaler_unseen_variable_ids=getattr(scaler, 'unseen_variable_ids', []))
            if model_config['model_name'] in ('STRGCNDirect','ExEnAligned'):
                params = model_config['model_params']
                cheb = params.get('gcn_type','cheb') == 'cheb'
                protocol['graph_operator'] = dict(gcn_type=params.get('gcn_type','cheb'),
                    chebyshev_terms=params.get('gcn_depth',2), variable_logit_normalizer=1.0,
                    factorization='receiver_after_propagation' if cheb else 'source_before_propagation',
                    layer_time_features='independent',
                    total_layers=params.get('n_layer',3 if model_config['model_name']=='STRGCNDirect' else 2)
                                 +(params.get('n_cross_layer',1) if model_config['model_name']=='ExEnAligned' else 0),
                    empty_neighborhood='keep_T0_self_update' if cheb else 'residual_only')
            if model_config['model_name']=='ExEnGraphTransformer':
                p=model_config['model_params']
                protocol['graph_operator']=dict(type='graph_transformer',num_heads=p.get('num_heads',2),
                    ffn_multiplier=p.get('ffn_multiplier',2),attention_backend=p.get('attention_backend','sdpa'),
                    attention_dtype=p.get('attention_dtype','float32'),content_scaled_dot_product=True,
                    use_time_bias=p.get('use_time_bias',True),use_variable_bias=p.get('use_variable_bias',True),
                    time_bias_init=p.get('time_bias_init',1.),variable_bias_init=p.get('variable_bias_init',.01),
                    total_layers=p.get('n_layer',2)+p.get('n_variable_layer',0)+p.get('n_cross_layer',1),
                    n_variable_layer=p.get('n_variable_layer',0),
                    within_exogenous=p.get('within_exogenous',True),
                    within_endogenous=p.get('within_endogenous',True),
                    empty_neighborhood='residual_and_FFN',bias_implementation='augmented_QK',
                    parameter_count=sum(param.numel() for param in model.parameters()))
            if model_config['model_name'] in ('DecayMPGNN', 'CausalGraphMPGNN', 'TripleMPGNN', 'TTCNMPGNN', 'TemporalAttentionMPGNN', 'TemporalTripleMPGNN', 'TemporalJointMPGNN', 'BackboneQueryForecast', 'RegularBackboneQueryForecast'):
                protocol['graph_operator'] = model.protocol()
                protocol['relation_scope'] = ('variable_temporal_attention_then_joint_all_variable_mean_mpgnn'
                    if model_config['model_name'] == 'TemporalJointMPGNN' else protocol['graph_operator']['relation_scope']
                    if model_config['model_name'] in ('TemporalTripleMPGNN','BackboneQueryForecast', 'RegularBackboneQueryForecast') else 'variable_local_temporal_attention_late_identity_mean_x_to_y_fusion'
                    if model_config['model_name'] == 'TemporalAttentionMPGNN' else 'causal_point_ttcn_with_mean_historical_x_to_y_fusion'
                    if model_config['model_name'] == 'TTCNMPGNN' else 'triple_causal_mpgnn_with_directed_historical_x_to_y_fusion'
                    if model_config['model_name'] == 'TripleMPGNN' else
                    'causal_time_decay_attention_directed_historical_x_to_y_mpgnn_no_lag'
                    if model_config['model_name'] == 'CausalGraphMPGNN' else
                    'dual_role_decay_memory_mpgnn_prefix_neural_matrix')
            if model_config['model_name'] == 'JointGraphTransformer':
                protocol['graph_operator'] = model.protocol()
                protocol['known_future_exogenous_var_ids'] = sorted(train_dataset.known_future_exogenous_var_ids)
                protocol['forecast_inputs'] = ('Y_history_only' if not train_dataset.use_exogenous else
                    'Y_history_X_history_and_known_future' if train_dataset.known_future_exogenous_var_ids else
                    'Y_history_and_X_history')
                protocol['relation_scope'] = ('selected_window_graph_known_X' if model.selection_top_k is not None else
                    'joint_causal_historical_observations_only')
            with open(os.path.join(result_save_dir_path, 'evaluation_protocol.json'), 'w') as f:
                json.dump(protocol, f, indent=2, ensure_ascii=False, allow_nan=False)
            standard_results = dict(best_validation=best_eval_result, test=test_result,
                training_history=trainer.evaluation_history[:-1], protocol=protocol)
            with open(os.path.join(result_save_dir_path, 'metrics.json'), 'w') as f:
                json.dump(standard_results, f, indent=2, ensure_ascii=False, allow_nan=False)


        if train_config['trainer_name'] == 'TPatchForecastTrainer':
            packet = test_dataset.packet
            evaluation_target_ids = trainer.last_eval_summary['target_ids']
            is_record = packet.get('kind') == 'tpatch_records'
            np.save(os.path.join(result_save_dir_path, 'test_window_id.npy'), trainer.last_eval_window_id)
            if packet.get('kind') == 'prepared_linear':
                np.save(os.path.join(result_save_dir_path, 'test_window_start_native.npy'),
                        packet['arrays']['sample_start'][:len(test_dataset)])
                np.save(os.path.join(result_save_dir_path, 'test_record_id.npy'),
                        packet['arrays']['sample_record_id'][:len(test_dataset)])
            elif is_record:
                np.save(os.path.join(result_save_dir_path, 'test_window_start_native.npy'),
                        np.asarray([w[4] for w in packet['windows']]))
                np.save(os.path.join(result_save_dir_path, 'test_record_id.npy'),
                        np.asarray([packet['records'][w[0]][0] for w in packet['windows']]))
            else:
                np.save(os.path.join(result_save_dir_path, 'test_window_start_seconds.npy'),
                        np.asarray([w[3] for w in packet['windows']]))
            protocol = dict(reference='usail-hkust/t-PatchGNN/lib/evaluation.py',
                primary_metric='mse', primary_space='tpatch_input_space' if is_record else 'train_minmax_input_space',
                aggregation='global_mean_per_variable_then_equal_mean_available_variables',
                reproducibility=reproduction,
                prediction_space='model_input_space', model_input_scaler=scaler_name,
                normalization=('MinMax_on_training_windows_only_no_validation_or_test' if not is_record else
                               'identity_on_preprocessed_file' if packet['dataset'] == 'ushcn' else
                               'MinMax_on_seen_records_train_plus_validation_no_test'),
                tpatch=global_args.get('tpatch_protocol'), native_time_unit=packet['time_unit'] if is_record else 'seconds',
                missingness=('original_mask & finite(raw_value); observed zeros retained; invalid PhysioNet negatives masked'
                             if is_record else ('original_mask & finite(raw_value) & (raw_value != 0); legacy opt-in'
                             if global_args.get('exen_zero_as_missing', False) else
                             'original_mask & finite(raw_value); observed zeros retained')),
                split=global_args['exen_processed_summary'],
                use_exogenous=train_dataset.use_exogenous,
                known_future_exogenous_var_ids=sorted(train_dataset.known_future_exogenous_var_ids),
                baseline_exogenous_var_ids=packet.get('baseline_ids', []),
                input_scaler_unseen_variable_ids=getattr(scaler, 'unseen_variable_ids', []),
                batch_size=batch_size, model_name=model_config['model_name'],
                model_parameters=model_config['model_params'],
                fusion=(dict(global_args['query_fusion_protocol']) if 'query_fusion_protocol' in global_args else dict(module='DAG two-layer pointwise MLP, no residual',
                             future_fill=global_args['fusion_future_fill'],
                             fusion_inputs=global_args['fusion_inputs']) if 'fusion_inputs' in global_args else None),
                target_ids=evaluation_target_ids,
                checkpoint_attention=model_config['model_params'].get('checkpoint_attention'),
                packed_attention=(data_config['dataset_params'].get('pack_attention', False) or
                    model_config['model_params'].get('rolling_window_size') is not None),
                rolling_windows=(dict(
                    width_normalized=model_config['model_params']['rolling_window_size'],
                    width_native=model_config['model_params']['rolling_window_size'] *
                        (packet['time_scale'] if is_record else packet['duration_seconds']),
                    forecast_origin_boundary=True, observation_memory='all_previous_known_fused_nodes',
                    pattern_memory='ordered_causal_attention_over_known_observation_readouts',
                    query_states_in_memory=False, detach_between_windows=False)
                    if model_config['model_params'].get('rolling_window_size') is not None else None))
            if 'regular_grid' in global_args:
                protocol['regular_grid'] = dict(global_args['regular_grid'])
            if post_head is not None:
                protocol['post_head_exogenous'] = dict(post_head, native_head=True,
                    backbone_inputs='historical Y and X',
                    attention_sources='original historical and declared known future X observations',
                    attention_scores='scaled scalar projections with source_time <= query_time mask',
                    output='native forecast plus linear attention correction')
            protocol.update(target_names=[packet['names'][i] for i in evaluation_target_ids],
                exogenous_var_ids=sorted(train_dataset.exogenous_var_ids),
                forecast_inputs=('Y_history_only' if not train_dataset.use_exogenous else
                                 'Y_history_X_history_and_known_future' if train_dataset.known_future_exogenous_var_ids else
                                 'Y_history_and_X_history'))
            if 'original_baseline_protocol' in global_args:
                protocol.update(
                    original_baseline=dict(global_args['original_baseline_protocol']),
                    training_target_ids=packet['training_target_ids'],
                    evaluation_scope=trainer.evaluation_scope,
                    forecast_inputs='Y_history_and_X_history',
                    use_exogenous=True,
                    exogenous_var_ids=packet['role_exogenous_ids'],
                    known_future_exogenous_var_ids=[],
                )
            if model_config['model_name'] in ('DecayMPGNN', 'CausalGraphMPGNN', 'TripleMPGNN', 'TTCNMPGNN', 'TemporalAttentionMPGNN', 'TemporalTripleMPGNN', 'TemporalJointMPGNN', 'BackboneQueryForecast', 'RegularBackboneQueryForecast'):
                protocol['graph_operator'] = model.protocol()
                protocol['relation_scope'] = ('variable_temporal_attention_then_joint_all_variable_mean_mpgnn'
                    if model_config['model_name'] == 'TemporalJointMPGNN' else protocol['graph_operator']['relation_scope']
                    if model_config['model_name'] in ('TemporalTripleMPGNN','BackboneQueryForecast', 'RegularBackboneQueryForecast') else 'variable_local_temporal_attention_late_identity_mean_x_to_y_fusion'
                    if model_config['model_name'] == 'TemporalAttentionMPGNN' else 'causal_point_ttcn_with_mean_historical_x_to_y_fusion'
                    if model_config['model_name'] == 'TTCNMPGNN' else 'triple_causal_mpgnn_with_directed_historical_x_to_y_fusion'
                    if model_config['model_name'] == 'TripleMPGNN' else
                    'causal_time_decay_attention_directed_historical_x_to_y_mpgnn_no_lag'
                    if model_config['model_name'] == 'CausalGraphMPGNN' else
                    'dual_role_decay_memory_mpgnn_prefix_neural_matrix')
            if model_config['model_name'] == 'JointGraphTransformer':
                protocol['graph_operator'] = model.protocol()
                protocol['known_future_exogenous_var_ids'] = sorted(train_dataset.known_future_exogenous_var_ids)
                protocol['forecast_inputs'] = ('Y_history_only' if not train_dataset.use_exogenous else
                    'Y_history_X_history_and_known_future' if train_dataset.known_future_exogenous_var_ids else
                    'Y_history_and_X_history')
                protocol['relation_scope'] = ('selected_window_graph_known_X' if model.selection_top_k is not None else
                    'joint_causal_historical_observations_only')
            if not is_record:
                protocol.update(dataset=global_args['dataset_name'],
                    history_seconds=packet['history_seconds'],
                    forecast_seconds=packet['duration_seconds'] - packet['history_seconds'],
                    windowing=('blocked_train_valid_test_nonoverlapping_windows'
                               if global_args['exen_processed_summary']['train'].get('split_blocks', 1) > 1
                               else 'chronological_nonoverlapping_history_plus_forecast_windows'))
            if packet.get('kind') == 'prepared_linear':
                protocol.update(native_time_unit=packet['native_unit'],
                    primary_space='prepared_input_space',
                    model_input_scaler='PreparedLinearDataset/'+train_dataset.normalization,
                    normalization=('MinMax_on_seen_records_train_plus_validation_no_test'
                                   if train_dataset.normalization == 'clinical_seen' else
                                   'MinMax_from_frozen_training_metadata_only'),
                    prepared_linear=global_args['prepared_linear_manifest'],
                    history_native=packet['history_seconds'],
                    forecast_native=packet['duration_seconds']-packet['history_seconds'],
                    preprocessing='frozen arrays; no resplitting or reinterpolation')
                if packet['native_unit'] != 'seconds':
                    protocol.pop('history_seconds', None)
                    protocol.pop('forecast_seconds', None)
                np.savez(os.path.join(model_save_dir_path, 'prepared_scaler.npz'),
                         minimum=train_dataset.minimum, ranges=train_dataset.scale)
            with open(os.path.join(result_save_dir_path, 'evaluation_protocol.json'), 'w') as f:
                json.dump(protocol, f, indent=2, ensure_ascii=False, allow_nan=False)
            with open(os.path.join(result_save_dir_path, 'metrics.json'), 'w') as f:
                json.dump(dict(best_validation=best_eval_result, test=test_result,
                    training_history=trainer.evaluation_history[:-1], protocol=protocol,
                    parameter_count=sum(p.numel() for p in model.parameters()),
                    epoch_train_seconds=trainer.epoch_train_seconds),
                    f, indent=2, ensure_ascii=False, allow_nan=False)


        # save results
        result = {
            "config": config,
            "test_result": test_result,
            "best_eval_result": best_eval_result,
            "epoch_results": epoch_results,
        }
        result = json_serializable(result)
        with open(os.path.join(result_save_dir_path, "result.json"), "w") as f:
            json.dump(result, f, indent=4)

        print("Training finished.")
    return result


def run_cli(args):
    """Leave an unambiguous OOM code/record for experiment queues; never retry."""
    from utils.experiment_failures import is_memory_error, OOM_EXIT_CODE
    try:
        from pathlib import Path
        # A fresh attempt in the same result directory must not inherit an old
        # OOM record; training outputs/checkpoints themselves are untouched.
        (Path(args.result_save_dir_path)/'failure.json').unlink(missing_ok=True)
        if args.distributed:
            setup_distributed()
        main(args)
    except Exception as error:
        if not is_memory_error(error):
            raise
        import traceback
        from pathlib import Path
        failure=dict(status='oom',failure_kind='out_of_memory',exit_code=OOM_EXIT_CODE,
            exception_type=type(error).__name__,message=str(error),config_path=str(args.config_path))
        try:
            destination=Path(args.result_save_dir_path)
            destination.mkdir(parents=True,exist_ok=True)
            (destination/'failure.json').write_text(json.dumps(failure,indent=2))
        except (OSError,TypeError):
            pass
        traceback.print_exc()
        print('EXPERIMENT_OOM '+json.dumps(failure),flush=True)
        return OOM_EXIT_CODE
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_path",
        type=str,
        default="./config/new_arch/STRGCN/FINALCONF/STRGCN_Physionet2012.yaml",
        help="Config path of Trainer",
    )
    parser.add_argument(
        "--model_save_dir_path",
        type=str,
        default="./model_states/new_arch_STRGCN_Physionet_config1",
        help="Model save path",
    )

    parser.add_argument(
        "--result_save_dir_path",
        type=str,
        default="./results/new_arch_STRGCN_Physionet_example1",
        help="Result save path",
    )

    parser.add_argument(
        "--distributed", action="store_true", help="Enable distributed training"
    )

    parser.add_argument("--device", default=None, help="Override configured device, e.g. cpu or cuda:0")
    parser.add_argument('--strict-reproducibility', action=argparse.BooleanOptionalAction, default=None,
                        help='Override train_config.strict_reproducibility; deterministic kernels or explicit failure')
    parser.add_argument('--profile-steps', type=int, default=0,
                        help='Print synchronized stage timing for first N training batches only')
    parser.add_argument('--rolling-window-size', type=float, default=None,
                        help='Window width in normalized dataset time; 0 selects original global model')
    parser.add_argument('--time-layers', type=int, default=None)
    parser.add_argument('--variable-layers', type=int, default=None)
    parser.add_argument('--cross-layers', type=int, default=None)
    parser.add_argument('--within-variables', choices=['both', 'exogenous', 'endogenous', 'none'], default=None)
    parser.add_argument("--tpatch-data-root", default=None, help="Root containing activity/mimic/physionet/ushcn processed folders")
    parser.add_argument("--history-only-exogenous", action="store_true", help="Keep historical X but remove true future X")
    parser.add_argument("--no-exogenous", action="store_true", help="Remove ALL historical and future exogenous input nodes")
    parser.add_argument('--attention-dtype',choices=['float32','auto','bfloat16','float16'],default=None,
                        help='Graph Transformer attention precision; auto selects BF16/FP16 on CUDA and FP32 on CPU')
    args = parser.parse_args()
    raise SystemExit(run_cli(args))

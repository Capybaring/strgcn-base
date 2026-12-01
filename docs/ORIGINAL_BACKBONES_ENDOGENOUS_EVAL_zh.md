# 原始基座公平对照：历史 X+Y 输入，只监督与评估 Y

## 命令指定 CUDA 设备

```bash
bash scripts/run_query_fusion.sh hipatch mimic original --device cuda:1
bash scripts/run_original_backbones.sh --device cuda:1
```

直接把 cuda:1 改为 cuda:0/cuda:2/cuda:3 即可，不改变 batch、模型或训练参数。
显式 --device 不再施加脚本默认的 CUDA_VISIBLE_DEVICES=0，也优先于旧 GPU 环境变量。
如果调用者/调度器已设置 CUDA_VISIBLE_DEVICES，则保留该限制，cuda:N 仍指可见设备中的编号；
未设置时与服务器物理编号对应。训练进程也将 CUDA 当前设备设置为所选卡。
DEVICE=cuda:1 的环境变量写法仍支持；旧 GPU=1 的重映射写法保持兼容。
同一参数也支持 Hi-Patch/mTAND base-mlp-v1 和 STRGCN 插件批量脚本。

复用当前仓库已有 t-PatchGNN、Hi-Patch 和 mTAN 网络实现，不接入插件。
从本版本开始，`original` 改为公平任务对照：**历史 X+Y 输入、只监督 Y、只评估 Y**。
`base` 仍是仅历史 Y 输入、只监督 Y；`input_graph` 仍通过现有插件利用历史 X 增强 Y。
插件网络、插件损失和原生 vendored 网络文件均未改动。

## 与插件统一监督和可用信息

`original` 复用插件任务的原始变量角色、Y 查询位置、静态条件处理、记录划分、窗口、缩放和缺失规则，
仅将 `backbone_history` 设为 `yx`，把有效历史 X 也交给原编码器；未来 X 不作为输入。

预测掩码只选择原任务的未来 Y 观测，因此现有共享 trainer 无需改动：

`prediction_mask = valid_future_observation & is_endogenous(variable_id)`

训练对这些 Y 计算变量宏平均 MSE；mTAN 保留同样权重的 KL 项。
验证/测试、早停和最佳 checkpoint 也只使用 Y。
未来 X 观测不再被提升为额外预测标签，未分配到当前 X/Y 角色的列不进入历史输入。

| 数据集 | 原编码器输入列/原解码器容量 | Y 监督与评估数 |
|---|---:|---:|
| Activity | 12 | 6 |
| MIMIC | 94 | 52 |
| PhysioNet | 41 | 35 |
| USHCN | 5 | 2 |
| DIST | 18 | 9 |

列顺序与插件打包一致：Y 在前，X 在后；全局变量 ID 保持不变。
MIMIC 的 52、76 两列与插件任务一样排除；旧 original 的 96 列输入不能直接与新协议混用。
静态条件复用相同历史处理，不提供任何未来 X 值。

## 结果版本

新结果在 `metrics.json` / `evaluation_protocol.json` 中记录：

- `original_baseline.protocol_version = original_endogenous_supervision_v2`
- `training_target_ids == target_ids`（都是 Y）
- `original_baseline.input_variable_ids`（当前 X+Y 原生输入列）
- `forecast_inputs = Y_history_and_X_history`

旧版 original 是全变量预测监督，不能通过筛选已保存指标变成新版本，必须重新训练。
已有插件实现与结果不因本次修改而改变；比较时仍需核对相同历史信息范围、batch、超参数与训练预算。
此入口不是原论文全部训练协议的重新复现，mTAN 沿用仓库现有 forecasting MSE+KL 适配。
导出的预测和真值数组须配合 `test_y_mask.npy` 使用。

## 一次运行三个原模型与四个数据集

```bash
bash scripts/run_original_backbones.sh
```

共12次顺序实验，每个组合只跑 seed3407，默认 GPU0，新建结果目录并拒绝覆盖旧结果。

只运行一个原模型的四个数据集：

```bash
bash scripts/run_original_backbones.sh hipatch
bash scripts/run_original_backbones.sh tpatchgnn
bash scripts/run_original_backbones.sh mtand
```

只运行一个原模型、一个数据集：

```bash
bash scripts/run_query_fusion.sh hipatch activity original
```

GPU、PYTHON、DEVICE、TPATCH_DATA_ROOT、RUN_DIR、DRY_RUN 环境变量与现有脚本一致。

## Hi-Patch / MIMIC 显存不足时

原始实现显式构造观测级关系矩阵和边消息，默认 batch=32 可能超出空闲48GB卡。
专用入口默认选择物理GPU1、batch=1，保持网络宽度、patch和内生评估不变：

```bash
GPU=1 bash scripts/run_hipatch_mimic_original.sh
```

等价的通用入口（现已支持 BATCH_SIZE）：

```bash
GPU=1 BATCH_SIZE=1 bash scripts/run_query_fusion.sh hipatch mimic original
```

GPU 指物理卡编号；CUDA_VISIBLE_DEVICES 重映射后，进程内仍使用 cuda:0，
因此报错中 GPU0 不代表选错物理卡。不要同时指定 DEVICE=cuda:1。
batch大小写入运行配置、manifest及metrics协议；改变batch会改变优化过程，比较时需注明。
只减小batch不能保证所有记录都适合显存，专用入口尚未在远程GPU上验证。

## 验证与旧结果

原生输出路径、输入角色和打包一致性、Y-only 损失、未来标签隔离，以及三个基座的训练入口均有自动检查。
CPU 单轮诊断用于验证流程，不代表完成全量 GPU 训练或获得精度结论。

`reports/original_endogenous_validation.json` 记录的是 2026-11-18 的旧版全变量监督验证，
不能用作本次 v2 训练目标的实验结果。

只重跑修改后的 original（三个 backbone × 五个数据集，15 次；默认不传第二个参数时仍跑原先四个数据集）：

```bash
BATCH_SIZE=32 bash scripts/run_original_backbones.sh all all --device cuda:1
```

三个 backbone × 五个数据集的公平配对实验（batch_size=32）：

```bash
COMPARE=1 BATCH_SIZE=32 bash scripts/run_input_graph_query_fusion.sh all all --device cuda:1
```

共 30 次顺序运行，配对为修改后的 `original` 与保持原样的 `input_graph`。

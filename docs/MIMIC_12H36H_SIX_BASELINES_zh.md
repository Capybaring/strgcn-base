# 六个基线：MIMIC 12小时历史→36小时预测

本入口对应现有六基线，默认使用 FullExo，seed=2024/2025/2026/2027/2028，共30次顺序训练。
仅运行 MIMIC，不接续其他数据集，也不包含 TemporalTripleMPGNN。

| 模型 | 既有实现与输入方式 | 新历史窗口适配 |
| --- | --- | --- |
| DAG | 官方规则核心＋线性网格，未来 X 使用原生入口 | 12点覆盖前12小时 |
| CrossLinear | 官方规则核心＋既有未来 X 输出融合 | 同上 |
| XLinears | 官方规则核心＋既有未来 X 输出融合 | 同上 |
| t-PatchGNN | 历史 Y/X 骨干＋既有 `dag_mlp_linear` 输出融合 | patch 跨度8→4小时，保留3个 patch |
| Hi-Patch | 历史 Y/X 骨干＋既有 `dag_mlp_linear` 输出融合 | patch 跨度12→6小时，保留2个 patch |
| mTAND | 原生不规则骨干＋既有 `dag_mlp_linear` 输出融合，保留 KL | 原编码器不使用 patch；打包辅助跨度8→4小时 |

不修改六个模型或数据适配器的实现。历史时窗减半时同步缩短 patch 跨度，保留原 patch 数量，
避免 Hi-Patch 使用原12小时跨度后只有1个 patch、触发既有至少2个 patch 的检查。
除任务窗口、patch 跨度、seed 与运行路径外，沿用原六基线配置：
batch_size=32、最多30轮、原早停 patience=5、学习率、优化器、调度器、隐藏维度和其他模型参数。
规则模型的预测头长度随新任务自动派生，因此参数量不保证与24→24版本相同。

## 统一预测任务

- 历史 `[0,12)` 小时，预测 `[12,48]` 小时；时间编码仍按48小时归一化。
- 53个内生变量作为目标；43个外生变量为条件。
- 新版角色文件恢复全部96列：52=Albumin 为内生，76=Pre-Admission 为外生。
- 原始患者划分 split_seed=42、归一化和评价方式保持一致。
- 使用原始不规则 Y 观测作为监督与评价点，不插值标签。

三个规则模型使用12点小时网格：步长为1小时，
未来网格长度为 `ceil(36/1)+1=37`（含终点），输出再对齐原始 Y 查询时刻。
继续在训练前预计算插值和对齐；共享磁盘缓存包含任务窗口与实际输入内容，
不会误用旧24→24任务的插值结果。默认规则网格文件位于 `cache/regular_grid_v2/`。

三个不规则模型不把历史插值为规则网格；未来 X 保持既有线性对齐与输出 MLP 融合，
不进入历史骨干。这个 FullExo 协议给定真实未来 X，沿用原六基线实验设定。

## 服务器命令

在包含本次提交的仓库根目录运行：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_12h36h_six_baselines.sh --device cuda:2
```

读取 `<TPATCH_DATA_ROOT>/mimic/processed/mimic.pt`。
默认按 seed、输入设置、模型顺序执行，单次只启动一个训练进程。
`INPUT_MODE`、`GROUP`、`SEED`、`BATCH_SIZE` 等其他入口的环境变量不改变本入口默认设置。
可使用 `PYTHON` 指定 Python、`RUN_DIR` 指定尚不存在的输出目录，
`EPOCHS` 显式覆盖轮数；正常正式对比建议保留原30轮上限与早停。

只生成30份配置，不训练：

```bash
DRY_RUN=1 bash scripts/run_mimic_12h36h_six_baselines.sh --device cuda:2
```

同时跑 FullExo 与 NoExo，共60次训练：

```bash
bash scripts/run_mimic_12h36h_six_baselines.sh --device cuda:2 --compare-exogenous
```

只跑 NoExo：

```bash
bash scripts/run_mimic_12h36h_six_baselines.sh --device cuda:2 --input-mode NoExo
```

NoExo 完全移除历史和未来 X，保留相同的52个 Y 目标；不把 X 改为预测目标。
不规则模型保留输出 MLP，但提供的未来 X 向量恒为零，汇总标记为 `history_only_mlp`，
与 FullExo 的 `dag_mlp_linear` 区分。原生骨干及其损失实现均保留。

可用 `--models DAG CrossLinear XLinears` 等选择子集；`--seeds 2025` 选择单 seed。
`--small-model --epochs 1 --max-samples-per-split 1` 只用于验证链路，结果会标记为诊断运行。

## 输出与验证

默认结果目录：`results/mimic_12h36h_six_baselines_FullExo/<时间戳_PID>/`。
两组模式使用独立的 `mimic_12h36h_six_baselines_compare_exogenous` 目录。

```text
manifest.json
seed_2025/FullExo/DAG/{config.yaml,run.log,checkpoints/,results/}
seed_2025/FullExo/CrossLinear/...
seed_2025/FullExo/XLinears/...
seed_2025/FullExo/TPatchQueryFusion/...
seed_2025/FullExo/HiPatchQueryFusion/...
seed_2025/FullExo/MTANQueryFusion/...
seed_2026/...
seed_2027/...
summary_all_seeds.json
summary_mean_std.json
summary_mean_std.csv
```

每个模型完成后更新汇总。MSE/MAE 按模型、输入设置分别计算跨 seed 均值与样本标准差（ddof=1），
`expected_seeds`、`completed_seeds`、`complete` 标记是否完整；失败和缺失运行不记为零分。
计划模式写 `planned_runs.json`，不伪造评价指标。

验证包括18份配置与原六基线配置逐项对照、全部适配器的12小时输入和36小时查询范围、
原patch数量、96/289规则网格、原始目标保留、FullExo/NoExo 各六模型微型训练、
36份两组计划及不完整结果汇总。这些验证不代表真实 MIMIC 的预测性能或服务器训练耗时。

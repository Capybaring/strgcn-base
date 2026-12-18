# 四个不规则外生数据集统一实验协议（2026-12-18）

| 数据集 | Y | X | 历史 | 未来 | 规则网格间隔 | 历史点 | 未来点 | batch |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| PhysioNet | 35 | 6 | 24 h | 24 h | 1 h | 24 | 25 | 32 |
| MIMIC | 53 | 43 | 12 h | 36 h | 1 h | 12 | 37 | 32 |
| DIST | 9 | 9 | 600 s | 150 s | 15 s | 40 | 11 | 8 |
| GHL | 6 | 5 | 60 s | 15 s | 1 s | 60 | 16 | 8 |

四数据集新入口的默认训练 seed 是 2024、2025、2026、2027、2028。医疗数据按原记录划分、split_seed=42；工业数据按非重叠物理时间窗口分为 10 块。规则预测网格含额外终点，以线性对齐全预测区间；监督标签仍是原始未来 Y。仅规则模型做历史线性插值、端点保持、无观测通道填零；不规则骨干的历史数据不插值，既有 dag_mlp_linear 融合保留其 X 查询对齐方式。保留优化器、轮数、早停；统一四数据集入口对 DIST/GHL 默认使用 batch_size=8，医疗数据保留32。工业数据独立配置的 batch_size 仍为 1。MIMIC 新默认窗口将原8/12小时 patch 调整为4/6小时，以维持相同历史 patch 数；GraphTransformer 历史滚动时间片 1.5h。工业数据保留物理 patch 跨度（DIST 60 s、GHL 5 s），历史 patch 数为10、12；GraphTransformer 保留历史长度八分之一的滚动规则，分别为75 s、7.5 s。

## 工业数据的时间块

DIST 和 GHL 的所有工业配置均使用 `split_blocks: 10`。设 N 为完整候选窗口数，块边界为 floor(i × N / 10)。在长度为 L 的每块内，以 floor(0.6L) 和 floor(0.8L) 为切点，依次分配训练、验证和测试，再过滤无历史观测或无未来 Y 的窗口。各集合按时间合并，样本上限对整个集合生效。MinMax 只拟合训练窗口。协议中的 candidate_intervals_seconds 给出各集合实际候选时段，左闭右开。

| 数据集 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: |
| DIST | 5073 | 1734 | 1724 |
| GHL | 12000 | 4000 | 4000 |

这个划分用于比较不同观测密度下的模型，部分训练段晚于测试段。做严格未来外推时，同一实验的全部配置改用 `split_blocks: 1`。不要混用两种划分的结果。

## GHL 主版本

`GHL.npz` 格式和 DIST 一致。6个 PV 是 RT_level、RT_temperature.T、HT_temperature.T、HT_level、C_level、C_temperature.T；5个 OP 是 inj_valve_act、heater_act、out_valve_act、inv_valve_act、dir_valve_act。只用正常工况CSV，不使用故障样本。原始时间戳保留；同刻重复行取最后一条，不造规则网格，不随机删点。输出由 `scripts/prepare_ghl.py` 生成，manifest 记录原始文件哈希、观测数、实际时间轴和变量选择。旧13列试验归档不是主版本。

```sh
python scripts/prepare_ghl.py --source /path/to/train_1500000_seed_11_vars_23.csv --output data/processed/GHL.npz
```

`data/` 不纳入 Git；GHL.npz 需单独复制到训练服务器，或在服务器从源 CSV 生成。源 CSV 不被写回。

## 零值与角色

默认有效 mask = 原始 mask & finite(value)。真实的 0 有效。仅为历史实验可显式设置 `zero_as_missing: true`，四数据集新协议不启用。PhysioNet 仍保留既有无效物理值/类别清洗（如非法身高类别），不是通用零值删除规则。MIMIC 52=Albumin 是 Y、76=Pre-Admission 是 X、90=Albumin 5% 仍是 X，不再排除任何变量。FullExo 为给定真实未来 X 的条件预测，不宣称全部控制在部署起点已知或因果外生性已验证。

## 新实验入口

```sh
python scripts/run_four_datasets.py --data-root /path/to/tpatch-data --device cuda:1 --jobs 1 --plan-only
# 移除 --plan-only 后训练；--datasets 可选 physionet mimic dist ghl；--models 可选模型，--seeds 显式覆盖默认。
```

默认六个 baseline、四个数据集、五个 seed，共 120 次训练。计划模式只生成配置不加载数据。正式运行结束后输出逐 seed 的 runs.json 以及 summary_mean_std.csv/json（样本标准差，ddof=1；缺失运行显式标记）。不同 seed 可用 `--jobs 3` 并行，显存不足时用1；工业数据默认 batch=8 是试验设置，尚未在真实GPU上验证显存；若 OOM 可显式降低，例如 `--industrial-batch-size 4` 或 `--industrial-batch-size 1`。原先针对单独实验的脚本仍可使用，但与新协议结果不能混为同一个统计。旧窗口（DIST 7200→1800 s、GHL 600→120 s）的历史全量实际观测统计：`reports/four_dataset_observation_audit_20261217.json` 和 `reports/four_dataset_variable_stats_20261217.csv`；统计真实 mask 有效观测，包括零，不含插值点或静态条件的合成副本。

当前窗口按原始 NPZ 重新切分。前一版 DIST 1800→600 s、GHL 300→100 s 的结果也不宜直接与当前任务比较。详见[当前有效观测统计](../reports/industrial_600s_60s_audit.json)和[DIST 分时段分析](DIST_DENSITY_zh.md)。每个有效窗口按变量平均，DIST 历史 68.68、未来 17.22 个有效点，GHL 历史 60.46、未来 15.11 个有效点。DIST 规则网格为 40 个历史点、10 个预测间隔，GHL 为 60 个历史点、15 个预测间隔。可在持有数据的机器上重新统计：

```sh
python scripts/audit_four_datasets.py --datasets dist ghl --dist-data /path/to/DIST.npz --ghl-data /path/to/GHL.npz --output reports/industrial_recount.json
```

只运行最新三路分层门控均值 MPGNN（4 个数据集 × 5 个 seed），保留既有50轮上限及早停：

```sh
python scripts/run_four_datasets.py --models TemporalTripleMPGNN --aggregation hierarchical_mean --datasets physionet mimic dist ghl --seeds 2024 2025 2026 2027 2028 --mode FullExo --device cuda:2 --jobs 1
```
`--aggregation attention` 为三路 softmax attention 版，`--aggregation mean` 为原三路均值。省略该参数保持原配置默认。

# MIMIC：12小时历史→36小时预测，FullExo 与 NoExo 对比

> 2026-12-17 更新：以下为原实验协议说明。当前 MIMIC 默认12→36小时、53Y/43X、全部96列有效，详见 [四数据集统一协议](FOUR_DATASET_PROTOCOL_zh.md)。旧结果仍对应旧协议。

本入口仅运行原始 TemporalTripleMPGNN 三路均值版本，不修改模型代码。
X-X、Y-Y 和历史 X→历史 Y 都为原均值聚合；保留变量内 temporal attention、
变量嵌入、消息/更新 MLP、残差投影与 Y/X 两段查询。
不使用新增的 attention 融合、变量级聚合、DCF 或时间衰减。

## 两组实验

| 项目 | FullExo | NoExo |
| --- | --- | --- |
| 历史内生 Y | 前12小时 | 前12小时 |
| 历史外生 X | 前12小时 | 不输入 |
| 已知未来外生 X | 第12～48小时 | 不输入 |
| 预测目标 | 第12～48小时原始不规则 Y 观测 | 相同目标 |
| 模型与超参数 | 原始三路均值版本 | 相同模型与超参数 |

历史区间为 `[0,12)` 小时，预测区间为 `[12,48]` 小时，第12小时归入预测区间。
时间编码仍按原来的48小时归一化。未来 Y 仅作为监督标签，模型内部屏蔽其真值；
FullExo 查询时仅能读取不晚于该查询时刻的 X。
FullExo 给定真实未来 X，属于条件预测；NoExo 不保留历史或未来 X。

角色文件保持不变：原96列、42个 X、52个有效 Y 目标；
52=Albumin 和76=Pre-Admission 仍被排除，没有实施此前讨论的变量角色调整。
NoExo 只是关闭外生输入，不把 X 重新划为 Y，也不删除原模型模块。

沿用患者级 split_seed=42、原归一化与变量平均评价方式。
同一 seed 的两组实验使用相同的患者划分与预测目标。
默认 seed=2025/2026/2027，batch_size=32，最多50轮，原早停 patience=5，
保留原 Adam、学习率、调度器及其他模型参数。6次训练顺序执行。

## 服务器运行

在已同步本次代码的仓库根目录运行：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_12h36h_exogenous.sh --device cuda:2
```

默认读取 `<TPATCH_DATA_ROOT>/mimic/processed/mimic.pt`。
这是独立入口，不接续其他模型或数据集；原入口的 MIMIC 默认24→24保持不变。
`FUSION_AGGREGATION`、`INPUT_MODE`、`LAYERS` 等其他实验的环境变量不会改变本入口的原始均值版本与两组对比。

只生成6份配置、不训练：

```bash
DRY_RUN=1 bash scripts/run_mimic_12h36h_exogenous.sh --device cuda:2
```

可通过 `RUN_DIR` 指定一个尚不存在的输出目录；`PYTHON` 指定环境中的 Python，
`PROFILE_STEPS=5` 打印每次训练前5个 batch 的计时。
例如使用 Python 入口检查一轮训练链路：

```bash
python scripts/run_mimic_12h36h_exogenous.py --device cpu \
  --data-root ./data/tpatch-data --seeds 2025 \
  --epochs 1 --small-model --max-samples-per-split 1
```

最后一条是诊断运行，会改变维度、样本量和轮数，不能作为正式对比结果。

## 输出与检查

默认目录：`results/mimic_12h36h_temporal_triple_mean_exogenous/<时间戳_PID>/`。

```text
manifest.json
seed_2025/FullExo/mimic/{config.yaml,run.log,checkpoints/,results/}
seed_2025/NoExo/mimic/{config.yaml,run.log,checkpoints/,results/}
seed_2026/...
seed_2027/...
summary_all_seeds.json
summary_mean_std.json
summary_mean_std.csv
```

每次训练结束更新汇总，两组分别计算 MSE/MAE 的三 seed 均值和样本标准差（ddof=1）。
`complete`、`expected_seeds`、`completed_seeds` 明确显示是否全部成功；失败运行不当作零分，
缺失 seed 不会标为完整。单 seed 的标准差为 null，计划模式不会生成虚假的指标。
每个实验结果的 `protocol.tpatch` 记录实际 history=12、forecast=36，
`use_exogenous` 记录是否使用 X。

验证覆盖第12小时与第48小时边界、原默认24→24、患者划分和角色文件不变、
两组相同目标、NoExo 完全去除 X、6份配置与三 seed×两组微型训练及不完整结果汇总。
这些本地微型测试只验证链路，不代表真实 MIMIC 的预测性能或服务器运行时间。

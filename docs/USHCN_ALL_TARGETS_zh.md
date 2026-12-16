# USHCN：五变量全目标、仅历史输入

独立实验入口，不改原角色文件或任何其它数据集的默认设置。

- 输入：SNOW、SNWD、PRCP、TMAX、TMIN 的原始有效历史观测。
- 输出/监督：五个变量的未来有效观测，变量等权 macro MSE/MAE。
- 不输入任何未来变量真值，不声明任何已知未来 X。
- 原24个月历史、1个月预测、source record划分、split_seed=42、归一化保持原协议。
- 窗口有效性按五个目标判定；因此有效窗口数可能与原两目标实验不同。

`TPatchRecordProcessor(all_variables_as_targets=True)` 仅在 USHCN 显式启用。
旧模式仍为 SNOW/SNWD/PRCP 外生，TMAX/TMIN 预测，默认不受影响。
原 `NoExo` 只关闭外生输入、仍只预测 TMAX/TMIN，不能替代此实验。

## 七个模型

DAG / CrossLinear / XLinears 继续使用原生 core，输入和目标维数由配置自动确定。
规则输入使用线性网格，默认24个月历史划为48点，间隔0.5个月：
历史位置为0、0.5、…、23.5个月；未来预测网格为24、24.5、25个月，共3点。
每月2个网格位置不代表2个真实观测。损失和评估仍对齐到未来原始观测时刻。
保留共享预计算缓存；48点与旧96点缓存自动隔离，无需删除旧缓存。
三个不规则基线和 TemporalTripleMPGNN 的原始历史观测不做此网格化。
`--seq-len 96` 可复现旧网格设置，`--small-model` 的诊断网格仍为8点。
48点实验使用独立的新训练结果，不加载96点模型 checkpoint。
DAG 无 X 时继续使用既有零占位通道，不包含任何未来观测信息。

t-PatchGNN / Hi-Patch / mTAND 使用原历史编码器与预测头，`fusion_mode=none`，
关闭外生插件及额外输出融合 MLP，mTAND 原有 KL 项保留。
这些是五变量原生预测基线，不再标为 `dag_mlp_linear`。

TemporalTripleMPGNN 使用原实现，全部变量进入 Y 分支。
有效消息交互为 Y→Y；X→X 无有效节点、X→Y 无有效来源、X 查询无有效 memory。
X→Y 空来源时仍保留原来的残差投影，不新增结构、不改成单图消融模型。
协议记录 active_mpgnn_message_branches、inactive_message_branches 和 fusion_fallback。
该实验不能验证含外生输入时的三路角色分工收益。

## 只运行三个规则模型（默认48点历史网格）

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_ushcn_all_targets_regular.sh --device cuda:2
```

只运行 DAG / CrossLinear / XLinears，三个 seed 共9次顺序训练；
五变量全部预测、无未来输入、batch=192。此入口强制选择三个规则模型。

## 运行全部七个模型

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_ushcn_all_targets.sh --device cuda:2
```

默认只运行 USHCN，七模型×seed2025/2026/2027，共21次顺序训练。
USHCN batch=192；六基线上限30轮，TemporalTripleMPGNN上限50轮，原早停保持。
`EPOCHS` 显式覆盖所有模型上限；`DRY_RUN=1` 只生成21份配置；`PROFILE_STEPS=5` 分段计时。
原训练学习率、模型宽度、patch等参数取自现有 USHCN 配置。

可通过 Python 入口选择部分模型或 seed，例如：

```bash
python -u scripts/run_ushcn_all_targets.py --device cuda:2 \
  --models TemporalTripleMPGNN --seeds 2025 2026 2027
```

新目录：`results/ushcn_all_targets_history_only/<时间戳_PID>/`，或通过 `RUN_DIR` 指定新目录。
每个seed/模型保留配置、日志、checkpoint、原始观测点预测及指标。
`summary_mean_std.json/csv` 汇总均值及样本标准差，并显式标记缺失或失败的seed。
五目标分数与原来的两目标分数不是同一评估范围，不能直接视为同任务下的提升/下降。

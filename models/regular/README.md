# 规则时序对比基线：DAG / CrossLinear / XLinears

本目录与不规则适配器 `models/exogenous/` 并列。规则模型只接收等间距
`[batch, time, channel]` 输入；`datasets/RegularGridDataset.py` 负责从现有窗口构造网格，
输出再插值回原始 Y 查询点。原有 `baseline/*_irregular` 不变。

## 结构与来源

- **DAG**：复用 `baseline/dag_irregular/vendor` 中固定版本的官方 TC/CC 双相关编码器、
  patch/attention、alpha 混合和 beta 辅助损失。原生使用历史及未来已知 X。
  来源：https://github.com/decisionintelligence/DAG ，版本见该目录 `PROVENANCE.json`。
- **CrossLinear**：复用 `baseline/crosslinear_irregular/vendor/model.py` 官方实现，保留
  Conv1d cross-correlation embedding、alpha/beta、patch embedding、位置参数与全局线性预测头。
  来源：https://github.com/mumiao2000/CrossLinear ，版本见该目录 `PROVENANCE.json`。
- **XLinears**：项目入口名，指官方 **XLinear**，不是另一个名为 XLinears 的论文模型。
  仅清理官方文件的行尾空白并补末尾换行，计算逻辑不变，保存于 `vendor/xlinear.py`；保留 temporal/variate sigmoid gating、
  global token、projection 和预测头。来源：https://github.com/Zaiwen/XLinear ，
  精确 commit、SHA256 见 `vendor/PROVENANCE.json`，MIT 许可随附。

CrossLinear/XLinear 的官方外生版本使用最后一列为单个 Y。因此多个 Y 时，按 packet 的
`target_ids` 顺序为每个 Y 建立独立官方 MS 核心，将其他历史 Y 和 X 放前面、本 Y 放最后。
这保留单目标原结构，代价是参数量随目标数增长；参数量写入结果。

CrossLinear/XLinear 原版不接收未来 X。默认 FullExo 使用显式附加的逐时刻两层 MLP：
`[所有 Y 的原模型预测, 对齐的未来 X] -> Linear -> ReLU -> Linear -> Y`。
结果记录 `future_extension=external pointwise MLP`，应报告为 **+FutureX-MLP** 变体。
`--native-history-only --mode HistExo` 可运行未经未来融合扩展的官方历史输入版本。
DAG 始终保留原生 TC/CC；NoExo 时关闭外生相关分支，内部零占位列仅用于原核心维度兼容。

## 规则化与信息可用性

每个原窗口独立处理，不跨记录、窗口或数据划分填充。设历史 H、预测 F、历史格数 L：
步长 Δ=H/L；历史格点 `kΔ (k=0..L-1)`；未来格点
`H+kΔ (k=0..ceil(F/Δ))`。额外右端格点用于覆盖原始查询的线性输出插值。
所有时间先减去当前窗口起点，保留数据原生时间单位与 record 起点语义。

输入统一采用 **LOCF（前值保持）**：只取格点时刻及之前的可用观测；相同时间值取均值；
首个观测之前填 0，单点保持，不反向填充。记录数据沿用原处理器的闭合末端规则；
processed 窗口沿用右端不包含规则。历史 Y/X 只来自预测起点之前的历史角色节点。
未来 Y 从不作为输入；填充值不生成监督标签，评价只使用原始有效 Y 掩码。

- **FullExo**：只允许配置声明的 `known_future_exogenous_var_ids` 的未来 X；
  这些变量的整段预测区间轨迹假定在预测起点已知。各未来格点按 LOCF 对齐，
  没有新值时使用同一窗口历史末值，没有任何先值时为 0。
- **HistExo**：删除所有真实未来 X，未来接口只能保持历史 X；适用于未来 X 不可获取的实验。
- **NoExo**：完全移除历史与未来 X；不让未来 X 进入输入或辅助损失。

FullExo 属于“预测起点已知未来协变量”的任务，因此 DAG 和全局预测头允许联合使用整段已知 X。
若 X 只能随时间到达，必须选 HistExo，不能把实际未来测量宣称为提前已知信息。
不使用规则化后的 Y 标签评分，也不对未来 Y 插值构造训练样本。

## 统一训练、数据划分和指标

入口复制现有 YAML 的数据处理器、变量角色、窗口、split 参数、scaler 和 batch size。
三模型使用完全相同的数据、Adam/学习率/调度器配置，seed 默认 **3407**。
不改变 split_seed（例如记录划分仍为原配置的 42），训练 seed 和划分 seed 分别记录。

训练与评价复用当前不规则 query baselines 的 **TPatchForecastTrainer**：
监督损失为真实 Y 查询上的变量宏平均 MSE；DAG 额外保留原始辅助损失；
验证集变量宏平均 MSE 选 checkpoint，测试只评分该 checkpoint。
MSE/MAE 为逐变量汇总全部有效查询后，再对有观测变量等权平均；RMSE 为宏平均 MSE 的平方根。
processed 数据使用训练窗口拟合的 MinMax；记录数据沿用源配置 TPatchInputScaler 的既有协议：
非 USHCN 在 seen=train+valid 记录上拟合、USHCN 使用已有预处理值，均不拟合 test。
此项是与现有不规则 query baseline 对齐，不能误报为所有数据都 train-only scaling。
processed 的指标空间也和当前 query baselines 一致，不等同于旧 `baseline/*_irregular`
使用的 DAG train-StandardScaler/窗口宏平均协议；不同协议结果不可直接混排。

每次必须给全新 output 目录。输出含生成的配置、运行日志、来源配置、代码 commit/dirty 状态、
checkpoint、scaler、预测/真值/有效 mask/变量 ID/窗口 ID、`metrics.json` 和
`evaluation_protocol.json`（包括规则网格、未来可用性和融合变体）。
默认模型宽度 d_model=64、d_ff=128（便于运行的统一配置，不是论文原始超参数）；
论文复现需另行报告与调整，不能将 smoke test 称为完整性能复现。

## 运行

从仓库根目录安装依赖：

```bash
python -m pip install -r requirements-regular.txt
```

四个记录数据集可分别选择 `activity/mimic/physionet/ushcn` 的现有配置：

```bash
python scripts/run_regular_baselines.py \
  --config config/TPatchQueryFusion/tpatch/activity.yaml \
  --data-root ./data/tpatch-data --output ./results/regular_activity_001 \
  --device cuda:1
```

DIST（保留该配置原有 batch_size=1）：

```bash
python scripts/run_regular_baselines.py \
  --config config/TPatchQueryFusion/processed/DIST.yaml \
  --data ./data/processed/DIST.npz --output ./results/regular_dist_001 \
  --device cuda:1 --seed 3407
```

查看计划（无需数据文件或 GPU），以及原版历史输入消融：

```bash
python scripts/run_regular_baselines.py \
  --config config/TPatchQueryFusion/tpatch/activity.yaml \
  --output ./results/regular_plan_001 --device cuda:1 --plan-only
python scripts/run_regular_baselines.py \
  --config config/TPatchQueryFusion/tpatch/activity.yaml \
  --output ./results/regular_native_001 --device cuda:1 \
  --models CrossLinear XLinears --mode HistExo --native-history-only
python -m pytest tests/test_regular_baselines.py -q
```

只有显式传入 `--batch-size` 才覆盖 batch size；`--small-model` 只缩小模型，不改 batch。
完整实验使用默认训练轮数，诊断可显式给 `--epochs 1 --small-model --max-samples-per-split 2`。

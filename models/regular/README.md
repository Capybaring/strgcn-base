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

默认输入采用 **LOCF（前值保持，`--interpolation locf`）**：只取格点时刻及之前的可用观测；相同时间值取均值；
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

## 四个记录数据集的线性插值

增加 `--interpolation linear`，对 **physionet、mimic、ushcn、activity** 使用同一套
窗口内线性输入插值。默认仍为 `locf`，已有实验命令行为不变。

- 历史 Y/X：只用当前记录、当前窗口、预测起点之前的有效观测。按真实时间距离加权，
  不按数组下标加权；相同时间的有效值取均值。
- FullExo 未来 X：只用同窗口历史 X 及已声明提前可知的未来 X 插值。
  线性插值可能使用格点之后的已知 X；前提仍是整段已知轨迹在预测起点可获取。
- HistExo：不使用任何真实未来 X，只把历史 X 的末值延伸到预测区间。
- 两端超出已选观测范围时保持端点值；单个有效观测保持常数；整列无观测填 0。
  缺失观测不成为插值端点。线性模式可用较晚的历史观测补较早的历史格点，
  是在预测起点对已知历史做离线规则化，不是逐观测到达的在线因果插值。
- 未来 Y 不参与输入插值；原始 Y 标签及其掩码保持不变。数据划分、scaler、batch size、
  seed、窗口长度、评价器均保持原协议。插值在加载 batch 时进行，不改写 `.pt`/`.npz` 文件，
  无需事先生成四份插值数据。

在仓库根目录运行下面命令，将依次运行 **4 数据集 × 3 模型 = 12 个实验**：

```bash
python -m pip install -r requirements-regular.txt
bash scripts/run_regular_linear_all.sh
```

脚本默认数据根目录为 `./data/tpatch-data`，可通过 `TPATCH_DATA_ROOT` 修改；该目录包含四个数据集子目录。
例如：

```bash
TPATCH_DATA_ROOT=/path/to/tpatch-data bash scripts/run_regular_linear_all.sh --device cuda:1
```

支持通过 `RUN_ROOT` 指定新的结果根目录、`PYTHON` 指定 Python。额外命令行参数传给 Python 入口；
例如 `bash scripts/run_regular_linear_all.sh --plan-only` 只生成配置，不启动训练。
每个数据集的三个模型结果分开保存到
`results/regular_linear_<时间戳>_<进程号>/<数据集>/<模型>/`，训练日志为各模型的 `run.log`。
源配置的 batch size 为 physionet/mimic/activity=32、ushcn=192，命令均不覆盖。默认 `seq_len=96`、训练最多 30 轮，
保留验证集提前停止。修改实验目录名即可重新运行。只验证生成配置可追加 `--plan-only`。
若未来 X 无法提前获取，运行 `bash scripts/run_regular_linear_all.sh --mode HistExo`。

## 输出网格与未来真实点对齐

三个模型都强制执行第二步线性插值，与 `--interpolation` 的输入插值选择独立：

`原始历史观测 → 规则输入网格 → 模型预测的规则未来网格 → 原始未来 Y 查询时间 → MSE`

对未来查询时刻 t，找到包围它的预测格点 t_left、t_right，按真实时间比例计算：
`y_hat(t) = (1-w)*y_hat_left + w*y_hat_right`，
`w = (t-t_left)/(t_right-t_left)`。查询恰好落在格点时直接取该点预测。
未来预测网格包含用于覆盖最后一个查询的右端格点，不需要把查询四舍五入到最近格点。
超出预测网格的有效查询会报错，避免静默错位。

这一步在模型 forward 内执行，**训练损失、验证选 checkpoint 和测试指标**全部使用对齐后的预测，
梯度通过线性权重回传给两侧格点。只对原始有效未来 Y 查询计算误差；不插值真实未来 Y，
不对补出来的规则 Y 标签计算 MSE，不按序号拼接预测与标签。多个 Y 按原 variable ID 映射，
MSE 仍为项目已有的逐变量宏平均。`evaluation_protocol.json` 的 `regular_grid` 明确记录
输入插值方式、`prediction_interpolation=linear` 和 `metric_alignment`。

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

## 执行优化（不改基础模型）

规则网格预测到原始 Y 查询时间的映射已改为批量索引，保留目标变量顺序、线性插值、
端点处理、mask 和梯度语义。位置越界检查由逐样本/变量改为一次批量检查。
目标列映射为非持久 buffer，不增加参数，不改变旧 checkpoint 的 state_dict。
DAG 原生 core、CrossLinear/XLinears 每目标独立 core、未来融合 MLP、损失和 batch 不变。

`RegularGridDataset` 默认 `cache_grid: true`。现在按以下顺序执行：

1. 按原协议划分数据并完成输入归一化。
2. 在模型构造和训练前，一次性准备 train / valid / test 三个 split 的规则网格。
3. 同时生成输出插值的左右索引、系数和目标 mask，并在 CPU 检查查询范围。
4. 保存磁盘缓存；训练从第一个 epoch 起只读取预计算结果。

默认缓存目录为仓库根目录的 `cache/regular_grid_v2/`（已被 git 忽略）。
文件按 split、完整数据内容（包括实际划分、输入值和归一化统计）、变量身份/顺序、
X 可用性、插值方式、网格设置和实现版本计算指纹。
缓存不包含模型/优化器参数，也不依赖模型名或训练 seed；因此相同输入设置下，
DAG / CrossLinear / XLinears 及不同训练 seed 共享同一份预处理结果。
改变数据划分或输入设置会自动生成新缓存，train / valid / test 分开保存。
并行 seed 通过文件锁协调构建，临时文件完成后原子替换，避免读取半写入结果。

运行日志 `REGULAR_GRID_CACHE built` 表示新生成，`loaded` 表示复用。
三份缓存准备日志出现在 `Start training.` 之前，耗时单独记录在
`metrics.json` 的 `protocol.regular_grid.cache_preparation` 中。
新运行仍要读取数据、拟合原协议下的 scaler、校验数据指纹并加载缓存；
不是完全零启动开销，但不会重新插值。

```bash
python scripts/run_regular_baselines.py \
  --config config/TPatchQueryFusion/tpatch/mimic.yaml \
  --data-root ./data/tpatch-data --output ./results/regular_mimic_precomputed \
  --models DAG CrossLinear XLinears --interpolation linear --device cuda:2
```

可用 `--grid-cache-dir /path/to/shared/cache` 指定共享缓存目录，或在 YAML 的
`data_config.dataset_params.grid_cache_dir` 中设置。六基线 multi-seed 入口无需更改命令，
规则模型自动使用默认共享目录。

MIMIC 全部 split 的 float32 历史/未来网格约占 1.12 GiB，此外还有查询位置、
索引、系数、mask 及字典开销；磁盘和 CPU 内存均需容纳这些数据。
缓存载入后保存在 CPU 内存。默认 worker 数不变；多 worker 会增加内存需求。
磁盘缓存保存静态输入和时间几何，不保存预测；每步仍将当前预测按预计算系数对齐后计算原损失。

内存或磁盘紧张时可在 YAML 中设置 `cache_grid: false`，或添加 `--no-grid-cache`，
恢复每 batch 的输入生成（仍使用批量输出插值）。`clear_grid_cache()` 仅清理当前实例的内存，
不会删除共享磁盘文件。直接构造 Dataset 的调用者可显式调用 `prepare_grid_cache()`。
不调用该方法时仍兼容按需缓存方式。
本次不改变 AMP、batch、worker 数、早停或基础模型结构。

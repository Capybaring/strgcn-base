# STRGCN

## 新实验入口

六个 baseline 保留原生预测头。运行 `python scripts/run_post_head_baselines.py --device cuda:1 --batch-size 32 --epochs 50`，默认四个数据集、五个 seed、FullExo。DAG 按原生 FullExo 使用规则化的已知未来 X，保留 TC/CC 辅助损失。其余五个 baseline 只查询原始的已知未来 X，通过 `s <= t` 的注意力输出残差修正。规则模型将原生网格预测线性对齐到原始 Y 查询时刻，mTAN 保留原生 KL。结果写入 `results/post_head_baselines`。

工业数据的历史和预测窗口可以分别设置，例如 `--dist-window 600 600 --ghl-window 600 600`，单位为秒。

批量实验默认跳过明确的OOM失败，记录日志/失败状态后继续后续模型、数据集和seed；不自动修改batch size。普通错误与用户中断不作为OOM吞掉。只含OOM失败的队列返回0，但缺seed仍标记不完整。[覆盖入口与结果检查](docs/OOM_CONTINUATION_zh.md)。

三个规则 backbone 接统一查询解码器和预测头，仅 FullExo、不跑自己的模型：
`python scripts/run_regular_shared_query.py --device cuda:1 --batch-size 32 --epochs 50`。
四数据集、五seed，共60次。MIMIC为24→24；历史规则网格按训练集非空动态变量平均观测数拟合，训练前缓存；直接预测原始Y查询，无预测值插值。DAG原生辅助损失及旧入口保留。[数据路径与完整命令](docs/REGULAR_SHARED_QUERY_zh.md)。

四个 backbone 共用当前模型的两阶段查询 attention 和预测 MLP，仅 FullExo：
`python scripts/run_shared_query_backbones.py --device cuda:1 --batch-size 32 --epochs 50`。
默认 PhysioNet、MIMIC（24→24）、DIST 六块、随机丢弃 GHL，五 seed，含自己的模型共80次。数据/标签/预测损失/优化设置及查询头初始化统一；三个基线不加三路MPGNN。按实验约定允许backbone间接信息路径，仅约束查询直接读边。mTAN保留原生KL正则（系数0.001），总损失为预测MSE+加权KL。详见[数据位置、实验边界和命令](docs/SHARED_QUERY_BACKBONES_zh.md)。

当前MIMIC入口默认启用严格可复现设置：训练/验证/测试使用确定性算法，加载器随机流独立，并记录实际环境、源码与最佳权重指纹。模型结构不变；结果目录带`_strict`。[严格复现与重复检查](docs/STRICT_REPRODUCIBILITY_zh.md)。

当前版本已撤销外生查询中的结构参考：三路 MPGNN 保留变量门控、状态与时间差节点门控及两级均值；先查询历史 Y，再以原始 attention 查询可用 X，查询不再复用融合门控。旧 relation_attention 和 hierarchical_query 脚本兼容运行此版本；旧 `--query-aggregation relation_attention` 参数需要删除或改为 `node_attention`。

MIMIC 24小时历史→24小时预测，仅当前三路分层门控均值 TemporalTripleMPGNN：
`bash scripts/run_mimic_24h24h_hierarchical_mean.sh --device cuda:0 --batch-size 32 --epochs 50`。
默认 FullExo／NoExo、五个 seed（2024–2028），共10次顺序训练；读取原始不规则医疗数据，详见 [说明](docs/MIMIC_24H24H_HIERARCHICAL_MEAN_zh.md)。

离线插值数据的六基线、四数据集、五 seed、FullExo 实验（120次）：
`python scripts/run_prepared_linear.py --data-root /path/to/prepared_linear --device cuda:2 --batch-size 32`。
读取已生成的规则网格和原始查询 X，医疗保持 seen-record MinMax，工业保持训练集 MinMax。[数据目录与运行说明](docs/PREPARED_LINEAR_EXPERIMENTS_zh.md)。

四个不规则外生数据集统一协议（PhysioNet、MIMIC、DIST、GHL）：
`python scripts/run_four_datasets.py --data-root /path/to/tpatch-data --device cuda:2 --jobs 1`。
默认六个 baseline、五个 seed（2024–2028）、120 次训练；GHL 为6个 PV+5个 OP，真实零值保留，MIMIC 12→36小时并恢复全部96个变量；DIST 和 GHL 默认使用 10 个时间块，块内按训练、验证、测试顺序划分为 60%/20%/20%。DIST 600→150秒，GHL 60→15秒，规则网格间隔分别为15秒、1秒。详见 [数据协议与 GHL 准备](docs/FOUR_DATASET_PROTOCOL_zh.md)。


变量优先、节点提取的三路分层门控均值 MPGNN，MIMIC 12→36：
`bash scripts/run_mimic_12h36h_hierarchical_mean.sh --device cuda:2`。
目标状态与时间差参与节点门控，按节点数/变量数求两级均值；默认 FullExo 三个 seed，加 `--compare-exogenous` 同时跑 NoExo，详见 [说明](docs/HIERARCHICAL_MEAN_MPGNN_zh.md)。

MIMIC 12小时历史→36小时预测，只跑自己的三路 attention MPGNN：
`bash scripts/run_mimic_12h36h_three_attention.sh --device cuda:2`。
X-X、Y-Y、历史X→历史Y均为 attention 聚合，FullExo、三个 seed，共3次顺序训练，详见 [说明](docs/MIMIC_THREE_ATTENTION_MPGNN_zh.md)。

MIMIC 12小时历史→36小时预测，六个基线：
`bash scripts/run_mimic_12h36h_six_baselines.sh --device cuda:2`。
默认 FullExo、五个 seed（2024–2028），共30次顺序训练；加 `--compare-exogenous` 同时跑 NoExo，详见 [说明](docs/MIMIC_12H36H_SIX_BASELINES_zh.md)。

MIMIC 12小时历史→36小时预测，原始三路均值 MPGNN 的外生变量对比：
`bash scripts/run_mimic_12h36h_exogenous.sh --device cuda:2`。
固定 FullExo／NoExo 两组、三个 seed，共6次顺序训练，详见 [说明](docs/MIMIC_12H36H_EXOGENOUS_zh.md)。

USHCN 全五变量、只跑三个规则模型（默认48点历史网格）：
`bash scripts/run_ushcn_all_targets_regular.sh --device cuda:2`，三seed共9次训练。

USHCN 五变量全部预测、仅历史输入（六基线 + TemporalTripleMPGNN）：
`bash scripts/run_ushcn_all_targets.sh --device cuda:2`。
独立协议和结果目录，三seed共21次顺序训练，详见 [说明](docs/USHCN_ALL_TARGETS_zh.md)。

全变量单图 MPGNN 消融（替换角色感知三路交互）：
`bash scripts/run_temporal_joint_mpgnn_multiseed.sh records --device cuda:2`。
保留变量内 temporal attention 和查询端，图内不区分 X/Y、无角色嵌入；详见 [说明](docs/TEMPORAL_JOINT_MPGNN_zh.md)。

新增 temporal attention 后接 X-X/Y-Y/X-Y 三路均值 MPGNN：
`bash scripts/run_temporal_triple_mpgnn_multiseed.sh records --device cuda:2`。
三个seed、四数据集、JOBS=1、USHCN batch=192，详见 [说明](docs/TEMPORAL_TRIPLE_MPGNN_zh.md)。

仅将 TemporalTripleMPGNN 的历史 X→历史 Y 改成 attention 聚合：
`FUSION_AGGREGATION=attention bash scripts/run_temporal_triple_mpgnn_multiseed.sh records --device cuda:2`。
X-X、Y-Y 继续均值聚合，消息/更新 MLP、残差和预测端保持原样；默认仍是均值版本。

变量内 temporal attention（数值投影＋时间编码），后拼接变量嵌入进入均值 MPGNN：
`bash scripts/run_temporal_attention_mpgnn_multiseed.sh records --device cuda:2`。
默认 seed=2025/2026/2027、JOBS=1、50轮，USHCN batch=192。

一次顺序跑完新模型四数据集，再跑六基线除Activity外三数据集：
`python -u scripts/run_temporal_then_six.py --device cuda:2 --data-root /home/ybhuo/hq/STRGCN/data/tpatch-data`。
详见 [模型、公式、顺序实验与效率说明](docs/TEMPORAL_ATTENTION_MPGNN_zh.md)。

TTCN 实验分支：`bash scripts/run_ttcn_mpgnn_multiseed.sh records --device cuda:0`。
X/Y 同变量因果 TTCN 特征编码＋原均值 MPGNN 融合＋原查询，seed=2025/2026/2027；USHCN batch=192。
这是 t-PatchGNN TTCN 的因果观测点适配，详见 [实现与边界](docs/TTCN_MPGNN_zh.md)。

## 三路 MPGNN 对照版本

当前模型和三个不规则基线默认 USHCN batch size=192，其它三个记录数据集为32。
批量命令不再统一设置 `BATCH_SIZE=32`；已导出该变量时先 `unset BATCH_SIZE`。

六个原有基线的三 seed 统一入口：`bash scripts/run_six_baselines_multiseed.sh records --device cuda:2`。沿用规则线性插值与不规则 `dag_mlp_linear`，仅新增 seed=2025/2026/2027 调度和汇总；USHCN batch=192。保留原模型训练超参数及轮数，详见 [说明](docs/SIX_BASELINES_MULTISEED_zh.md)。

恢复 attention 时间衰减偏置的三 seed 入口：`bash scripts/run_causal_graph_mpgnn_decay_multiseed.sh records --device cuda:2`。仅在特征 attention 分数中添加 `-softplus(rate)*时间差`，融合仍为均值 MPGNN，USHCN batch=192，seed=2025/2026/2027。详见 [说明](docs/CAUSAL_GRAPH_MPGNN_zh.md#恢复-attention-时间衰减偏置三个-seed)。

新增双路 attention＋均值 MPGNN 多 seed 入口：`bash scripts/run_causal_graph_mpgnn_multiseed.sh records --device cuda:2`，固定训练 seed=2025/2026/2027，默认三进程并行，USHCN batch=192、其它=32；关闭 DCF/时间衰减，保留原时间约束和查询。详见 [说明](docs/CAUSAL_GRAPH_MPGNN_zh.md#双路-attention均值-mpgnn三-seed-并行实验)。

新增三路均值 MPGNN 多 seed 入口：`bash scripts/run_triple_mpgnn_multiseed.sh records --device cuda:2`，固定训练 seed=2025/2026/2027，默认三进程并行，USHCN batch=192、其它=32；保存各 seed 结果和均值/标准差。详见 [多 seed 说明](docs/TRIPLE_MPGNN_zh.md#三路均值-mpgnn202520262027-多-seed-实验)。

TripleMPGNN 新增仅融合层 attention 聚合消融：`FUSION_AGGREGATION=attention`；保留消息/更新 MLP 和两路均值特征 MPGNN，详见 [说明](docs/TRIPLE_MPGNN_zh.md#仅替换融合聚合权重的-attention-消融)。原均值入口默认不变。

新增 TripleMPGNN：X、Y 两路特征图注意力替换为各自独立的因果 MPGNN，
保留历史 X→历史 Y 的融合 MPGNN；预测端的两次查询注意力不变。
默认关闭 DCF 和时间衰减，默认跑四个数据集、最多50轮、保留早停。

```bash
INPUT_MODE=FullExo LAG_DCF=0 bash scripts/run_triple_mpgnn.sh records --device cuda:2
```

详情见 [结构与运行命令](docs/TRIPLE_MPGNN_zh.md)。原模型和入口保留。

## 当前方案：CausalGraphMPGNN（无 GRU、经典 DCF 滞后估计）

当前默认 `LAG_DCF=1 TIME_DECAY=0`：以无时间衰减版本为基础，用经典 DCF 从历史原始标量
估计每个样本一张变量级 X→Y 滞后时间矩阵，辅助 MPGNN 优先聚合时间差接近该滞后的来源。
保留时间编码和直接因果掩码，不恢复独立时序图、Q/K 时序拼接或消息时间衰减。
`LAG_DCF=0` 恢复 `8a9978a` / `fe98f8a` 的无时间衰减对照。
X/Y 两路分别采用因果图注意力；随后仅用不晚于接收节点的历史 X 向历史 Y 做
定向 MPGNN 聚合，采用节点消息 MLP、DCF 滞后对齐加权均值和残差 MLP 更新。未来查询先读 Y，再读
截至目标时刻可见的历史/已知未来 X。默认最多50轮，早停保留；矩阵元素是滞后时间，不是神经关系强度。

```bash
LAG_DCF=1 TIME_DECAY=0 PROFILE_STEPS=5 bash scripts/run_causal_graph_mpgnn.sh --device cuda:2
```

数据和指标协议保持原设置，结果写入独立目录。详见 [结构、效率和主目录命令](docs/CAUSAL_GRAPH_MPGNN_zh.md)。
DCF 公式、矩阵诊断接口、分箱参数和回退规则见 [DCF 滞后估计说明](docs/DCF_LAG_MPGNN_zh.md)。
默认依次运行 Activity、MIMIC、PhysioNet、USHCN，最多50轮并保留早停。


### DAG-style MLP fusion with linearly aligned future covariates

`dag_mlp_linear` feeds historical X/Y to the native backbone, aligns known X to
forecast query times by linear interpolation, then fuses the Y predictions and
aligned X using the existing two-layer output MLP. Future X never enters the
backbone; only Y is supervised (native mTAND KL retained). See the
[interpolation rules and run guide (中文)](docs/DAG_MLP_LINEAR_zh.md).

```bash
bash scripts/run_dag_mlp_linear.sh all records --device cuda:0
```

### Native backbones with known future X and output-time X→Y restriction

The `native_future` variant feeds historical Y/X and known future X observations
to t-PatchGNN, Hi-Patch and mTAND, with Y-only forecast supervision. For each
output Y(t), raw X inputs after t are excluded before native encoding, including
indirect information paths; original internal interactions and prediction heads
are retained. Queries sharing an X prefix reuse an encoding. See the
[implementation and run guide (中文)](docs/NATIVE_FUTURE_BACKBONES_zh.md).

```bash
bash scripts/run_native_future_backbones.sh all records --device cuda:0
```

This runs the three backbones on the four record datasets, excluding DIST.

### Joint Graph Transformer: selected graph and known future X

The restored MLP/mean + R + S fast observation model uses
`INPUT_MODE=NoExo BATCH_SIZE=32 bash scripts/run_mlp_r_graph.sh records --device cuda:2`
to add the Y-history-only control to existing FullExo results. Omit INPUT_MODE
to run every FullExo dataset first, followed by every NoExo dataset.
See the [restored model and ablation guide (中文)](docs/MLP_R_GRAPH_zh.md).

For the TCN + dynamic-S-only variant with the fast observation decoder, run
`BATCH_SIZE=32 bash scripts/run_tcn_s_graph.sh records --device cuda:2`.
This completes all four FullExo datasets before all four NoExo datasets.
It replaces the pre-graph MLP/mean summary with a shared causal TCN and last-valid
readout, removes static variable bias R, and retains node identities, S and Top-K.
See the [TCN variant and comparison guide (中文)](docs/TCN_S_GRAPH_zh.md).

`JointGraphTransformer` v4 retains value/time/variable node encoding, forms a
window-specific X-by-Y association matrix from mean-pooled node MLP features,
and selects Top-K exogenous variables per endogenous variable (default K=2).
Graph attention retains variable bias and direct time masks, removes the extra
time bias, and adds a differentiable association score. Final observation states
are mean-pooled per variable; target queries reuse the selection and scores.
Declared known future X is enabled by default, matching the FullExo availability
of the regular and irregular-MLP baselines. Future Y values are never inputs.
Window-level selection and whole known-X summaries do not imply strict node-level
causality or causal discovery. See the [v4 equations and run guide (中文)](docs/SELECTED_JOINT_GRAPH_zh.md).

```bash
BATCH_SIZE=32 TOP_K=2 bash scripts/run_joint_graph_transformer.sh records --device cuda:1
```

Decoder-only ablation (same selected encoder and FullExo inputs):
`DECODER_MODE=observation BATCH_SIZE=32 TOP_K=2 bash scripts/run_joint_graph_transformer.sh records --device cuda:2`.
Queries read all encoded observations directly, without post-graph pooling,
association bias or decoder Top-K filtering. Defaults remain unchanged; outputs
use a separate `results/joint_graph_observation_decoder/` timestamp directory.

Optional historical masked mean/std RevIN (disabled by default):

```bash
USE_REVIN=1 BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh all --device cuda:0
```

Statistics use each sample/variable's valid history only; predictions are
denormalized after the MLP, before the existing loss and evaluation pipeline.

### VoroDGT: simplified absolute-density plugin

The new `vorodgt` variant matches the simplified model diagram:
`d_i = phi(ordered_absolute_density_i)` and `b_ij = eta([d_i, existing_variable_embedding_j])`.
It uses two star graph blocks, no density reference calibration or relative-density
features. The older `voronoi_star` variant retains its previous meaning and results.
See the [new algorithm and launch guide (中文)](docs/VORODGT_zh.md).

```bash
COMPARE=1 BATCH_SIZE=32 bash scripts/run_vorodgt_query_fusion.sh all all --device cuda:1
```

The code for **STRGCN: Capturing Asynchronous Spatio-Temporal Dependencies in Irregular Multivariate Time Series**


## Model Overview
<p align="center">
  <img src="./figs/main.png" alt="STRGCN overview" width="95%">
</p>

## Main Exp
<p align="center">
  <img src="./figs/STRGCN_exp.png" alt="Main Exp" width="95%">
</p>
Comprehensive experiments on four forecasting and four classification benchmarks demonstrate that STRGCN achieves state-of-the-art accuracy with competitive computational and memory efficiency.


## Environment

```bash
conda create -n strgcn python=3.12 -y
conda activate strgcn

# Example: CUDA 12.5 wheels (pick the one that matches your system)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu125

# Other dependencies
pip install -r requirements.txt
```

## Datasets & Preprocessing

To keep things consistent and reproducible, **we use the same data preparation pipeline as Hi-Patch**.
Please follow their instructions to download and preprocess datasets:

* Hi-Patch repository: [https://github.com/easonLuo2001/Hi-Patch](https://github.com/easonLuo2001/Hi-Patch)


> **Note:** Any licenses/credentials required by the original datasets (e.g., MIMIC-III ) still apply. Obtain access through the official channels before running Hi-Patch preprocessing.

## Quick Start


### Forecasting

```bash
bash scripts/STRGCN_fcst_Physionet2012.sh
bash scripts/STRGCN_fcst_MIMIC3.sh
bash scripts/STRGCN_fcst_Activity.sh
bash scripts/STRGCN_fcst_USHCN.sh
```

### Classification

```bash
bash scripts/STRGCN_cls_Physionet.sh
bash scripts/STRGCN_cls_MIMIC3.sh
bash scripts/STRGCN_cls_P12.sh
bash scripts/STRGCN_cls_P19.sh
```

## Ex-En baseline (single observation graph)

The new `ExEn` model retains STRGCN's value/time encoders, source low-rank
convolution, learned time/variable relations and linear prediction head, with
explicit node roles and three directed relation masks. It does not use Sandwich
or hypernodes. See [implementation and run guide (中文)](docs/EXEN_BASELINE_zh.md)
for data roles, target-leakage tests, inference and configuration details.

```bash
pip install -r requirements-exen.txt
python -m pytest -q tests/test_exen.py
python examples/make_exen_demo.py
python main.py --config_path config/ExEn/ExEn_npz.yaml \
  --model_save_dir_path model_states/exen_demo \
  --result_save_dir_path results/exen_demo
```

To use the supplied `processed` folder directly, place it at `data/processed/`
and use `config/ExEn/processed/BE.yaml` (or another dataset's YAML).
**All raw zeros are treated as missing** in this adapter, combined with the
archive mask. See [processed-data and conda guide (中文)](docs/EXEN_PROCESSED_zh.md).

Processed-data runs now select checkpoints by DAG `mse_norm` in an independent
train-only StandardScaler space, and report raw-unit metrics separately. See
[metric spaces and DAG parity (中文)](docs/DAG_EVALUATION_zh.md).

DIST now defaults to streamed CSR legal-edge relations. See
[sparse backend, execution and benchmarks (中文)](docs/SPARSE_RELATIONS_zh.md).

Processed datasets default to all known future exogenous observations
(`known_future_exogenous_var_ids: all`). Set `[]` for a history-only ablation.
Run all datasets except DIST, writing to separate known-future output directories:

```bash
bash scripts/run_exen_future_except_dist.sh
# With an available CUDA-enabled PyTorch environment:
DEVICE=cuda:0 bash scripts/run_exen_future_except_dist.sh
```

For a matched Y-history-only ablation (removes both historical and future X),
add `--no-exogenous` to `main.py`, or run:

```bash
DEVICE=cuda:0 bash scripts/run_exen_no_exogenous_except_dist.sh
```

See [input ablations and their interpretation (中文)](docs/EXOGENOUS_ABLATION_zh.md).

## STRGCNDirect: joint relations without Sandwich

For a role-free control, `STRGCNDirect` applies the original middle-stage joint
time/variable relation and low-rank Chebyshev convolution directly to observation
nodes. It includes known future inputs, excludes query nodes as message sources,
and removes Sandwich and hypernode aggregation. ExEn experiments stay separate.
See [formulas, data and run guide (中文)](docs/STRGCN_DIRECT_zh.md).

```bash
# All 12 non-DIST datasets, with CUDA-enabled PyTorch:
DEVICE=cuda:0 bash scripts/run_strgcn_direct.sh
# Include DIST after checking its history/forecast lengths:
INCLUDE_DIST=1 DEVICE=cuda:0 bash scripts/run_strgcn_direct.sh
```

For the matched input ablation with the **same STRGCNDirect backbone**, remove
both historical and future exogenous inputs (12 non-DIST datasets):

```bash
DEVICE=cuda:0 bash scripts/run_strgcn_direct_no_exogenous.sh
```

Results go to `results/strgcn_direct_no_exogenous/`; compare with
`results/strgcn_direct_known_future/` in the same DAG standardized metric space.

## ExEnAligned: ExEn roles/stages with the same STRGCN operator

`ExEnAligned` retains the original role/status embeddings, three relation masks
and 2 temporal + 1 X-to-Y stages, while aligning the variable logit scale,
Chebyshev T0/T1 convolution, receiver-side factors and per-layer time features
with STRGCNDirect. See [operator alignment and both input modes (中文)](docs/EXEN_ALIGNED_zh.md).

```bash
# Both commands default to all 12 non-DIST datasets, using separate directories:
DEVICE=cuda:0 bash scripts/run_exen_aligned.sh
DEVICE=cuda:0 bash scripts/run_exen_aligned_no_exogenous.sh
```

## ExEnGraphTransformer: content attention with graph biases

The new model keeps ExEn's inputs, roles, causal masks, staged propagation and DAG
evaluation, replacing graph convolution with multi-head attention and FFN.
Time/variable biases are encoded in augmented Q/K; grouped SDPA avoids CSR
graph operations. See [Graphormer background, formulas and run guide (中文)](docs/EXEN_GRAPH_TRANSFORMER_zh.md).

```bash
DEVICE=cuda:0 bash scripts/run_exen_graph_transformer.sh
DEVICE=cuda:0 bash scripts/run_exen_graph_transformer_no_exogenous.sh
```

Current dataset configs use 4 temporal layers + 1 within-role variable layer + 3 X→Y layers, 4 heads,
hidden dimension 32 and dropout 0.3 (attention dropout remains 0).
Both runners exclude DIST by default and use separate output directories.
Set `ATTENTION_DTYPE=auto` for BF16/FP16 CUDA attention; the default is FP32.


## 对比实验基线

独立对比方法统一放在 [`baseline/`](baseline/README.md) 目录。已包含 [DAG](baseline/dag_irregular/README.md)、[TimeXer](baseline/timexer_irregular/README.md) 和 [CrossLinear](baseline/crosslinear_irregular/README.md)，提供 FullExo 和 Y-only NoExo 两种模式。TimeXer 与 CrossLinear 的全数据集有外生实验可运行 `bash baseline/run_full_exo.sh`。

## t-PatchGNN record-based supplementary experiments

Put the four processed datasets under `data/tpatch-data/{mimic,physionet,activity,ushcn}/processed/`.
The new adapter splits source records before constructing record-local tasks, pads
ragged observations per batch, and uses the supplied oracle future-X role indices.
Clinical tasks are 24h→24h, Activity 3s→1s, and USHCN 24 months→1 month.
See [task definitions, roles and run guide (中文)](docs/TPATCH_ORACLE_zh.md).

```bash
DEVICE=cuda:0 bash scripts/run_tpatch_oracle.sh
NO_EXOGENOUS=1 DEVICE=cuda:0 bash scripts/run_tpatch_oracle.sh
# Also supports MODEL=ExEn, ExEnAligned, or STRGCNDirect.
```

The tpatch configs now use the official batch sizes (32; USHCN 192) and
`TPatchForecastTrainer`: per-variable masked MSE/MAE over the full evaluation
set, followed by an equal-variable mean. Scores use upstream MinMax/preprocessed
spaces rather than DAG StandardScaler scores. ExEnGraphTransformer batches legal
attention groups on the CPU-built relation plan; its 4+3 layers stay unchanged.
The runner writes separate `tpatch_v2` directories. See the guide above before
comparing new and old metrics.

## Original patch backbones with DAG-style future-X fusion

The new `TPatchGNNFusion` and `HiPatchFusion` baselines retain their published
historical backbones and add the same two-layer, 64-hidden MLP Fusion used by DAG.
They use the current tpatch record splits, role indices and variable-macro metrics.
See [setup, modes, source versions and comparison scope](baseline/patch_fusion/README.md).

```bash
pip install -r baseline/patch_fusion/requirements.txt
DEVICE=cuda:0 bash scripts/run_patch_fusion.sh
BACKBONE=tpatchgnn DEVICE=cuda:0 bash scripts/run_patch_fusion.sh activity
BACKBONE=hipatch MODE=NoExo DEVICE=cuda:0 bash scripts/run_patch_fusion.sh activity
```

## DIST with variable-macro evaluation

ExEnGraphTransformer, TPatchGNNFusion and HiPatchFusion now support DIST with train-only MinMax and global variable-macro MSE/MAE/RMSE. Run all three with `DEVICE=cuda:0 bash scripts/run_dist.sh`. See [DIST instructions](docs/DIST_FORECAST_zh.md) for individual models and FullExo/HistExo/NoExo modes. Other processed datasets retain their existing evaluation configs.

Within-role X→X and Y→Y attention can be ablated independently. See [module controls](docs/WITHIN_VARIABLE_ATTENTION_zh.md).

## Direction B: reusable query-feature exogenous fusion

`TPatchQueryFusion` and `HiPatchQueryFusion` retain their historical encoders and
original decoders, with a shared V1 cross-time XY attention plugin and V2
history-conditioned lag transfer. Isolated configs, the experiment matrix,
protocol differences and validation limits are documented in
[方向 B 实施说明](docs/DIRECTION_B_zh.md). Existing MLP baselines are retained.

Run one experiment on GPU 0 with the existing `data/tpatch-data` directory:

```bash
bash scripts/run_query_fusion.sh                         # t-PatchGNN / Activity / base
bash scripts/run_query_fusion.sh tpatchgnn activity v1   # one V1 experiment
bash scripts/run_query_fusion.sh hipatch ushcn v2        # one Hi-Patch / USHCN / V2 experiment
```

Choose one command per run. The shell entry always uses one fixed seed (3407),
streams progress to the terminal, and creates a fresh result directory.

mTAN/mTAND is also supported through its official variational encoder/decoder,
adapted to future forecasting with shared query-level fusion:

```bash
bash scripts/run_query_fusion.sh mtand activity v1
bash scripts/run_mtand_base_mlp_v1.sh  # four datasets x base/mlp/v1, 12 sequential runs
```

See [mTAN provenance, objective, and interface](baseline/mtan/README.md). This is a
forecasting adaptation, not a reproduction of the original interpolation scores.

`irgraph` adds an X Graph Transformer with a mathematically centered gap-node
residual and directional density in attention. The added sampling terms vanish
on each variable's regular grid, including boundaries. Existing variants remain
available. All supplied X, including future X, are visible. See
[数学定义、消融与运行说明](docs/IRREGULAR_GRAPH_TRANSFORMER_zh.md).

```bash
bash scripts/run_irgraph_query_fusion.sh --device cuda:1  # 3 backbones x 5 datasets
bash scripts/run_query_fusion.sh hipatch mimic irgraph --device cuda:1
COMPARE=1 bash scripts/run_irgraph_query_fusion.sh hipatch physionet --device cuda:1
```

`voronoi` uses analytic Voronoi node density and adds an independent
`-gamma * (s_i - s_j)^2` attention relation, where `s=log(mean_gap*rho)`.
It has no gap-node MLP or density Q/K/XY injection. Legacy `irgraph` stays
available under its original name. See the [density formulas and protocol](docs/VORONOI_DENSITY_GRAPH_TRANSFORMER_zh.md).
Run the new method in three separate batches (five datasets each), preserving
configured batch sizes and seed 3407:

```bash
bash scripts/run_voronoi_query_fusion.sh tpatchgnn --device cuda:1
bash scripts/run_voronoi_query_fusion.sh hipatch --device cuda:1
bash scripts/run_voronoi_query_fusion.sh mtand --device cuda:1
```

`voronoi_h` instead concatenates the value, variable, time and analytic density
channels, then applies a two-layer nonlinear node fusion before graph attention.
It removes the independent density logit bias. The matched
`voronoi_h_no_density` ablation zeros only the density channel, retaining the same
fusion capacity. See [node encoding formulas and comparison guide (中文)](docs/VORONOI_NODE_ENCODING_zh.md).

```bash
bash scripts/run_voronoi_h_query_fusion.sh tpatchgnn --device cuda:1
bash scripts/run_voronoi_h_query_fusion.sh hipatch --device cuda:1
bash scripts/run_voronoi_h_query_fusion.sh mtand --device cuda:1
```

GraFITi, full CRU and LatentODE now expose their pre-head query representations
to the same density plugin, retaining the authors' encoder operators and output
heads. All five datasets are configured. See the
[integration, objectives and launch guide (中文)](docs/IRREGULAR_BACKBONE_FUSION_zh.md)
and [pinned upstream sources](baseline/irregular_backbones/README.md).

```bash
python -m pip install -r requirements-irregular-backbones.txt
bash scripts/run_irregular_voronoi_h.sh grafiti --device cuda:1
bash scripts/run_irregular_voronoi_h.sh cru --device cuda:1
bash scripts/run_irregular_voronoi_h.sh latentode --device cuda:1
```

Each command runs five datasets at seed 3407 using configured batch sizes.
`BATCH_SIZE=16` explicitly overrides the batch size; `COMPARE=1` runs the native
Y-history baseline, matched zero-density ablation and density plugin per dataset.

`voronoi_h_4d` encodes density with a bias-free `Linear(1,d)`, concatenates four
equal-width channels and feeds the `4d` input directly to attention Q/K/V,
with a parallel residual projection to `d`. It has no pre-attention fusion MLP.
`voronoi_h_4d_no_density` zeros the complete density block with identical network
dimensions and parameter count. All six backbones are supported; existing
`voronoi_h` retains its original MLP encoding. See the
[formulas and matched ablation guide (中文)](docs/VORONOI_CONCAT_ENCODING_zh.md).

```bash
COMPARE=1 bash scripts/run_voronoi_h_4d_query_fusion.sh tpatchgnn --device cuda:1
COMPARE=1 bash scripts/run_voronoi_h_4d_query_fusion.sh hipatch --device cuda:1
COMPARE=1 bash scripts/run_voronoi_h_4d_query_fusion.sh mtand --device cuda:1
```

Replace the backbone argument with `grafiti`, `cru` or `latentode` for the three
additional adapters. Each command runs five datasets and both variants, seed 3407,
preserving configured batch sizes. Omit `COMPARE=1` to run only the main variant.

### Receiver-centered Voronoi-Graph Former

`voronoi_star` uses strict bracketing and synchronous X neighbors per variable,
training-only conditional density references, a DeepSets density context and
zero-gated per-channel graph attention. Density does not enter node LayerNorm.
The matched `voronoi_star_no_density` retains the same graph and parameters.
Existing Voronoi variants remain available. See the
[algorithm, boundary rules and calibration guide (中文)](docs/VORONOI_STAR_zh.md).

```bash
COMPARE=1 BATCH_SIZE=16 bash scripts/run_voronoi_star_query_fusion.sh hipatch mimic --device cuda:1
```

同构外生插件消融（t-PatchGNN / Hi-Patch / mTAND + cross-attention）：见 [运行与接口说明](docs/HOMOGENEOUS_PLUGIN_zh.md)。

输入端轻量图 Transformer（`input_graph` v2）：历史 X/Y 因果注意力聚合，仅对历史 Y 做标量残差增强，随后进入原 backbone。隐藏维度 32、4 头、每头变量关系维度 16、LayerNorm、独立输入/关系时间编码与完整模型对齐，并共用注意力分数实现；不使用密度或星形邻域。见 [算法与运行说明](docs/INPUT_GRAPH_zh.md)。

```bash
COMPARE=1 BATCH_SIZE=32 bash scripts/run_input_graph_query_fusion.sh all all --device cuda:1
```

上述命令运行 3 个 backbone × 5 个数据集 × original/input_graph，共 30 次；双方统一 HistExo 信息范围与 Y-only 监督。original 使用历史 X+Y 编码。去掉 `COMPARE=1` 只跑 15 次插件实验。v2 插件需重新训练，旧版权重及指标应单独保留。

`original` 现采用内生变量预测损失，与插件任务一致；旧全变量监督结果需重新训练。详见 [公平对照说明](docs/ORIGINAL_BACKBONES_ENDOGENOUS_EVAL_zh.md)。

### 规则时序对比模型

新增独立目录 [`models/regular`](models/regular/README.md)，与不规则 `models/exogenous`
并列，提供 DAG、CrossLinear、XLinears（官方 XLinear）及规则化数据适配。
运行入口 `python scripts/run_regular_baselines.py --help`；默认 seed=3407，
保留源配置 batch size，支持 `--device cuda:1`。详见目录 README 中的未来 X 可用性、
规则化、数据划分、统一指标及 FullExo/HistExo/NoExo 对照说明。

四个记录数据集支持 `--interpolation linear` 做窗口内线性输入插值，
[批量运行命令及端点策略](models/regular/README.md#四个记录数据集的线性插值)见规则模型说明。

## DecayMPGNN v2: 双路衰减记忆与神经关系矩阵

两路均采用逐变量时间衰减记忆 + 路内跨变量 MPGNN，X→Y 用历史观测对内容、Δt 和变量身份生成关系矩阵，再查表引导标准 SDPA；共享值/正余弦时间/变量编码，未来双记忆查询，保留既有 MSE 与输入消融。
这是受 DCF 配对思想启发的神经矩阵估计器，不输出 DCF 曲线，已移除 v1 的高斯核和 Pearson 估计。详见 [结构、因果协议与运行命令（中文）](docs/DECAY_MPGNN_zh.md)。

```bash
bash scripts/run_decay_mpgnn.sh activity --device cuda:2
# 四个 record 数据集依次运行；HistExo/NoExo 可作输入消融：
bash scripts/run_decay_mpgnn.sh records --device cuda:2
python -m pytest -q tests/test_decay_mpgnn.py
```

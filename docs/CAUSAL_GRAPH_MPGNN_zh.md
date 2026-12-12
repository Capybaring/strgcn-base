# CausalGraphMPGNN：DCF 滞后聚合与无时间衰减对照

当前默认 `LAG_DCF=1 TIME_DECAY=0`，使用历史原始标量的经典 DCF 峰值滞后矩阵辅助 MPGNN。
公式、诊断接口、计算方式及新输出目录见 [DCF 滞后估计](DCF_LAG_MPGNN_zh.md)。
下面保留原无衰减结构的说明；通过 `LAG_DCF=0` 可运行该对照。

无时间衰减对照对应版本 `fe98f8a9e4dacccf6f2ad42745f520b9b005c0f6`，模型名 `CausalGraphMPGNN`。
已移除独立时序图、时序特征 Q/K 拼接和消息时间门控，保留原时间编码与时间方向约束。
原 `DecayMPGNN` 和旧配置保留供历史结果复现；
新训练使用 `run_causal_graph_mpgnn.sh`，不要沿用旧 GRU 入口。

本轮恢复 e721c71 的时间受限 MPGNN 和历史/未来 X 查询，只消融特征 attention 的
时间衰减偏置。默认 `TIME_DECAY=0`；对照用 `TIME_DECAY=1`。
固定正余弦时间编码、因果时间掩码、数据处理和损失均保留。

## 结构和方向

1. 共享节点编码：`Linear([value || fixed sin/cos(time)]) + variable embedding`。
2. 特征提取：X、Y 分开执行因果图注意力，两路共享编码器参数；X 包含历史与声明已知的未来 X，
   Y 只包含历史 Y。无衰减时 logit 为 `QK^T/sqrt(d_head)`，仍屏蔽晚于接收节点的来源。
   对照组才添加 `-softplus(rate)*max(receiver_time-source_time,0)`。
   没有 GRU/LSTM，没有状态递推；没有 DCF、滞后矩阵 A 或 log A。
3. 融合：仅**历史 X→历史 Y**。`message_j = MLP(LN(H_X_j + type_j))`，
   `mean_i = sum(message_j for historical X_j with t_j<=t_i) / legal_source_count`，
   `Y_i' = Y_i + Drop(MLP([LN(Y_i+type_i) || mean_i]))`。
   空邻域保持 Y 不变，X 在融合中始终不更新。这里的消息函数是来源端 MLP，
   接收端条件放在 update MLP；不采用逐边非线性拼接 MLP，以避免边×隐藏维度的计算。
4. 未来 Y 查询只由目标时间和变量身份初始化，先读取融合后的历史 Y，再读取时间不晚于查询的
   历史 X 和已知未来 X。两次查询均为独立参数的标准因果交叉注意力，不额外加时间衰减。
5. 标量 MLP 输出未来 Y。保留原 MSE、变量宏平均、数据划分和 FullExo/HistExo/NoExo 协议。

未来 X 不进入历史 Y，未来 Y 真值从不进入输入；不同未来查询不互相作为消息来源。
静态 X 只保留最早基线、不作为特征提取的更新接收端，作为注意力来源时没有年龄惩罚。
类型嵌入在注意力 Q/K/V 及融合 MLP 中使用；时间仍采用数据适配器给出的归一化实际时间。

## 计算效率

- 所有样本的 X/Y 节点一次分组为 `[2B, L_group, D]`，跨样本批量执行四维 SDPA。
- 接收节点分块，默认上限256；根据 batch、head、source 长度和4194304个 score 元素预算
  自动缩小块，减少大注意力 mask 的峰值。最小块为1；预算不是整个模型显存的硬上限。
- X→Y 均值用排序时间的 prefix sum + searchsorted 精确实现，不显式枚举所有边，
  聚合中间量为节点×隐藏维度，而不是边×隐藏维度。该等价只针对本版定义的来源消息函数。
- 默认关闭 checkpoint，减少反向重算；显存需要时设置 `CHECKPOINT_MESSAGES=1`。
- 调度元数据按 batch 传到 CPU 一次，不在内层逐观测读取 CUDA 标量。
- 图注意力仍是二次节点对计算，并非线性 attention；实际 CUDA 内核由硬件/版本/精度决定。

## 主目录运行

默认 batch size：USHCN=192，Activity/MIMIC/PhysioNet=32。批量运行时不要设置 `BATCH_SIZE=32`；如环境中已导出该变量，先执行 `unset BATCH_SIZE`。显式设置 `BATCH_SIZE` 仍可覆盖所有所选数据集，用于有意的批大小消融。

已有数据位于 `/home/ybhuo/hq/STRGCN/data`，原训练环境内执行：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo LAG_DCF=0 TIME_DECAY=0 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn.sh --device cuda:2
```

默认最多50 epochs、seed3407、D32/H4、1层特征注意力、1层定向融合，早停保留，结果独立保存到
`results/causal_graph_mpgnn_no_time_decay_FullExo/<时间戳_PID>/FullExo/<dataset>/`。
有衰减对照保存到 `results/causal_graph_mpgnn_time_decay_FullExo/`；manifest、
生成的config和metrics记录实际开关。Python入口默认无衰减，添加 `--time-decay` 开启对照。
前5个训练batch打印 `BATCH_TIMING`；首步包含预热，不用于稳定吞吐比较。

默认依次运行 Activity、MIMIC、PhysioNet、USHCN，也可显式传 `records`；只跑一个时才传 `activity` 等名称。
输入消融使用 `INPUT_MODE=HistExo`
或 `NoExo`，`INPUT_MODE=compare` 先全部 FullExo 再全部 NoExo。
processed 数据集单独用名称，如 `BE`，并通过 `PROCESSED_DATA_ROOT` 指定目录。
旧 v2 checkpoint 的结构与本版不同，应重新训练；旧结果、原始数据都不改写。

## 验证与基准

```bash
python -m pytest -q tests/test_dcf_lag.py tests/test_causal_graph_mpgnn.py
python scripts/benchmark_causal_graph_mpgnn.py --device cuda:2 --batch-size 32 \
  --output /tmp/causal_graph_mpgnn_cuda_b32.json
```

以下为 e721c71 有时间衰减版本的历史基准，不代表本次消融性能。PyTorch 2.15.0、CPU 单线程，
相同合成输入（每样本336个观测+48个查询）、D32/H4、
训练模式、一次预热后三次 forward+masked-MSE+backward 中位数：

| 模型 | B=1 | B=32 |
|---|---:|---:|
| graph-only/no-R | 7.67ms | 207.75ms |
| 上轮优化 DecayMPGNN v2 | 63.03ms | 2319.11ms |
| e721c71 CausalGraphMPGNN | 7.54ms | 218.42ms |

相对上轮 v2，B32约10.62倍。使用各入口默认 checkpoint/块配置，模型参数与运算均不同，
这是架构吞吐比较，不能解释成同一模型的无损加速或精度提升。基准不含数据加载、optimizer、
验证，也不是实际 Activity 数据/GPU 测量。原始结果在 `reports/causal_graph_mpgnn_cpu_b*.json`。

测试涵盖有/无时间衰减的显式 attention logit 公式、两种设置的SDPA/reference及checkpoint梯度、
相同seed下公共参数初始化一致、无衰减仍保留时间掩码、开关/config/manifest一致性、稠密边均值与前缀和
输出/梯度等价、方向限制、未来 X 和标签隔离、静态基线、padding、同时间点、样本/查询独立性，
以及四个record和processed DAG的完整微型训练、验证、测试与导出。

## 双路 attention＋均值 MPGNN：三 seed 并行实验

入口：`scripts/run_causal_graph_mpgnn_multiseed.sh` / `.py`。
恢复 CausalGraphMPGNN 的无时间衰减、无 DCF 版本，固定 n_layer=1：

1. X 特征 attention：历史及已知未来 X，仅读取时间不晚于接收节点的 X。
2. Y 特征 attention：历史 Y 内部，仅读取时间不晚于接收节点的 Y。
3. 均值 MPGNN 融合：仅历史 X→历史 Y，来源时间不晚于接收时间，只更新 Y。

X/Y 两路分组传播，沿用原版共享 QKV/FFN 参数的实现；不是新增两套独立参数。
预测端仍先查询融合历史 Y，再查询时间可见的历史/已知未来 X。
无 GRU、无神经关系矩阵，DCF 和时间衰减关闭，保留时间编码与因果掩码。
这是恢复原有特征 attention 的实验，不使用 attention 聚合融合层。

固定训练 seed=2025、2026、2027；数据划分仍为 split_seed=42。
USHCN batch_size=192，Activity/MIMIC/PhysioNet=32，最多50轮并保留早停。
旧环境变量 SEED、BATCH_SIZE、LAYERS、FUSION_AGGREGATION、LAG_DCF 不改变本入口的固定方案。
TIME_DECAY 默认0；显式 TIME_DECAY=1 可启用原始 attention 分数衰减偏置。

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo EPOCHS=50 JOBS=3 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn_multiseed.sh records --device cuda:2
```

默认三个 seed 同时在指定设备运行，各进程依次运行四个数据集，共12次独立训练。
三个进程共享显卡算力、叠加显存占用；显存不足可用 JOBS=1 顺序完成全部 seed。
CHECKPOINT_MESSAGES=1 可启用特征/查询 attention 的反向重算以减少激活存储。
INPUT_MODE 可改为 HistExo 或 NoExo，records 可改为单数据集名称。

输出根目录：
`results/causal_graph_mpgnn_no_time_decay_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/`。

每个 seed 有独立的 seed_2025/、seed_2026/、seed_2027/ 子目录和根目录 seed_<seed>.log；
数据集配置、checkpoint、预测与指标保存于 seed_<seed>/FullExo/<dataset>/。
全部结束后保存 summary_all_seeds.json 和 summary_mean_std.json/csv，汇总 MSE/MAE 均值和样本标准差（ddof=1）。
失败或缺失 seed 标记 complete=false，并返回非零退出码。
DRY_RUN=1 仅生成12份配置，不加载数据或训练。

本入口复用已验证的多进程调度和汇总；旧 TripleMPGNN 多 seed 入口仍使用三路均值 MPGNN。

```bash
python -m pytest -q tests/test_triple_mpgnn_multiseed.py tests/test_causal_graph_mpgnn.py tests/test_triple_mpgnn.py
```

验证覆盖两个架构的串行/并行配置、三个 seed×四数据集微型训练、结果汇总、失败处理，
以及原有 attention/均值融合的数值、梯度、时间方向和输入模式检查。
微型合成训练用于验证流程，不代表真实数据效果或真实 GPU 并发显存可用性。


## 恢复 attention 时间衰减偏置：三个 seed

专用入口 `scripts/run_causal_graph_mpgnn_decay_multiseed.sh` 固定开启 TIME_DECAY=1，
即使环境中残留 TIME_DECAY=0 也会开启。沿用原有算子，不引入新的时间模块：

`logit_ij_head = dot(Q_i_head, K_j_head)/sqrt(d_head) - softplus(rate_head)*(t_i-t_j)`

再对合法来源做 softmax。时间不晚于接收端的约束保持不变，非法边为负无穷。
rate 按 head 学习，原始参数初始化为0，因此初始实际衰减系数为 softplus(0)≈0.693。
时间差使用现有归一化 batch_timestamp（USHCN 的月份除以48），不改变时间单位处理。
静态基线 X 的来源 age=0；保留原固定零 K/V 来源。

衰减仅作用于 X/Y 特征 attention（两路仍共享参数），不作用于均值 MPGNN 或两次查询 attention。
DCF关闭，无GRU，保留原时间编码。此前的乘性门控、其它时间模块均不启用。
三个训练 seed 为2025、2026、2027，数据划分固定42；四数据集、最多50轮、早停不变。
USHCN batch=192，其它三个=32。

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo EPOCHS=50 JOBS=3 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn_decay_multiseed.sh records --device cuda:2
```

输出：`results/causal_graph_mpgnn_time_decay_bias_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/`。
各 seed 独立保存，summary_mean_std.csv 汇总 MSE/MAE 均值及样本标准差。
JOBS=3 共享指定显卡；显存不足可用 JOBS=1。CHECKPOINT_MESSAGES=1 可启用 attention 重算。
无衰减对照继续使用 `TIME_DECAY=0 bash scripts/run_causal_graph_mpgnn_multiseed.sh ...`。
三路均值 MPGNN 不支持时间衰减；Python入口错误组合会被拒绝。

验证包括显式 logits 数学/梯度对照、衰减仅在特征层、12份配置与三 seed×四数据集微型训练。

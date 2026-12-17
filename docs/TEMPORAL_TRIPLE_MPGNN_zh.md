# Temporal attention + 三路均值 MPGNN

三路全部替换为 attention 聚合的 MIMIC 12→36 入口见 [三路 attention 版本](MIMIC_THREE_ATTENTION_MPGNN_zh.md)。
本文原有流程和默认入口继续描述均值对照。

模型名 TemporalTripleMPGNN，在 TemporalAttentionMPGNN（44d8fc1）上新增两个独立模块。

流程：

1. 数值投影 + 现有固定正弦时间编码；无变量/角色嵌入进入Q/K/V。
2. 每个变量内部的因果 temporal attention，X/Y两支路独立参数。
3. attention结果与变量嵌入拼接：[h_i || E(c_i)]。
4. X-X、Y-Y两个参数独立的均值MPGNN并行传播，输入64维，消息与输出32维。
5. 对更新后的点特征重新拼接变量嵌入，执行原历史X->历史Y均值MPGNN。
6. 查询融合历史Y，再查询目标时刻可见的历史/已知未来X，最后预测。

所有MPGNN均为：来源MLP -> 合法来源均值 -> 接收更新MLP + 残差投影。
X-X/Y-Y来源包括同角色的不同变量，也保留同变量、自身消息，与原TripleMPGNN邻域习惯一致。
三路都保留 t_source <= t_receiver 时间约束；Y-Y只含历史Y。
X-X含历史与已知未来X，但历史接收点无法读取未来X。
静态X接收点保持原特征；跨角色仍只有历史X->历史Y。
未添加时间衰减、DCF、GRU、滞后矩阵或额外损失。

X-X/Y-Y传播后再做X-Y；不是用旧特征同时独立运行三路。
独立存储来源消息，以cumsum/searchsorted求均值，没有逐边隐藏张量。
新增两路均值传播的聚合成本随观测数量线性增长；temporal attention仍有每变量长度平方成本。

## 主目录训练

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
JOBS=1 EPOCHS=50 INPUT_MODE=FullExo \
bash scripts/run_temporal_triple_mpgnn_multiseed.sh records --device cuda:2
```

只跑新模型：activity/mimic/physionet/ushcn，seed=2025/2026/2027，共12次顺序训练。
USHCN batch_size=192，其余32；50轮上限并保留早停，split_seed=42。
不接六个基线队列，不覆盖44d8fc1模型的已有输出，也不需要worktree。

输出：results/temporal_attention_triple_mpgnn_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/。
各seed独立保存，根目录summary_mean_std.csv汇总三seed指标。
DRY_RUN=1生成12份配置；PROFILE_STEPS=5记录前5个训练batch的同步计时。

## 验证

新检查覆盖三模块参数独立、三阶段与稠密公式/梯度对照、跨变量传播、角色隔离、
未来X不能进入历史Y、padding/static/NoExo、12份计划及三seed×四数据集微型训练。
微型CPU训练不代表真实数据预测效果或GPU速度。

## 仅 X→Y 改为 attention 聚合

通过 `fusion_aggregation='attention'` 开启。X-X、Y-Y 仍然调用原来的
`LateVariablePrefixMPGNN`，变量内 temporal attention 和查询预测端也不变。
新增算子在 `models/STRGCN/LateVariableAttentionMPGNN.py`，仅包装 `self.fusion`，
复用原消息 MLP、更新 MLP、归一化、残差投影和 dropout。

令输入 `z` 为已有的 `[更新后节点特征 || 变量嵌入]`，
`r_i=receiver_norm(z_i+pad(type_i))`，
`s_j=source_norm(z_j+pad(type_j))`。合法邻域仍为
`N(i)={j: j 是有效历史 X 且 t_j<=t_i}`。计算为：

```text
m_j = 原 message(s_j)
q_i = W_Q r_i, k_j = W_K s_j
α_ij = softmax_{j∈N(i)}(q_iᵀ k_j / sqrt(D))
a_i = Σ_{j∈N(i)} α_ij m_j
out_i = 原 residual(z_i) + 原 dropout(原 update([r_i || a_i]))
```

原均值版的 `a_i=Σm_j/|N(i)|` 替换为以上加权和。采用单头注意力，
不新增 V 投影、输出投影或前馈网络；以原消息 MLP 的结果为 value。
空邻域或无效接收点只返回原残差投影。实现中的零值虚拟来源仅处理空邻域，
有真实合法邻居时不会参与 softmax。未来 X 不进入历史 Y。
新增 Q、K 各为无偏置 `2D→D`，共增加 `4D²` 个参数（D=32 时为4096）。
Q 初始化为零、K 随机初始化，初始合法邻域内权重均匀，
从与均值版相同的聚合结果开始学习；公共参数和初始化后的随机数状态保持一致。

运行三 seed、四数据集：

```bash
FUSION_AGGREGATION=attention \
bash scripts/run_temporal_triple_mpgnn_multiseed.sh records --device cuda:2
```

将 `records` 换成 `mimic` 等可只跑一个数据集。默认 `FUSION_AGGREGATION=mean`，
保留原对照；attention 结果单独写入
`results/temporal_attention_triple_mpgnn_attention_fusion_seeds_2025_2026_2027_FullExo/`。
配置和结果协议记录实际聚合方式。USHCN 五变量全预测、无外生变量的任务没有
X→Y 消息，因此该任务下这个聚合开关不会产生有效的注意力消融。

效率上，先按整批有效性剔除无用来源和接收列，再按接收点分块调用单头 SDPA。
复用现有 receiver chunk（默认256）和 score budget（默认4194304）约束单块大小；
来源消息只计算一次，不构造 `[batch, Y点数, X点数, D]` 的逐边消息张量。
默认训练重算 attention，因果掩码在重算函数内生成，避免将各块掩码全部保留到反向。
单次运行脚本的 `--no-checkpoint` 或配置 `checkpoint_aggregation: false` 可关闭融合重算。

设合法候选来源数为 S、接收数为 Q、隐藏维度为 D，attention 聚合的计算量为
`O(BQSD)`，单块掩码规模为 `O(BCS)`（C 为块长，至少1）。
原均值版利用前缀和，不需要逐对计算分数，因此通常更快；分块降低峰值内存，
不会把 attention 的两两计算改为线性。MLP 和投影的计算成本另计。

可复现的合成 CPU 测试：

```bash
python scripts/benchmark_causal_graph_mpgnn.py --device cpu \
  --batch-size 8 --history-points 128 --repeats 5 \
  --variants temporal_triple_mean temporal_triple_attention_fusion \
  --output reports/temporal_triple_attention_fusion_cpu_b8.json
```

已记录测试的整模型前向、损失与反向中位耗时为均值版149.67 ms、
attention版182.14 ms，增加约21.7%。这是单线程 CPU 合成数据结果，
不含数据加载、优化器和验证，不能代表真实 MIMIC 或 CUDA 性能。
数值/梯度对照、X-X/Y-Y 隔离、未来信息屏蔽、dropout 初始化对齐、
训练重算及四数据集微型训练见 `tests/test_temporal_triple_attention_fusion.py`。

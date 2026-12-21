# MIMIC：三路 attention MPGNN，12小时历史→36小时预测

> 2026-12-17 更新：以下为原实验协议说明。当前 MIMIC 默认12→36小时、53Y/43X、全部96列有效，详见 [四数据集统一协议](FOUR_DATASET_PROTOCOL_zh.md)。旧结果仍对应旧协议。

本版本使用 TemporalTripleMPGNN，将 X-X、Y-Y、历史 X→历史 Y 三路的均值聚合
全部替换为 attention 聚合。变量内 temporal attention、变量嵌入、消息 MLP、
更新 MLP、残差投影、dropout、两段查询和预测映射保持原样。
这是节点级 attention 聚合，没有增加变量级聚合或辅助损失。

## 三路计算与时间约束

每一路独立学习无偏置 Q/K 投影，采用单头缩放点积 attention：

```text
r_i = 原 receiver_norm([节点特征_i || 变量嵌入_i] + pad(type_i))
s_j = 原 source_norm([节点特征_j || 变量嵌入_j] + pad(type_j))
m_j = 原 message(s_j)
q_i = W_Q r_i, k_j = W_K s_j
α_ij = softmax_{j∈合法邻域(i)}(q_iᵀ k_j / sqrt(D))
a_i = Σ_j α_ij m_j
out_i = 原 residual([节点特征_i || 变量嵌入_i])
        + 原 dropout(原 update([r_i || a_i]))
```

原消息 MLP 的输出直接作为 value，不额外增加 V 投影、输出投影、FFN 或 GRU。
三路之间不共享 Q/K、消息或更新参数。Q 零初始化、K 独立随机初始化，
初始化时合法邻居等权；公共参数和后续随机数状态与均值版一致。
隐藏维度 D=32 时共增加 `3×4D²=12288` 个参数。
变量内和查询 attention 仍沿用原来的4头，三个 MPGNN 聚合器各为单头。

| 分支 | 来源 | 接收点 | 约束 |
| --- | --- | --- | --- |
| X-X | 历史与给定未来 X | X | 来源时间不晚于接收时间 |
| Y-Y | 历史 Y | 历史 Y | 来源时间不晚于接收时间 |
| X→Y | 更新后的历史 X | 更新后的历史 Y | 只使用历史 X，且来源时间不晚于接收时间 |

X-X 和 Y-Y 并行计算，之后再执行 X→Y；已知未来 X 不会经 X-X 间接进入历史 Y。
保留同变量、自身节点及同时间节点。空邻域返回原残差投影；静态接收点的冻结和去重规则不变。
原均值版本仍为默认值，旧的12→36均值 FullExo/NoExo 入口继续保留。
新版本由配置 `within_aggregation: attention` 和 `fusion_aggregation: attention` 显式选择。

## 只跑自己的模型，三个 seed

在已同步本次代码的仓库根目录执行：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_12h36h_three_attention.sh --device cuda:2
```

固定仅 MIMIC、FullExo、seed=2025/2026/2027，共3次顺序训练。
不运行六个基线，也不接续 NoExo。历史 `[0,12)` 小时、预测 `[12,48]` 小时，
仍按48小时归一化时间。角色文件不变，42个外生条件、52个有效内生目标；
52=Albumin 与76=Pre-Admission 仍被排除。
保留 batch_size=32、最多50轮、早停 patience=5、Adam lr=0.003 及原调度器。
数据、患者划分 split_seed=42、归一化和原始不规则目标评价方式与均值版一致。

默认输出：`results/mimic_12h36h_temporal_triple_attention_strict_FullExo/<时间戳_PID>/`。
每个 seed 的配置、日志、权重和结果位于 `seed_<seed>/FullExo/mimic/`。
根目录保存 `manifest.json`、`summary_all_seeds.json`、`summary_mean_std.json/csv`，
汇总三 seed 的 MSE/MAE 均值和样本标准差（ddof=1），并标记失败、缺失和完整性。
配置和评价协议明确记录三个 attention MPGNN，避免与只改 X→Y 的消融混淆。

只生成三份配置：

```bash
DRY_RUN=1 bash scripts/run_mimic_12h36h_three_attention.sh --device cuda:2
```

`PYTHON`、`TPATCH_DATA_ROOT`、`RUN_DIR`、`EPOCHS`、`PROFILE_STEPS` 的用法与现有入口一致。
`INPUT_MODE`、`FUSION_AGGREGATION` 等其他实验环境变量不会改变这个入口的固定 FullExo/三路 attention 设置。

## 效率与验证

每个聚合器先剔除整批无效列，再分块调用 SDPA；来源消息只计算一次，
不构造 `[B,Q,S,D]` 逐边隐藏消息。默认训练重算聚合，因果掩码也在重算函数内部生成，
避免把所有块的掩码保留到反向。空邻域的零值虚拟来源不会与真实合法邻居竞争权重。

沿用 receiver chunk=256、score budget=4194304，根据批量大小和来源点数自动缩小块长。
显存不足时可进一步减小块长/预算：

```bash
bash scripts/run_mimic_12h36h_three_attention.sh --device cuda:2 \
  --chunk-size 64 --score-budget 1048576
```

预算是每块分数/掩码的元素数，块长至少1，不是显存字节数。
`--no-aggregation-checkpoint` 可用更多内存换取更少的反向重算。
三路 attention 的两两计算量约为 `O(BD(S_X²+S_Y²+S_Xhist×S_Y))`，
原前缀均值更便宜；分块降低峰值内存，不会将 attention 计算变为线性。

CPU 合成测试见 `reports/temporal_triple_three_attention_cpu_b8.json`：
batch=8、每变量128个历史点、D=32、单线程，整模型前向+损失+反向的5次中位耗时
为均值版255.11 ms、三路 attention版475.50 ms，约为1.86倍。
不含数据加载、优化器或验证，也没有测试 CUDA 性能；不能据此推算真实 MIMIC 训练耗时。
复现命令：

```bash
python scripts/benchmark_causal_graph_mpgnn.py --device cpu \
  --batch-size 8 --history-points 128 --repeats 5 \
  --variants temporal_triple_mean temporal_triple_all_attention \
  --output reports/temporal_triple_three_attention_cpu_b8.json
```

检查覆盖三路参数独立、初始均值等价、稠密公式/全部梯度、时间屏蔽、
静态/缺失/无外生输入、三份正式配置、三 seed 微型训练，以及原均值入口回归。
本地微型训练只验证实现和实验链路，不代表真实数据上的预测效果。

当前共享MIMIC入口默认启用严格可复现设置，模型结构不变；详见[严格复现说明](STRICT_REPRODUCIBILITY_zh.md)。

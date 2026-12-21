# 变量优先、节点提取的分层门控均值 MPGNN

> 2026-12-17 更新：以下为原实验协议说明。当前 MIMIC 默认12→36小时、53Y/43X、全部96列有效，详见 [四数据集统一协议](FOUR_DATASET_PROTOCOL_zh.md)。旧结果仍对应旧协议。

TemporalTripleMPGNN 新增 `within_aggregation: hierarchical_mean`、
`fusion_aggregation: hierarchical_mean`。专用入口将 X-X、Y-Y、历史 X→历史 Y
三路都设置为此版本，参数互不共享。原均值、三路 softmax attention 和旧实验入口保留。
变量内 temporal attention、变量嵌入、原消息/更新 MLP、残差投影、dropout 和查询预测端不变。

## 对应实际代码的计算

对于目标节点 i（所属变量 u）和来源节点 j（所属变量 v），令
`r_i=receiver_norm([h_i || e_u]+pad(type_i))`，
`s_j=source_norm([h_j || e_v]+pad(type_j))`。

```text
变量门控：g_uv = sigmoid((Vq e_u)^T (Vk e_v) / sqrt(D) + c_var)
节点门控：b_ij = sigmoid((Wq r_i)^T (Wk s_j) / sqrt(D)
                        + w_time^T phi(t_i-t_j) + c_node)
来源消息：m_j  = 原 message(s_j)
变量内部：z_iv = sum_{j∈N_v(i)} b_ij m_j / |N_v(i)|
变量之间：a_i  = sum_{v∈V_i} g_uv z_iv / |V_i|
节点更新：out_i = 原 residual([h_i || e_u])
                 + 原 dropout(原 update([r_i || a_i]))
```

`N_v(i)` 为来源变量 v 中满足原时间/有效性条件的节点；`V_i` 为至少存在一个合法节点的来源变量集合。
无合法来源时返回原残差投影。分母仅使用合法节点数和有效变量数，**不使用门控权重之和**。
因此每个变量先形成自己的均值表示，观测更多不会仅因计数而获得更大的系数总额；
门控趋近0时确实抑制消息，不会被 softmax 或门控和重新归一化放大。
这是学习门控后的算术均值，不是完全等权的原始 MPGNN，也不是两级 softmax attention。

变量门控使用变量身份，不使用患者节点状态，提供共享的变量对基础关系；
节点门控进一步使用目标状态、来源状态和相对时间编码。
相同药物与不同指标有不同基础匹配，同一变量对的具体节点提取可随患者状态/时间差变化。
这些权重用于预测特征选择，不直接代表药物的因果作用或药效起效时间。

phi 使用与现有模型一致的固定正弦/余弦频率，输入为按48小时归一化后的时间差。
没有额外手工滞后、时间窗口、Top-K、硬阈值或辅助损失。
对静态来源关闭专门的时间差得分，仍保持静态接收点冻结与基线去重。
软门控不会物理删除边，也不会因为变量门控很小而自动跳过节点计算。

Q 投影、两个偏置和时间权重零初始化，K 独立随机初始化。
初始变量/节点门控均为0.5，所以初始消息为**分层等权均值的0.25倍**，
不声称与原节点平铺均值或 softmax attention 的初始预测等价。
所有公共 MLP/残差权重及其初始化后的随机数状态保留。
D=32 时，每路增加 `6D²+D+2=6178` 个参数，三路增加18534个。

## 实验入口

同步本次代码后，在服务器仓库根目录运行：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_12h36h_hierarchical_mean.sh --device cuda:2
```

仅本模型、MIMIC、FullExo、seed=2025/2026/2027，共3次顺序训练。
历史 `[0,12)` 小时，预测 `[12,48]` 小时，42个 X、52个有效 Y 目标；
变量划分、数据划分 split_seed=42、归一化和评价协议不变。
保留 batch=32、50轮上限、原早停 patience=5、Adam lr=0.003 与调度器。
不会读取未来 Y 真值；历史 X→历史 Y 仅用历史 X，三路均保留来源时间不晚于接收时间。
预测查询保持原先的可见 X 时间约束。

结果单独写入 `results/mimic_12h36h_temporal_triple_hierarchical_mean_strict_FullExo/<时间戳_PID>/`，
各 seed 保存配置/日志/权重/评价，根目录生成三 seed 的 `summary_mean_std.json/csv`。
配置及评价协议明确记录 `hierarchical_mean_mpgnn_count=3` 和两个实际聚合方式。

```bash
# 只生成三份正式配置
DRY_RUN=1 bash scripts/run_mimic_12h36h_hierarchical_mean.sh --device cuda:2

# 可进一步降低每块内存
bash scripts/run_mimic_12h36h_hierarchical_mean.sh --device cuda:2 \
  --chunk-size 64 --score-budget 1048576
```

沿用 `PYTHON`、`TPATCH_DATA_ROOT`、`RUN_DIR`、`EPOCHS`、`PROFILE_STEPS`。
`--no-aggregation-checkpoint` 可关闭聚合重算；诊断参数及默认输出规则与三路 attention 入口一致。
旧入口不会自动改为此版本，需使用上面的新入口。

与 NoExo 一起跑（两组各三个 seed，共6次顺序训练）：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_12h36h_hierarchical_mean.sh --device cuda:2 --compare-exogenous
```

NoExo 完全移除历史和未来 X，保留相同的 Y 目标、患者划分及模型配置。
两组分别保存到每个 seed 的 `FullExo/mimic/` 与 `NoExo/mimic/`，
汇总文件分别计算两组的三 seed 均值/标准差，不能混合为6个 seed。
对比结果目录为 `results/mimic_12h36h_temporal_triple_hierarchical_mean_strict_compare_exogenous/<时间戳_PID>/`。
单独跑 NoExo 可加 `--input-mode NoExo`；不传这两个参数时仍只跑 FullExo。

## 效率与验证

每路先建立来源变量的身份 key 表，同一变量多个节点的身份只匹配一次；
不将来源节点状态先平均成一个变量状态，具体节点消息仍单独提取。
利用等价式 `weight_ij = g_uv b_ij / (|N_v(i)| |V_i|)`，
通过 scatter 计数、gather 分母与矩阵乘法计算，避免建立 `[B,Q,S,D]` 隐藏边消息。
相对时间项利用三角恒等式分解为矩阵乘法，也不建立逐边 D 维时间编码。

默认 receiver chunk=256、score budget=4194304，块长预算同时计入来源数与变量数。
聚合门控、掩码和计数在训练 checkpoint 内重算，控制反向保存的成对张量。
目标状态相关的节点门控仍有两两计算，不能使用原均值算子的线性前缀和；
不保证比 SDPA softmax attention 更快，真实 CUDA 效率需要在服务器测量。

测试使用独立的按变量循环、直接相对时间编码的稠密公式验证输出与全部梯度；
覆盖两种重算设置、重复观测不改变变量权重、门控整体抑制、状态/时间响应、静态来源、
三路时间约束、缺失/无外生/置换、三个 seed 微型训练，以及旧版本回归。
本地微型训练不代表真实 MIMIC 的预测性能。

当前共享MIMIC入口默认启用严格可复现设置，模型结构不变；详见[严格复现说明](STRICT_REPRODUCIBILITY_zh.md)。

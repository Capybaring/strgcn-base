# 变量内 Temporal Attention + 延后变量嵌入 + 均值 MPGNN

新模型名 TemporalAttentionMPGNN。此版本在普通主检出目录实现，无需新建 worktree。
TTCN 不参与新模型计算；旧模型入口继续用于独立对照。

## 特征与融合公式

每个点输入 z_i = W_x x_i + phi(t_i)，phi 是现有固定正弦时间编码。
静态变量的时间编码置零，静态接收节点不做 temporal attention 更新。
变量嵌入与角色嵌入均不进入特征 attention 的 Q/K/V：

- Q_i = W_Q z_i，K_j = W_K z_j，V_j = W_V z_j。
- score_ij = Q_i^T K_j / sqrt(d_head)。
- 合法来源：同样本、同变量、有效、t_j <= t_i；同刻观测一并读取。
- h_i = z_i + Drop(W_O Concat_heads(sum_j softmax_j(score_ij) V_j))。
- h_i 再经过原有形式的残差 FFN；FFN 前 LayerNorm，Q/K 前不额外 LayerNorm。

X/Y 支路参数独立，每条支路内不同变量共享参数；attention 不跨变量传播。
未来 X 可读取同变量此前的 X，历史 X 无法读取未来 X。
没有新增时间衰减、DCF、GRU、TTCN或额外损失。

attention 之后取 a_i = [h_i || E_variable(c_i)]，宽度从 D=32 到 2D=64。
均值 MPGNN 直接读取拼接结果，不先将拼接压回32维：

- m_j = MLP_msg(LN(a_j + [T_j || 0]))，消息宽度32。
- mu_i = mean_{j in history X, t_j <= t_i} m_j。
- base_i = W_res a_i + b_res。
- y_i = base_i + Drop(MLP_upd([LN(a_i + [T_i || 0]) || mu_i]))。
- 无合法来源时保留 base_i；只更新历史 Y。

融合输出仍为32维。X查询记忆由 [h_X || E_X] 线性投影到32维。
原有两次查询保持顺序：融合后的历史Y，再读取目标时刻可见的历史/已知未来X。
目标查询仍含目标变量嵌入；“取消变量嵌入”仅指特征 temporal attention 阶段。
NoExo 时，Y通过拼接后的残差投影保留变量身份，X查询无有效来源。

## 实现与效率边界

特征 attention 按 sample+variable 分组，再按角色和长度分桶后 padding（长度少于2倍），
用批量 SDPA 和接收点分块计算，
不构造跨变量的全部观测点两两连接。分组索引使用CPU调度元数据，数值/特征留在指定设备。
分组在同次 forward 的各层之间复用；没有逐接收点 Python 循环。

特征 attention 本质上仍有 sum_v L_v^2 的计算量，长序列不保证快于线性前缀 TTCN。
均值 MPGNN 继续用 cumsum + searchsorted，避免边数乘隐藏维的消息张量。
拼接只将消息MLP首层、接收更新层的输入变宽，不增加消息/查询的隐藏维度。
三seed并发会竞争同一GPU；新入口默认jobs=1。

## 新模型单独运行

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_temporal_attention_mpgnn_multiseed.sh records --device cuda:2
```

seed=2025/2026/2027；四个数据集；USHCN batch=192，其余32。
默认50轮并保留早停，split_seed=42。JOBS默认1，可显式覆盖。
输出：results/temporal_attention_late_variable_mpgnn_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/。

## 一次运行：新模型后接六个基线

```bash
python -u scripts/run_temporal_then_six.py --device cuda:2 \
  --data-root /home/ybhuo/hq/STRGCN/data/tpatch-data
```

此入口固定jobs=1，不受环境中的JOBS=3影响。先完成新模型12次训练，
再跑DAG/CrossLinear/XLinears/t-PatchGNN/Hi-Patch/mTAND在mimic/physionet/ushcn的54次训练。
六基线的Activity不重跑。基线仍使用仓库原有linear/dag_mlp_linear接入方式、
源配置训练轮数与早停；可显式加--baseline-epochs覆盖轮数。
--epochs只控制新模型，默认为50。

输出根目录：results/temporal_then_six_sequential/<时间戳_PID>/。
new_model/ 与 six_baselines_remaining/ 各自保存配置、checkpoint、结果及三seed均值/标准差；
根目录 stage_status.json 标明阶段，new_model.log 和 six_baselines_remaining.log 记录调度日志。
新模型阶段失败时不启动基线阶段，已有结果不覆盖。

--plan-only只生成并验证66份计划，不训练；--device cpu --epochs 1 --baseline-epochs 1
--small-model --max-samples-per-split 1用于合成数据诊断，不是正式结果。

## 性能复测

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmark_causal_graph_mpgnn.py \
  --device cpu --batch-size 32 --history-points 24 --repeats 7 \
  --variants ttcn_mpgnn temporal_attention_mpgnn triple_mpgnn no_lag \
  --output /tmp/temporal_attention_b32.json
```

GPU可将--device改为cuda:2；脚本在CUDA上同步计时并报告峰值allocated显存。
基准仅比较相同合成输入下前向+masked loss+反向，不含数据、optimizer和验证。
真实数据速度及预测效果需要正式实验，合成CPU数字不能换算成服务器每epoch耗时。


## 本次验证结果

74项相关检查通过：12项新模型/顺序队列检查，62项TTCN、CausalGraphMPGNN、TripleMPGNN与基线入口回归检查。
包含新模型三seed×四数据集微型训练、66份顺序实验计划、失败时停止、公式/梯度对照、
变量隔离、真实时间因果约束、padding/static/NoExo和未来Y标签隔离。
另验证新shell入口默认jobs=1、device=cuda:2；未进行真实数据GPU训练。
未重复旧基线72次微型训练的整项检查；基线方法及训练实现未改动。

CPU单线程，相同合成输入，1步预热后7次前向+loss+反向的中位数：

| batch | 每变量历史点数 | TTCN ms | 新 temporal attention ms | TTCN/新模型 |
|---|---:|---:|---:|---:|
| 32 | 24 | 220.88 | 102.25 | 2.16x |
| 32 | 96 | 1226.10 | 759.59 | 1.61x |
| 192 | 24 | 1386.05 | 640.53 | 2.16x |

同一batch32/历史24点基准下，Triple-MPGNN为76.59ms，原无衰减角色内attention+MPGNN为148.60ms。
新模型102.25ms，比TTCN快，但仍慢于Triple-MPGNN。参数量：新模型51393，TTCN52161，Triple45153。
较长序列下提速缩小，不能承诺任意序列更快。以上不是GPU或每epoch耗时，不含数据、优化器和验证。
原始数据及各次计时见 reports/temporal_attention_vs_ttcn_cpu.json。

# TTCN 特征提取＋均值 MPGNN（独立实验 worktree）

本实验在 experiment/ttcn-mpgnn 分支开发，主目录/master 不改动。
本地 worktree：/Users/macbook/.codex/worktrees/ttcn-mpgnn/strgcn-base。

结构：原节点编码 → X/Y 独立的同变量时间感知局部卷积 → 历史 X→历史 Y 均值 MPGNN → 原 Y 查询/X 查询 → 预测。
两路特征不做跨变量图交互；跨变量外生融合仍由原 MPGNN 完成。
没有 attention 时间衰减、GRU、DCF 或神经关系矩阵；原时间编码和可见性约束保持。

## 与已有 TTCN 的关系

来源：Zhang et al., ICML 2024, t-PatchGNN，官方 model/tPatchGNN.py 的 TTCN。
https://github.com/usail-hkust/t-PatchGNN/blob/main/tPatchGNN/model/tPatchGNN.py

保留 TTCN 的核心：观测值＋学习的线性/正弦时间编码 → 三层 meta-filter MLP → 按观测维归一化滤波器 → 输入/输出通道卷积求和。
这里是因果观测点输出适配，不是完整 t-PatchGNN 或原始 patch 级 TTCN 的逐项复现：

- 原始值使用数据协议已缩放的标量，TTCN 不对标量做 LayerNorm。
- 按样本、变量、固定真实时间片分组，每个观测输出只使用同组 t_j<=t_i 的前缀。
- 同时间的观测一起纳入，排列不应改变结果；保留重复观测，不插值或采样。
- 时间片内相对位置进入学习时间编码，没有强制单调衰减。
- 输出回到每个观测点，加在原节点隐藏编码上，静态基线接收端保持不变。
- 为稳定前缀 exp/cumsum，logit 使用 8*tanh(logit/8) 限幅，偏置初始化0。
- 使用原始记录归一化时间的固定片界；不是滑动窗口，跨片不直接卷积。

初始时间片宽度沿用 t-PatchGNN 的常用设置：Activity=300ms，MIMIC/PhysioNet=8h，USHCN=2个月。
模型参数 ttcn_window_size 使用归一化时间单位，分别为300/4000、8/48、8/48、2/48。
可通过各数据集独立模板修改后另做时间片大小消融，不随 seed 改变。

## 效率与边界

生成每个观测的 input×output 滤波器，按长度的2次幂分桶后做前缀加权和。
每桶 padding 少于2倍，不构造观测对×隐藏维张量，不逐接收节点循环，不截断观测。
滤波器尺寸为 (time_dim+1)*hidden_dim；实际激活存储仍随观测数、维度增长。
查询 attention 仍有查询×来源的开销，因此不宣称整个网络线性复杂度。
空角色、无外生、静态基线和未来 Y 隔离沿用原数据/查询协议。
未来 X 可以在自身时间片内读取此前 X，但不会通过特征编码提前进入历史 X 或历史 Y。

## 训练

入口：scripts/run_ttcn_mpgnn_multiseed.sh，默认4个数据集、seed=2025/2026/2027、JOBS=3。
USHCN batch_size=192，其它=32；50轮、原早停、split_seed=42，查询不变。
运行时明确指定 --device cuda:0；使用主目录已有数据的绝对路径。
输出根目录：results/ttcn_mpgnn_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/。
各 seed 独立保存，summary_mean_std.csv 汇总均值与样本标准差。
显存不足可将 JOBS 改为1；CHECKPOINT_MESSAGES=1 只重算查询 attention，不重算 TTCN。

验证：tests/test_ttcn_mpgnn.py 对照稠密 TTCN 前缀输出/梯度、同刻/同变量/片边界、
静态与输入模式、未来 X 可见性、12份配置和三个 seed×四个数据集微型训练。
需在真实数据与GPU上评估效果，不保证优于Triple-MPGNN。

CPU合成基准（batch=32、每变量24个历史点、5次前向+反向）中位耗时：Triple=72.3ms、TTCN=258.5ms。
滤波器生成和多通道累积比原始均值昂贵，本实现不承诺提速。该数字不代表真实GPU的每轮训练耗时。
原始记录见 reports/ttcn_mpgnn_cpu_b32.json；可通过 benchmark_causal_graph_mpgnn.py 的 ttcn_mpgnn 变体复测。

## 模块级 CPU profiling

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/profile_ttcn_mpgnn.py`
复现 batch32、24个历史时刻、12变量，预热2步后测3步，生成 /tmp/ttcn_stage_profile.json。
Profiler 自身有开销，不能把该表与普通计时直接混合：

| 阶段 | Triple-MPGNN ms/step | TTCN-MPGNN ms/step |
|---|---:|---:|
| 特征前向 | 9.44 | 83.12 |
| 融合前向 | 4.13 | 5.32 |
| Y查询前向 | 5.76 | 6.14 |
| X查询前向 | 5.96 | 6.01 |
| 完整反向 | 30.99 | 97.12 |

两路滤波器 MLP 前向合计仅3.59ms；主要新增成本是N×D×F（F=9）的系数/加权输入、
索引与分桶写入、限幅tanh、exp和两套前缀cumsum及其反向。
在这个输入中10752个有效观测生成3096576个滤波系数，单份float32系数约12.4MB；
存在多份中间张量与梯度，这不是峰值显存测量。
CPU主要self算子：mul17.46ms、index15.08ms、tanh14.99ms、cumsum12.24ms、index_put12.10ms。
这些是完整前向+反向的算子累计，部分算子也用于其它模块，不应全部归为TTCN的净增量。
GPU上的动态unique/nonzero/item可能额外导致调度或同步开销，本机无GPU证据，尚不能量化。
报告：reports/ttcn_stage_profile_cpu_b32.json。未因这次profiling改动模型算法。

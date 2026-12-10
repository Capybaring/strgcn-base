# CausalGraphMPGNN：内容因果图注意力 + 时间衰减 X→Y MPGNN

这是本轮新结构，模型名 `CausalGraphMPGNN`。原 `DecayMPGNN` 和旧配置保留供历史结果复现；
新训练使用 `run_causal_graph_mpgnn.sh`，不要沿用旧 GRU 入口。

本轮把时间衰减放到 MPGNN 消息聚合，attention 始终不加衰减偏置。
默认 `TIME_DECAY=1`，`TIME_DECAY=0` 为无衰减对照。开关现在只控制 MPGNN，
不再表示 fe98f8a 版本的 attention 衰减。
固定正余弦时间编码、因果时间掩码、数据处理和损失均保留。

## 结构和方向

1. 共享节点编码：`Linear([value || fixed sin/cos(time)]) + variable embedding`。
2. 特征提取：X、Y 分开执行因果图注意力，两路共享编码器参数；X 包含历史与声明已知的未来 X，
   Y 只包含历史 Y。logit 始终为 `QK^T/sqrt(d_head)`，屏蔽晚于接收节点的来源。
   没有 GRU/LSTM，没有状态递推；没有 DCF、滞后矩阵 A 或 log A。
3. 融合：仅**历史 X→历史 Y**。`message_j = MLP(LN(H_X_j + type_j))`，
   `weight_ij = exp(-softplus(rate)*(t_i-t_j))`（仅合法历史 X，静态来源权重固定为1），
   `mean_i = sum(weight_ij*message_j) / legal_source_count`，
   `Y_i' = Y_i + Drop(MLP([LN(Y_i+type_i) || mean_i]))`。
   空邻域保持 Y 不变，X 在融合中始终不更新。这里的消息函数是来源端 MLP，
   接收端条件放在 update MLP；不采用逐边非线性拼接 MLP，以避免边×隐藏维度的计算。
   衰减率是 MPGNN 的单个可学习正标量，初始为 softplus(0)=log(2)，时间单位沿用归一化时间。
   分母仍为合法消息数，不改成权重和，因此单一动态来源也会随年龄衰减。
   关闭开关时严格使用原始前缀均值。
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
- X→Y 聚合用排序时间的并行指数衰减前缀扫描和 searchsorted 精确实现。
  扫描在 O(log N_X) 个批量张量步骤中构造前缀，再衰减到 Y 时刻；没有逐节点 Python 循环，
  没有逐边隐藏特征。所有指数的参数非正，避免 exp(+rate*time) 的溢出问题。
  静态消息另做普通前缀和，不施加衰减。关闭衰减时使用原 O(N_X D) 前缀和。
- 默认关闭 checkpoint，减少反向重算；显存需要时设置 `CHECKPOINT_MESSAGES=1`。
- 调度元数据按 batch 传到 CPU 一次，不在内层逐观测读取 CUDA 标量。
- 图注意力仍是二次节点对计算，并非线性 attention；实际 CUDA 内核由硬件/版本/精度决定。

## 主目录运行

已有数据位于 `/home/ybhuo/hq/STRGCN/data`，原训练环境内执行：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo TIME_DECAY=1 BATCH_SIZE=32 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn.sh activity --device cuda:2
```

默认最多50 epochs、seed3407、D32/H4、1层特征注意力、1层定向融合，早停保留，结果独立保存到
`results/causal_graph_mpgnn_message_decay_FullExo/<时间戳_PID>/FullExo/activity/`。
无衰减对照保存到 `results/causal_graph_mpgnn_no_time_decay_FullExo/`；manifest、
生成的config和metrics记录开关及位置。Python入口默认 MPGNN 衰减，添加 `--no-time-decay` 关闭。
前5个训练batch打印 `BATCH_TIMING`；首步包含预热，不用于稳定吞吐比较。

四个 record 数据集依次运行，把 `activity` 改为 `records`。输入消融使用 `INPUT_MODE=HistExo`
或 `NoExo`，`INPUT_MODE=compare` 先全部 FullExo 再全部 NoExo。
processed 数据集单独用名称，如 `BE`，并通过 `PROCESSED_DATA_ROOT` 指定目录。
旧 v2 checkpoint 的结构与本版不同，应重新训练；旧结果、原始数据都不改写。

## 验证与基准

```bash
python -m pytest -q tests/test_causal_graph_mpgnn.py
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

测试涵盖内容 attention 显式公式、两种 MPGNN 设置的SDPA/reference及checkpoint梯度、
同seed公共参数初始化一致、单来源实际衰减/静态来源不衰减、开关/config/manifest一致性、
稠密指数加权消息与稳定前缀扫描的输出/梯度等价（含极大时间间隔）、普通稠密均值与前缀和
输出/梯度等价、方向限制、未来 X 和标签隔离、静态基线、padding、同时间点、样本/查询独立性，
以及四个record和processed DAG的完整微型训练、验证、测试与导出。

# CausalGraphMPGNN：相对时间分组 K 门控 + 原始 X→Y MPGNN

这是本轮新结构，模型名 `CausalGraphMPGNN`。原 `DecayMPGNN` 和旧配置保留供历史结果复现；
新训练使用 `run_causal_graph_mpgnn.sh`，不要沿用旧 GRU 入口。

本轮只在特征 attention 的 K 上加入相对时间门控，撤回 MPGNN 消息衰减。
默认 `TIME_KEY_GATE=1`，`TIME_KEY_GATE=0` 为内容 attention 对照。
`TIME_DECAY` 开关已撤回，模型和 MPGNN 都没有指数衰减项。
固定正余弦时间编码、因果时间掩码、数据处理和损失均保留。

## 结构和方向

1. 共享节点编码：`Linear([value || fixed sin/cos(time)]) + variable embedding`。
2. 特征提取：X、Y 分开执行因果图注意力，两路共享编码器参数；X 包含历史与声明已知的未来 X，
   Y 只包含历史 Y。每头的 K 维度分为2组（不能被2整除时为1组），按相对时间调制：
   `g_ij = 1 + 0.5*tanh(W*phi(t_i-t_j))`，
   `score_ij = q_i^T (k_j * g_ij) / sqrt(d_head)`。Q/V 保持原投影。
   W 零初始化，因此初始 g=1，公共参数与对照同seed初始化一致。
   phi 使用归一化时间间隔的 `age/(1+age)` 和1、4周期的正余弦成分；静态来源 phi=0。
   门控值在(0.5,1.5)内，不强制旧观测权重单调降低；因果时间掩码保持原样。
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

- 所有样本的 X/Y 节点一次分组为 `[2B, L_group, D]`，跨样本批量计算；未启用门控的 attention 使用 SDPA。
- 接收节点分块，默认上限256；根据 batch、head、source 长度和4194304个 score 元素预算
  自动缩小块，减少大注意力 mask 的峰值。最小块为1；预算不是整个模型显存的硬上限。
- K门控按组计算 q/k 部分点积，再与门控相乘后做 causal softmax 和 V 聚合。
  只生成分组分数和5维时间基，不展开边×完整隐藏维度的K。特征门控使用显式分组算子，
  内容 attention 对照和查询仍用 SDPA，避免可学习 mask 迫使 SDPA 退回普通内核并重复计算点积。
- X→Y 聚合恢复原排序时间 prefix sum + searchsorted，不带任何消息衰减。
- 默认关闭 checkpoint，减少反向重算；显存需要时设置 `CHECKPOINT_MESSAGES=1`。
- 调度元数据按 batch 传到 CPU 一次，不在内层逐观测读取 CUDA 标量。
- 图注意力仍是二次节点对计算，并非线性 attention；实际 CUDA 内核由硬件/版本/精度决定。

## 主目录运行

已有数据位于 `/home/ybhuo/hq/STRGCN/data`，原训练环境内执行：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo TIME_KEY_GATE=1 BATCH_SIZE=32 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn.sh activity --device cuda:2
```

默认最多50 epochs、seed3407、D32/H4、1层特征注意力、1层定向融合，早停保留，结果独立保存到
`results/causal_graph_mpgnn_time_key_gate_FullExo/<时间戳_PID>/FullExo/activity/`。
内容 attention 对照保存到 `results/causal_graph_mpgnn_content_attention_FullExo/`；manifest、
config和metrics记录开关。Python入口默认门控，添加 `--no-time-key-gate` 关闭。
前5个训练batch打印 `BATCH_TIMING`；首步包含预热，不用于稳定吞吐比较。

四个 record 数据集依次运行，把 `activity` 改为 `records`。输入消融使用 `INPUT_MODE=HistExo`
或 `NoExo`，`INPUT_MODE=compare` 先全部 FullExo 再全部 NoExo。
processed 数据集单独用名称，如 `BE`，并通过 `PROCESSED_DATA_ROOT` 指定目录。
旧 v2 checkpoint 的结构与本版不同，应重新训练；旧结果、原始数据都不改写。

## 验证与基准

本轮CPU单线程合成基准，B32、D32/H4、336观测+48查询/样本，forward+MSE+backward
中位数：内容 attention 141.47ms，时间K门控546.55ms；参数36705/36745。
门控显式算子有明显计算开销，不代表GPU吞吐或精度。记录见 `reports/time_key_gate_cpu_b32.json`。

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

测试涵盖显式逐边 K 向量门控与分组实现的输出/梯度等价、SDPA/reference及checkpoint梯度、
同seed公共参数初始化和初始输出一致、静态来源门控恒等、开关/config/manifest一致性、普通稠密均值与前缀和
输出/梯度等价、方向限制、未来 X 和标签隔离、静态基线、padding、同时间点、样本/查询独立性，
以及四个record和processed DAG的完整微型训练、验证、测试与导出。

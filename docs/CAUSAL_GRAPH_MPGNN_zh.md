# CausalGraphMPGNN v2：历史双向编码 + 单向 X→Y MPGNN + 因果未来 X

这是本轮新结构，模型名 `CausalGraphMPGNN`。原 `DecayMPGNN` 和旧配置保留供历史结果复现；
新训练使用 `run_causal_graph_mpgnn.sh`，不要沿用旧 GRU 入口。

## 结构和方向

1. 共享节点编码：`Linear([value || fixed sin/cos(time)]) + variable embedding`。
2. 历史特征提取：历史 X、历史 Y 分开双向执行图注意力，共享编码器参数。窗口内部不再限制
   来源早于接收节点；每头 logit 为 `QK^T/sqrt(d_head) - softplus(rate)*abs(receiver_time-source_time)`。
   历史编码完成后，未来 X 复用同一组特征层，读取固定的历史 X 表示和不晚于自身的未来 X；
   logit 采用非负时间差衰减并加因果掩码。每层都阻止更晚未来 X 进入较早未来 X。
   没有 GRU/LSTM，没有状态递推；没有 DCF、滞后矩阵 A 或 log A。
3. 融合：仅**历史 X→历史 Y**。`message_j = MLP(LN(H_X_j + type_j))`，
   `mean = sum(message_j for ALL historical X_j) / historical_X_count`，
   `Y_i' = Y_i + Drop(MLP([LN(Y_i+type_i) || mean_i]))`。
   空邻域保持 Y 不变，X 在融合中始终不更新。这里的消息函数是来源端 MLP，
   接收端条件放在 update MLP；不采用逐边非线性拼接 MLP，以避免边×隐藏维度的计算。
4. 未来 Y 查询只由目标时间和变量身份初始化，先读取融合后的全部历史 Y，再只读取时间不晚于
   查询的已知未来 X，不直接查询历史 X。两次查询参数独立，不额外加时间衰减。
   没有可用未来 X 时，第二次查询为恒等映射，保留第一次查询结果。
5. 标量 MLP 输出未来 Y。保留原 MSE、变量宏平均、数据划分和 FullExo/HistExo/NoExo 协议。

未来 X 不进入历史 X/Y，未来 Y 真值从不进入输入；不同未来查询不互相作为消息来源。
历史 X 通过 MPGNN 和未来 X 编码两条间接路径参与预测。HistExo/NoExo 没有未来 X 查询来源。
静态 X 只保留最早基线、不作为特征提取的更新接收端，作为注意力来源时没有年龄惩罚。
类型嵌入在注意力 Q/K/V 及融合 MLP 中使用；时间仍采用数据适配器给出的归一化实际时间。

## 计算效率

- 所有样本的历史 X/Y 分组为 `[2B, L_history, D]`，未来 X 单独为 `[B, L_future, D]`，
  跨样本批量执行四维 SDPA。历史与未来共享参数，不增设一套编码器。
- 接收节点分块，默认上限256；根据 batch、head、source 长度和4194304个 score 元素预算
  自动缩小块，减少大注意力 mask 的峰值。最小块为1；预算不是整个模型显存的硬上限。
- X→Y 均值每个样本只做一次 masked sum/count，并广播给历史 Y，不显式枚举所有边；
  聚合复杂度为 O((N_X+N_Y)D)，没有前缀搜索或边×隐藏维度的中间张量。
- 默认关闭 checkpoint，减少反向重算；显存需要时设置 `CHECKPOINT_MESSAGES=1`。
- 调度元数据按 batch 传到 CPU 一次，不在内层逐观测读取 CUDA 标量。
- 图注意力仍是二次节点对计算，并非线性 attention；实际 CUDA 内核由硬件/版本/精度决定。

## 主目录运行

已有数据位于 `/home/ybhuo/hq/STRGCN/data`，原训练环境内执行：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo BATCH_SIZE=32 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn.sh activity --device cuda:2
```

默认最多50 epochs、seed3407、D32/H4、1层共享特征注意力、1层定向融合，早停仍为patience5，结果独立保存到
`results/causal_graph_mpgnn_FullExo/<时间戳_PID>/FullExo/activity/`。
前5个训练batch打印 `BATCH_TIMING`；首步包含预热，不用于稳定吞吐比较。

四个 record 数据集依次运行，把 `activity` 改为 `records`。输入消融使用 `INPUT_MODE=HistExo`
或 `NoExo`，`INPUT_MODE=compare` 先全部 FullExo 再全部 NoExo。
processed 数据集单独用名称，如 `BE`，并通过 `PROCESSED_DATA_ROOT` 指定目录。
本版改变了信息流，应重新训练。manifest的architecture_version和metrics的graph_operator记录v2，
旧 CausalGraphMPGNN v1/DecayMPGNN 的结果不与新版混用；旧结果、原始数据都不改写。

## 验证与基准

本次同机前后对照，CPU单线程、B32、D32/H4、每样本336观测+48查询，一次预热后三次
forward+MSE+backward中位数：v1为101.49ms，v2为75.70ms，耗时约降低25.4%。
参数量均为36709；不含数据、optimizer、验证，且信息流已变化，不能据此推断精度或GPU吞吐。
记录见 `reports/causal_graph_mpgnn_v2_history_cpu_b32.json`。下方v1旧表为另一轮测量，不与本轮混算。

```bash
python -m pytest -q tests/test_causal_graph_mpgnn.py
python scripts/benchmark_causal_graph_mpgnn.py --device cuda:2 --batch-size 32 \
  --output /tmp/causal_graph_mpgnn_cuda_b32.json
```

以下为历史 CausalGraphMPGNN v1 的基准，不代表本版 v2 性能。PyTorch 2.15.0、CPU 单线程，
相同合成输入（每样本336个观测+48个查询）、D32/H4、
训练模式、一次预热后三次 forward+masked-MSE+backward 中位数：

| 模型 | B=1 | B=32 |
|---|---:|---:|
| graph-only/no-R | 7.67ms | 207.75ms |
| 上轮优化 DecayMPGNN v2 | 63.03ms | 2319.11ms |
| CausalGraphMPGNN v1 | 7.54ms | 218.42ms |

v1相对 DecayMPGNN v2，B32约10.62倍。使用各入口默认 checkpoint/块配置，模型参数与运算均不同，
这是架构吞吐比较，不能解释成同一模型的无损加速或精度提升。基准不含数据加载、optimizer、
验证，也不是实际 Activity 数据/GPU 测量。原始结果在 `reports/causal_graph_mpgnn_cpu_b*.json`。

测试涵盖双向/因果 attention logit 公式、SDPA/reference及checkpoint梯度、全历史 masked mean
与稠密边输出/梯度等价、多层历史/未来隔离、晚期历史影响早期历史、未来 X 的间接泄漏隔离、
仅查询未来 X、空分支、静态基线、padding、同时间点、样本/查询独立性和默认50轮，
以及四个record和processed DAG的完整微型训练、验证、测试与导出。

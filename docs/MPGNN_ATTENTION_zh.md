# MPGNNAttention：两路 MPGNN 特征 + X→Y 图注意力融合

基于最新 TripleMPGNN，仅把最后一个 X→Y 融合 MPGNN 替换为图注意力。
新增独立模型 MPGNNAttention、config/MPGNNAttention 和 scripts/run_mpgnn_attention.sh / .py。
TripleMPGNN、CausalGraphMPGNN 与旧 DecayMPGNN 的入口保留。

## 结构

1. 共享原值/时间/变量节点编码，角色和静态类型嵌入沿用 TripleMPGNN。
2. X、Y 分别进入独立的因果 MPGNN 特征提取，直接复用 RolePrefixMPGNN。
   采用来源 MLP、合法来源均值和残差更新，通过排序前缀和实现。
   X 包括历史及声明已知的未来 X，Y 只有历史；两路互不读取，来源时间不晚于接收时间。
3. 最后融合换成历史 X→历史 Y 的图注意力：

   `Q = W_Q LN(H_Y + type_Y)`

   `K = W_K LN(H_X + type_X)`，`V = W_V LN(H_X + type_X)`

   `legal_ij = source_j is historical X and t_j <= t_i`

   `message_i = W_O Concat_heads(softmax_j(Q_i K_j / sqrt(d) + mask) V_j)`

   `u_i = H_Y_i + Drop(message_i)`

   `fused_Y_i = u_i + Drop(FFN(LN(u_i)))`

   采用现有 CausalGraphAttention 的标准内容 attention；保留零 K/V 空来源槽。
   只更新历史 Y，X 不更新。未来 X 不进入融合，空合法邻域保持 Y 不变。
4. 查询与 TripleMPGNN 相同：目标时间和变量身份初始化，先读融合后的历史 Y，
   再读时间不晚于目标时刻的历史/已知未来 X。最后标量 MLP 预测 Y。

默认1层时，模块是 **2个特征 MPGNN + 1个融合图注意力 + 2个查询注意力**。
LAYERS=N 时是2N个特征 MPGNN，融合图注意力仍为1层。
不包含 GRU/LSTM、时间衰减、神经关系矩阵、独立时序图或 DCF。
LAG_DCF=1 / TIME_DECAY=1 和对应 Python 开关会报错，避免误以为启用了这些模块。

输入协议、数据划分、缩放、损失、静态基线去重和时间方向沿用 TripleMPGNN。
静态 X 不在特征阶段更新，作为历史融合来源时仍保留静态角色嵌入。
模型不读取未来 Y 标签，且保持逐节点时间前缀隔离。

## 效率

两路特征使用前缀和 MPGNN，不构造全量特征图边。
融合为分块 SDPA，来源额外限制为历史 X；没有逐边隐藏特征 MLP 或神经关系矩阵估计。
CHECKPOINT_MESSAGES=1 可以对融合和查询注意力进行反向重算；默认关闭。
score 预算只用于分块，不是整个模型显存硬上限。

## 四数据集运行

代码同步后，在服务器主目录执行：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master
unset BATCH_SIZE

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo LAG_DCF=0 TIME_DECAY=0 EPOCHS=50 PROFILE_STEPS=5 \
bash scripts/run_mpgnn_attention.sh records --device cuda:2
```

默认依次运行 Activity、MIMIC、PhysioNet、USHCN，最多50轮，保留早停。
USHCN batch size=192，其余三个为32；不再用 BATCH_SIZE=32 覆盖四个数据集。
如要刻意覆盖批大小，可以显式设置 BATCH_SIZE。

输出目录：
`results/mpgnn_attention_no_time_decay_FullExo/<时间戳_PID>/FullExo/<dataset>/`。
每个数据集目录有 config.yaml、run.log、checkpoints/、results/；顶层保存 manifest 和汇总。
NoExo/HistExo 分别使用 INPUT_MODE=NoExo / HistExo；compare 先全部 FullExo 后全部 NoExo。
NoExo 时没有 X 来源，融合和 X 查询保持接收表示不变；Y 特征和 Y 查询仍工作。

本版与 TripleMPGNN 的融合参数结构不同，请独立训练；不改写旧数据和结果。
与旧 DecayMPGNN v2 相比，本版没有衰减记忆和神经关系矩阵，其 MPGNN 也是新版前缀均值实现。

## 检查

```bash
python -m pytest -q tests/test_mpgnn_attention.py tests/test_triple_mpgnn.py tests/test_causal_graph_mpgnn.py tests/test_dcf_lag.py
python scripts/benchmark_causal_graph_mpgnn.py --device cuda:2 --batch-size 32 \
  --variants triple_mpgnn mpgnn_attention --output /tmp/mpgnn_attention_cuda_b32.json
```

测试涵盖融合的显式稠密 attention 输出/梯度、分块/checkpoint、两路特征与 TripleMPGNN 一致、
未来 X 和标签隔离、静态基线、padding、变长 batch、三种输入模式、四个 record 和 processed 的完整微型训练。
默认四数据集/50轮及 USHCN=192 的配置生成也有检查。
CPU 合成基准写入 reports/mpgnn_attention_cpu_b32.json，不代表真实 GPU 速度或精度结果。

# TripleMPGNN：三路 MPGNN，DCF 默认关闭

这是独立版本，模型名 TripleMPGNN。原 CausalGraphMPGNN 的配置、入口和默认 DCF 开关保留。
新入口为 scripts/run_triple_mpgnn.sh / .py，独立配置位于 config/TripleMPGNN。

## 三个模块

1. X 特征 MPGNN：历史 X 和声明已知的未来 X，来源不晚于接收节点。
2. Y 特征 MPGNN：只读取历史 Y，来源不晚于接收节点。
3. X→Y 融合 MPGNN：只有历史 X 可向历史 Y 传播，来源不晚于接收节点，仅更新 Y。

前两路不再使用图注意力，分别使用独立参数；默认各1层，加融合共3个 MPGNN。
LAYERS=N 时有 N 层 X 特征和 N 层 Y 特征，加1层融合，总共2N+1个 MPGNN 算子。
节点仍为原观测点，不引入 patch、插值、观测采样或截断。
时间编码、变量和角色嵌入、静态基线去重、输入协议和损失沿用原实现。

每个 MPGNN 的消息与更新采用当前融合模块的来源端 MLP 和残差 MLP：

`m_j = MLP_msg(LN(h_j + type_j))`

`mean_i = sum(m_j for legal sources j) / legal_source_count`

`h_i_new = h_i + Drop(MLP_upd([LN(h_i+type_i) || mean_i]))`

特征路的合法邻居为同角色且 t_j<=t_i 的有效观测（包含自己与同时间观测）。
X/Y 特征路互不读取；融合只沿 X→Y。空邻域保持接收节点不变。
静态 X 只保留最早基线，不作为特征更新接收端，但仍可作为消息来源。

后续查询注意力保持原样：目标时间+变量身份初始化，先读取融合历史 Y，再读取时间可见的历史/未来 X。
因此“三路 MPGNN”指特征提取和融合，预测端仍有两个标准交叉注意力模块。
没有 GRU、独立时序图或时间衰减；TIME_DECAY=1 会被拒绝，避免误标实验。

## DCF 与效率

默认 LAG_DCF=0，直接模型实例 TripleMPGNN(...) 和 YAML 模板也都默认关闭。
如果显式设置 LAG_DCF=1，DCF 仅辅助第3个融合 MPGNN，两个特征模块保持原样。
启用 DCF 时仍遵守已有的历史原始观测统计协议；默认关闭时无 DCF 估计开销。

三个均值聚合全部使用排序时间前缀和及 searchsorted，不构造全量观测边或边×隐藏维度张量。
主要计算量来自节点 MLP，查询注意力仍有目标×来源的计算。
CHECKPOINT_MESSAGES=1 仅影响查询注意力的重算，前缀 MPGNN 不需要 attention checkpoint。

## 主目录运行

默认 batch size：USHCN=192，Activity/MIMIC/PhysioNet=32。批量运行时不要设置 `BATCH_SIZE=32`；如环境中已导出该变量，先执行 `unset BATCH_SIZE`。显式设置 `BATCH_SIZE` 仍可覆盖所有所选数据集，用于有意的批大小消融。

代码同步后，使用现有数据目录运行全部四个数据集：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo LAG_DCF=0 TIME_DECAY=0 \
EPOCHS=50 PROFILE_STEPS=5 \
bash scripts/run_triple_mpgnn.sh records --device cuda:2
```

默认依次运行 Activity、MIMIC、PhysioNet、USHCN，最多50轮，保留早停。
单数据集可以把 records 改为 activity 等名称。NoExo 改为 INPUT_MODE=NoExo；
该模式只保留 Y 特征 MPGNN 和 Y 查询的信息通路，X 路和 X→Y 聚合没有有效输入。
HistExo 使用 INPUT_MODE=HistExo；INPUT_MODE=compare 先跑全部 FullExo 再跑全部 NoExo。

输出目录：
`results/triple_mpgnn_no_time_decay_FullExo/<时间戳_PID>/FullExo/<dataset>/`。
NoExo 的目录名对应改为 NoExo，启用 DCF 则增加 dcf_lag 前缀。
每个数据集目录包含 config.yaml、run.log、checkpoints/ 和 results/；顶层保存 manifest 和汇总。
新版本模型参数和旧图注意力版本不同，需要独立训练和结果目录。

## 验证

```bash
python -m pytest -q tests/test_triple_mpgnn.py tests/test_causal_graph_mpgnn.py tests/test_dcf_lag.py
python scripts/benchmark_causal_graph_mpgnn.py --device cuda:2 --batch-size 32 \
  --variants no_lag triple_mpgnn --output /tmp/triple_mpgnn_cuda_b32.json
```

测试包含双路前缀 MPGNN 对稠密边均值的输出/梯度等价、时间方向、X/Y 隔离、未来 X 可见性、
静态基线、padding、变长 batch、NoExo/HistExo、默认四数据集/50轮和 record/processed 完整微型训练。
旧模型数学、DCF 和 CLI 回归继续保留。CPU 合成对照记录在 reports/triple_mpgnn_cpu_b32.json。
基准不含数据、optimizer 和验证，不作为真实 GPU 耗时或预测精度证据。

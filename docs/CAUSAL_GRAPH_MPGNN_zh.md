# CausalGraphMPGNN：独立时序图辅助关系注意力

## 结构

1. 节点仍为观测点：`h_i = Linear([value_i || fixed sin/cos(time_i)]) + E_variable`。
   未来 Y 的真实数值不进入任何编码，padding 和关闭的未来 X 不进入编码。
2. 独立时序图按 **样本 × 变量 × 部分** 分组：历史 Y、历史 X、已知未来 X 分开。
   每组只连接同一变量的观测；组内双向、自连接，真实归一化时间差可为正负。
   不引入跨变量边，也不把同一变量的历史和未来合并汇聚。
3. 时序边特征为 `phi(dt)=[dt/(1+|dt|), |dt|/(1+|dt|), sin(pi*dt), cos(pi*dt), sin(4*pi*dt), cos(4*pi*dt)]`。
   每头通过可学习线性组合得到时间关系分数，再对该组有效来源做 softmax。
   `beta_ij^r = softmax_j(w_r^T phi(t_i-t_j))`；
   `m_i = W_o Concat_r(sum_j beta_ij^r W_v^r LN(h_j))`；
   `u_i = h_i + Drop(m_i)`；`u_i = u_i + Drop(FFN(LN(u_i)))`。
   对有效 u 做均值汇聚得到 g_(variable,segment)，维度与隐藏节点一致，默认32。
   每次 forward 只计算这一层时序图和汇聚，后续关系图各层复用同一组 g。
   时间关系可以非单调，不预设越远越弱，没有 GRU、ODE 或显式滞后矩阵。
4. 关系图保留当前 X/Y 两路 attention：X 包含历史与已知未来，Y 为历史。
   时序特征辅助 Q/K，而不改变 V：
   `q_i = W_Q LN(h_i+type_i) + U_Q LN(g_(c_i,segment_i))`；
   `k_i = W_K LN(h_i+type_i) + U_K LN(g_(c_i,segment_i))`；
   `v_i = W_V LN(h_i+type_i)`。
   这是对独立归一化后的 [h || g] 做拼接投影的等价分解，U_Q/U_K 按变量组计算一次，
   再映射回节点。仍为标准 `softmax(QK/sqrt(d)+mask)V`，保留残差、FFN、空来源槽和直接时间掩码。
   不再使用 softmax 后时间衰减。时序图和关系图参数独立，整体端到端联合训练。
5. MPGNN 不变：历史 X→历史 Y，且来源时间不晚于接收节点；来源 MLP、合法来源均值、残差 MLP 更新。
   采用排序前缀和及 searchsorted，不施加时间衰减，仅更新 Y。
6. 查询不变：目标时间+变量身份初始化，先查询融合历史 Y，再查询历史/已知未来 X。
   查询不拼接 g、不施加衰减；保留其直接时间掩码。最后标量 MLP 输出未来 Y。

静态 X 仍只保留最早基线，不作为关系 attention 的更新接收端；其时序组只有一条基线，
不人为制造静态观测之间的时间间隔。数据处理、划分、归一化、损失和原始结果不改动。

## 全片段共享特征的范围

按本轮约定，g 对整个变量/部分一次汇聚，不按接收时刻或目标时刻构造前缀。
所以即使直接 attention/MPGNN/query 边的时间掩码保留，较晚观测仍可能通过共享 g 影响较早节点。
本版 protocol/manifest 明确记录 prefix_causal=false，不宣称严格的逐节点时间隔离。
历史 X 和未来 X 的 g 分开，未来 X 仍没有进入历史 Y 的通路；未来 Y 真值始终不进入输入。

## 效率

- 时序图只计算同变量边，边数为各变量/部分观测数平方之和，不构造全部跨变量时间边。
- 组按长度的2次幂范围分桶，桶内按实际最大长度 padding，不截断、采样或插值原观测。
- 接收节点分块，根据 score 预算缩小块。边上只有6维时间基和每头标量分数，
  不构造边×隐藏维度消息张量；节点 V 投影只算一次。
- 关系 attention 和查询仍可使用 SDPA；MPGNN 继续使用前缀和。
- 默认关闭 checkpoint；显存紧张可设 CHECKPOINT_MESSAGES=1，对时序图和 attention 重算。
- 这些算子仍包含二次图边计算，score 预算不是整个模型显存的硬上限。

## 主目录命令

代码同步后，在原训练环境中执行：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo TEMPORAL_GRAPH=1 TIME_VALUE_GATE=0 \
EPOCHS=50 BATCH_SIZE=32 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn.sh --device cuda:2
```

默认依次运行 Activity、MIMIC、PhysioNet、USHCN，最多50轮并保留早停。
结果写入新的 results/causal_graph_mpgnn_temporal_graph_qk_FullExo/<时间戳_PID>/。
只跑一个数据集时显式传 activity 等名称。NoExo 使用 INPUT_MODE=NoExo，
此时仍学习历史 Y 的时序特征；INPUT_MODE=compare 先全部 FullExo，再全部 NoExo。

对照配置：

- 新方案：TEMPORAL_GRAPH=1 TIME_VALUE_GATE=0（默认）。
- 普通内容 attention：TEMPORAL_GRAPH=0 TIME_VALUE_GATE=0。
- 上一版 softmax 后时间门控：TEMPORAL_GRAPH=0 TIME_VALUE_GATE=1。

两种时间模块不能同时开启，以避免混入额外变化。Python 对应 --temporal-graph /
--no-temporal-graph 和 --time-value-gate / --no-time-value-gate。
配置、manifest、metrics 均记录实际开关。新增参数与旧 checkpoint 不兼容，应重新训练。

## 验证

```bash
python -m pytest -q tests/test_variable_temporal_graph.py tests/test_causal_graph_mpgnn.py
python scripts/benchmark_causal_graph_mpgnn.py --device cuda:2 --batch-size 32 \
  --variants content_only time_value_gate temporal_graph_qk \
  --output /tmp/temporal_graph_qk_cuda_b32.json
```

新测试覆盖时序图稠密参考的输出和梯度、分块和 checkpoint、实际时间间隔的作用、
Q/K 拼接投影等价性、V 不拼接时序特征、变量/历史未来分组、标签隔离、padding、
静态基线、FullExo/HistExo/NoExo、默认四数据集/50轮，以及微型训练、验证、测试和导出。
旧门控和原始前缀 MPGNN 的数学/方向回归仍保留。

CPU 合成吞吐记录在 reports/temporal_graph_qk_cpu_b32.json，不等于实际数据或 GPU 耗时。
此前报告均为各自历史版本，不覆盖写入，不作为本版预测精度证据。

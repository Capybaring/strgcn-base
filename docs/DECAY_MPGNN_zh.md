# 双路时间衰减记忆、MPGNN 与软滞后路由

本入口新增独立模型 `DecayMPGNN`，保留所有旧模型和入口。两路内部均允许跨变量
消息传递，尚未启用外生通道独立。不是原始 DCF 或完整 GRU-D 的复现。

## 运行

环境沿用 `requirements-exen.txt`，不新增图学习或 ODE 依赖：

```bash
pip install -r requirements-exen.txt
# 单次 Activity；直接使用可见 GPU 编号，不强制覆盖调度器的设备映射。
bash scripts/run_decay_mpgnn.sh activity --device cuda:2
# 四个 record 数据集顺序运行：Activity、MIMIC、PhysioNet、USHCN。
bash scripts/run_decay_mpgnn.sh records --device cuda:2
# 输入消融，保持目标集合与数据划分一致。
INPUT_MODE=HistExo bash scripts/run_decay_mpgnn.sh activity --device cuda:2
INPUT_MODE=NoExo bash scripts/run_decay_mpgnn.sh activity --device cuda:2
# 先全部 FullExo，再全部 NoExo。
INPUT_MODE=compare bash scripts/run_decay_mpgnn.sh records --device cuda:2
# processed 数据集（包括 DIST）显式选择；默认不运行 DIST。
bash scripts/run_decay_mpgnn.sh BE --device cuda:2
# 只导出配置，不读取数据、不训练。
DRY_RUN=1 bash scripts/run_decay_mpgnn.sh records --device cuda:2
```

默认 30 epochs、早停 5、seed=3407、D=32、4 heads、1 层路内 MPGNN。
record 默认 batch=32，processed 沿用对应旧配置的 batch 和任务长度。每次创建新目录
`results/decay_mpgnn_<INPUT_MODE>/<时间戳>_<PID>/`，保留配置、manifest、日志、checkpoint、
预测、mask、变量/窗口索引、评价协议和汇总。`RUN_DIR` 可指定不存在的输出根目录。

可用环境变量：`PYTHON`、`TPATCH_DATA_ROOT`（默认 `data/tpatch-data`）、
`PROCESSED_DATA_ROOT`（默认 `data/processed`）、`BATCH_SIZE`、`EDGE_CHUNK`（默认64）、
`LAYERS`、`EPOCHS`、`SEED`。chunk 是执行分块，不裁剪时间邻域。
全部 Python 参数见 `python scripts/run_decay_mpgnn.py --help`。

## 数据流与节点信息

```text
真实观测：历史 Y、历史 X、声明已知的未来 X
                    |
共享编码 Linear([值 || 标准固定正余弦 P(t)]) + 变量 embedding
                    |
        +-----------+------------+
        |                        |
Y：逐变量衰减记忆          X：逐变量衰减记忆
   + 因果 MPGNN              + 因果 MPGNN
   允许跨 Y 变量             允许跨 X 变量
        |                        |
        +-------- X→Y lag SDPA --+
                    |
查询：目标时间 P(t) + 目标变量 embedding
                    |
依次读取融合后 Y 记忆、X 记忆（各有独立 Q/K/V）
                    |
预测头 → 未来 Y → 既有 MSE
```

动态节点严格使用 `h0=W[value || P(t)]+b+E_variable`。
`P(t)[2k]=sin(t/10000^(2k/D))`，`P(t)[2k+1]=cos(t/10000^(2k/D))`。
使用数据集已有连续时间单位/缩放，不换成观测序号。
角色、动态/静态 embedding 进入记忆、消息函数和 attention 的 Q/K/V；不改变该初始编码公式。

静态字段由 dataset packet 的 `baseline_ids` 提供，main 显式传给模型，不能从值推断。
静态背景只保留最早可用行，跳过状态递推、接收方动态图更新和滞后统计；其编码时间特征
置零，作为无衰减背景源。已有 record adapter 的未来 baseline 副本不重复计入记忆。

输入各列为 `[B,L]`，输出 `[B,L,1]`；只有 role=3 且有效的未来 Y 行进入损失。
role 0/1/2/3 分别表示历史 X、历史 Y、已知未来 X、未来 Y 查询。

## 两路提取：衰减记忆与 MPGNN

每个变量独立维护状态，记忆参数在变量和角色之间共享：

`s_minus = exp(-softplus(rate)*(t_current-t_previous)) * s_previous`

`s = GRUCell(mean(current_h0 + current_type), s_minus)`。

同变量同时间观测作为一个集合更新，随后每行保留自己的 h0 残差，避免依赖原始行排列。
这是 GRU-D 启发的逐变量记忆，不复制原始缺失值插补机制。

路内全连接候选边通过角色与时间限定。每层使用：

`message_ji = silu(Ws*h_j + Wr*h_i + E_same_or_cross_variable) * decay(Δt)`。

节点类型先进入源/目标表示；同变量/跨变量有独立正衰减率；静态源不衰减。
对合法邻居按数量取均值，再用 GRUCell 更新接收节点。没有 QK、邻居 softmax 或 attention。
两个角色图独立运行，不存在路内 Y→X 或 X→Y 的隐含路径。

## 软滞后相关：历史前缀统计，不是原始 DCF

每个 X/Y 变量对、每个头从变量 embedding 学习正的中心 ell 和宽度 sigma。
它们跨窗口共享；窗口/前缀条件化的是关系强度，不宣称每个窗口独立估计了新中心。
对原始历史动态值的观测对计算：

`w_pq = exp(-0.5*((t_y-t_x-ell)/sigma)^2) * 1[t_x<=t_y]`。

按 Y 时间累积 7 个充分统计量：`w, w*x, w*y, w*x², w*y², w*x*y, w²`。
每个接收时刻仅取不晚于它的 Y 前缀；因此不存在整窗统计对较早节点的泄漏。
从这些统计量得到局部加权 Pearson rho、质量 mass、集中程度
`n_eff=mass²/sum(w²)`。`n_eff` 不是独立样本数。
共享小网络输入 `[rho,rho²,log1p(n_eff),log1p(mass)]`，生成非正 log-strength。
负相关和正相关都保留，不能把负相关一律丢掉。

最终每条融合边的读取先验：

`log G_ij = log_strength_ab,h(prefix_i) - 0.5*((t_i-t_j-ell_ab,h)/sigma_ab,h)^2`。

`SDPA(Q_Y,K_X,V_X,attn_mask=causal_mask+log_G)` 仅聚合一次 V；不是用矩阵输出再融合。
没有统计支持/零方差时使用中性先验 `log G=0`，回退到内容 attention；静态源同样使用
中性背景先验。每个 attention 含固定零 K/V 槽，可以拒绝所有真实消息。
没有合法真实源时保持输入，输出投影不含 bias，避免空邻域伪消息。

原始 DCF 使用固定时间差硬分组与全局标准化贡献。本实现改为可学习高斯软分组和局部
加权 Pearson，属于研究实现。没有 Top-K、手调 lag bins/max 或新增辅助损失。
宽度收缩、稀疏支持及共同趋势仍可能造成伪相关；MSE 学出的路由不等于真实因果效应。

## 时间因果、损失与复杂度

- 观测编码器不含未来 Y 查询；标签先清零再做任何值运算。
- 所有消息、融合与查询读取满足 `source_time <= receiver/query_time`。
- 已知未来 X 只能更新其时刻之后的 X 状态、影响其时刻及之后的查询。
- 未来 X 从不进入历史关系估计。路内 X 无任何来自 Y 的消息。
- 查询之间无消息；改动一个目标的标签或添加另一个查询不影响其余预测。
- FullExo 是数据协议声明的未来 X 已知/oracle 条件，不能直接解释为真实部署可用。
- 保留现有划分、缩放、零值规则。record 用既有变量宏平均 MSE（既有 seen-fit 缩放）；
  processed 用既有点级训练 MSE、DAG train-standardized 评价和 checkpoint 选择。
  不同时修改这些实验协议，无 RevIN 或额外损失。

时间记忆按事件时间顺序更新，GPU 上仍含逐变量/时间循环。路内消息和软相关含两两观测
计算，receiver checkpoint/chunk 降低峰值激活但不改变最坏二次计算量。滞后统计复用前缀，
同一变量对的先验按变量组广播；仍应先小 batch 验证真实 GPU 吞吐，再放大实验。
不能把小样本 CPU 训练结果当作完整数据性能或显存结论。

## 验证

```bash
python -m pytest -q tests/test_decay_mpgnn.py
```

测试覆盖软相关与独立直接公式、路由归一化与零槽、SDPA/reference 和 checkpoint 梯度、
跨角色隔离、X 路跨变量路径、时间前缀、未来 X、标签与 padding 防泄漏、排列/同时间集合、
静态副本、FullExo/HistExo/NoExo，以及四个 record 数据集的合成小样本完整 CLI 训练导出。
数值稳定阈值仅作浮点保护，不是可调统计显著性阈值。

参考：
- GRU-D：https://pmc.ncbi.nlm.nih.gov/articles/PMC5904216/
- MPNN：https://proceedings.mlr.press/v70/gilmer17a.html
- DCF：https://adsabs.harvard.edu/pdf/1988ApJ...333..646E

### 本次验证记录

2026-12-08：Python 3.12.4、PyTorch 2.15.0、CPU。新模型及 ExEn / ExEnGraphTransformer / JointGraphTransformer 匹配回归共121项通过；追加 processed DAG 完整训练/评价导出测试1项通过，合计122项。新模型独立测试共18项。四个 record 训练均使用合成小样本、一轮训练；未执行完整真实数据或 CUDA 性能实验。shell 语法、单次 dry-run、17份配置及 diff 空白检查通过。

# 联合时空图 Transformer 完整预测网络

`JointGraphTransformer` 是独立预测网络：历史观测 → 节点编码 → 联合图注意力 → 历史汇聚 → 预测头。
它借鉴 STRGCN 将时间关系与变量关系合入同一张观测图的思路，用多头内容注意力替换图卷积。
这不是原论文的精确复现；不使用原来的 Chebyshev 卷积、Sandwich、密度或星形邻域。
已有的 `ExEnGraphTransformer` 和 `input_graph` 插件保留原义，便于与已有结果区分。

## 输入与信息边界

每个输入节点是一个真实历史观测 `(v_i,t_i,c_i)`，来自历史 X 或历史 Y。
**不使用未来 X，也不把未来 Y 查询作为图节点。**

数据批次仍保留未来 Y 的目标行，以沿用现有损失和结果导出格式。但模型先筛出角色 0/1
的历史观测，再执行节点编码和图注意力；角色 2 的未来 X 完全忽略，角色 3 的未来 Y
真实值也完全忽略。目标行的时间和变量 ID 只在输出头中选择需要预测的坐标，
不会成为图编码中的 Q、K、V 或可学习预测 token。

所有新配置将 `known_future_exogenous_var_ids: []`；`main.py` 对本模型强制该设置，
防止复制旧配置后重新引入未来 X。模型入口还会独立忽略批次中的未来 X。
预测任务的历史/未来划分由现有数据适配器按历史窗口边界产生，调用模型时应保持这些角色正确。

## 联合图计算

初始表示为

\[
h_i^{(0)}=W_xv_i+b_x+P_0(t_i)+E_{c_i}.
\]

历史节点之间使用因果邻域

\[
\mathcal N(i)=\{j: j\text{ 为历史观测},\ t_j\le t_i\}.
\]

该邻域包含自身和所有变量的合法历史节点；同刻观测互相可见。
变量 ID 用于查表学习关系，不用 ID 的数值差定义距离。
每层先进行 LayerNorm，对每个注意力头计算

\[
\ell_{ij}^{(\ell,h)}=
\frac{(W_Q^{(\ell,h)}\bar h_i)^\top(W_K^{(\ell,h)}\bar h_j)}{\sqrt{d_h}}
+\beta_t^{(\ell,h)}P_\ell(t_i)^\top P_\ell(t_j)
+\beta_c^{(\ell,h)}U_{c_i}^{(\ell,h)\top}V_{c_j}^{(\ell,h)},
\quad j\in\mathcal N(i).
\]

时间项和变量项是内容分数的可学习偏置，共同进入一次 softmax：

\[
\alpha_{ij}^{(\ell,h)}=\operatorname{softmax}_{j\in\mathcal N(i)}\ell_{ij}^{(\ell,h)},
\quad m_i^{(\ell,h)}=\sum_{j\in\mathcal N(i)}\alpha_{ij}^{(\ell,h)}W_V^{(\ell,h)}\bar h_j.
\]

随后使用标准的注意力残差和前馈残差：

\[
\tilde h_i=h_i^{(\ell)}+\operatorname{Dropout}(W_O\Vert_h m_i^{(\ell,h)}),
\quad h_i^{(\ell+1)}=\tilde h_i+\operatorname{Dropout}(\operatorname{FFN}(\operatorname{LN}(\tilde h_i))).
\]

X/Y 历史节点均更新，允许过去的 Y 影响后续 X 表示，也允许过去的 X 影响后续 Y 表示。
不会更新未来预测节点，因为编码图中没有这些节点。
实现复用已验证的 SDPA 层，把时间/变量偏置拼入扩展 Q/K，数学上仍是上述加法分数。
各层参数独立，共用同一因果邻域；没有先时间后变量的阶段划分。

## 不添加查询节点的预测头

保留可学习全局跳连 `H = γH^(L)+(1−γ)H^(0)`，`γ` 初始为 0.5，是未约束标量。
对于要预测的时间 `τ`、变量 `c`，计算历史编码的全局均值和该变量的均值：

\[
g(\tau)=\operatorname{mean}_{i:t_i\le\tau}H_i,
\qquad o_c(\tau)=\operatorname{mean}_{i:c_i=c,\ t_i\le\tau}H_i,
\]

\[
\hat y_c(\tau)=\operatorname{MLP}
([g(\tau)\Vert o_c(\tau)\Vert P_0(\tau)\Vert E_c\Vert I_g\Vert I_c]).
\]

空集合输出零向量，并用 `I_g,I_c` 表示是否存在历史观测。
时间排序后使用前缀和求均值，不执行未来目标到历史节点的交叉注意力。
正常预测范围位于历史窗口之后，因此同一窗口内不同未来时间共享历史汇聚表示，
由输出时间编码表达不同预测位置。损失和评估仍仅针对未来 Y，未来 X 无训练目标。

该头是为了先验证“去除查询节点”的简洁基线。均值压缩可能损失细粒度历史信息；
它不是密度校正或不确定性估计，也不保证优于旧的查询解码方式。
后续比较更强的预测头时，应保持历史输入、数据划分、监督变量和指标一致。

## 深度与计算量

默认 `n_layer=1`、隐藏维度 32、4 个注意力头。单层已经能看到所有合法过去观测，
因此无需靠增加层数扩大这部分邻域。但多层允许在邻居更新后的表示上再次建模，
并不与单层等价。建议用相同协议比较 1/2/3 层，再选择深度。

当前每条记录单独执行历史观测图，以接收节点分块限制注意力临时存储。
最坏时间复杂度仍为历史观测数的平方；分块和 SDPA 不会消除全局注意力的平方计算量。

## 运行

五个数据集，batch size 32，默认一层：

```bash
BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh all --device cuda:1
```

不跑 DIST 的四个记录数据集：

```bash
BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh records --device cuda:1
```

调整联合层数，或做仅历史 Y 的对比：

```bash
LAYERS=2 BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh records --device cuda:1
NO_EXOGENOUS=1 BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh records --device cuda:1
```

数据默认在 `data/tpatch-data` 和 `data/processed/DIST.npz`，可通过
`TPATCH_DATA_ROOT`、`DIST_DATA_PATH` 覆盖；`PYTHON` 可指定 Python 环境。
默认生成新的时间戳目录，包含逐数据集配置、日志、模型、指标和汇总 CSV/JSON；
已有输出目录不会被覆盖。`DRY_RUN=1` 只生成配置。运行结果的
`evaluation_protocol.json` 明确记录层数、历史输入和无查询节点约束。

另有 13 个 processed 配置可直接交给 `main.py`，沿用相应的数据集和评估协议；
这些协议的归一化和指标空间可能不同，不应把不同协议结果混作同一表格比较。

## 验证

`tests/test_joint_graph_transformer.py` 检查显式联合分数与 SDPA 一致、不同执行方式的梯度、
未来 X/Y 值隔离、图编码节点数量、因果性、批次/置换/空历史，以及五个数据集的一轮合成数据训练。
这些运行检查验证实现和协议，不是正式精度实验。

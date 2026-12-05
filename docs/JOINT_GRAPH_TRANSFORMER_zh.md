# 联合时空图 Transformer 完整预测网络

本文保留 v2/v3 历史版本的设计说明。当前默认已改为 v4：两次均值汇聚、
Top-K 关联选边、关闭额外时间偏置、启用声明已知未来 X，见
[当前模型公式与运行说明](SELECTED_JOINT_GRAPH_zh.md)。
以下“当前默认”等表述均指 v3 历史版本，不代表现行配置。

`JointGraphTransformer` 是独立预测网络：历史观测 → 节点编码 → 联合图注意力 → 变量级历史编码与汇聚 → 目标查询交叉注意力 → MLP。
当前默认是 v3 变量级记忆版；`memory_level: observation` 保留 v2 直接读取观测点的消融路径。
两条路径都没有 v1 的全局跳连混合与历史均值汇聚。
它借鉴 STRGCN 将时间关系与变量关系合入同一张观测图的思路，用多头内容注意力替换图卷积。
这不是原论文的精确复现；不使用原来的 Chebyshev 卷积、Sandwich、密度或星形邻域。
已有的 `ExEnGraphTransformer` 和 `input_graph` 插件保留原义，便于与已有结果区分。

## 输入与信息边界

每个输入节点是一个真实历史观测 `(v_i,t_i,c_i)`，来自历史 X 或历史 Y。
**不使用未来 X；未来 Y 的时间和变量身份仅作为解码查询，不进入历史图编码器。**

数据批次仍保留未来 Y 的目标行，以沿用现有损失和结果导出格式。但模型先筛出角色 0/1
的历史观测，再执行节点编码和图注意力；角色 2 的未来 X 完全忽略，角色 3 的未来 Y
真实值也完全忽略。目标行的时间和变量 ID 用于构造解码器的 Q，
不会成为历史图编码中的节点，或解码器的 K/V。目标之间没有自注意力或消息传播。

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

## 变量级历史编码与汇聚

Joint Graph-Former 输出每个真实历史观测的表示 `H_hist = H^(L)`，不混合初始表示。
默认将其按变量 ID 分组，以可学习注意力生成每个有观测变量的历史摘要：

\[
u_i=\operatorname{MLP}_{enc}(\operatorname{LN}(H_i)),\qquad
e_i=w^\top\tanh(W_hu_i+W_cE_{c_i}+b),
\]

\[
\alpha_{i\mid c}=\frac{\exp(e_i)}{\sum_{j\in\mathcal I_c}\exp(e_j)},\qquad
z_c=\sum_{i\in\mathcal I_c}\alpha_{i\mid c}W_vu_i.
\]

`MLP_enc` 为 `Linear(d,2d) → SiLU → Linear(2d,d)`；`E` 复用主模型变量嵌入，
不新增变量身份表。权重仅在同一变量的有效历史观测内归一化，采用稳定的分组 softmax。
时间信息已在历史节点编码和图交互中保留，不插值到规则时间网格，也不固定每变量观测数。
有 `C_obs` 个变量被观测到时，`N×d` 观测表示转换成 `C_obs×d` 变量记忆；
没有任何观测的变量不生成 K/V token，空历史使用原来的零注意力消息路径。
变量摘要可能含图交互带来的其它变量信息，并非独立编码原始单变量序列。

整个历史窗口先汇聚一次，再供所有预测目标共享；不使用目标时间或未来数值参与汇聚。
因此默认要求所有预测时间不早于最新历史观测时间，否则报错并提示需要前缀汇聚。
解码器接口中的 token 时间统一表示“全窗口结束时才可用”的边界，
不是该变量的平均观测时间或最后观测时间。变量内具体历史点的选择已在汇聚阶段完成。

这减少查询阶段的 K/V 数量，但每变量一个向量存在信息压缩；原来的历史图编码计算量没有减少。
直接读取全部观测点的 v2 模式通过 `MEMORY_LEVEL=observation` 运行，用于验证这一取舍。

## 目标查询解码与预测头

默认使用变量记忆 `Z_var = {z_c}`；v2 对照使用 `H_hist = H^(L)`。
编码器和解码器内部仍保留各自的注意力残差与前馈残差。

对于每个目标 `(τ_k,c_k)`，初始化查询：

\[
q_k^0=P_Q(\tau_k)+E_{c_k}.
\]

`P_Q` 是独立于历史输入时间编码的解码查询时间编码，使用相同的时间编码类型；
变量嵌入 `E` 与历史编码共享。没有额外的预测 token，也不输入未来真实值。

解码器为一个独立的多头交叉注意力块，先对查询和历史分别做 LayerNorm：

\[
Q^r=W_{Q,D}^r\operatorname{LN}_Q(q^0),\quad
K^r=W_{K,D}^r\operatorname{LN}_H(Z_{\mathrm{var}}),\quad
V^r=W_{V,D}^r\operatorname{LN}_H(Z_{\mathrm{var}}).
\]

\[
A_{kc}^r=\operatorname{softmax}_{c\in\mathcal C_{obs}}
\left((Q_k^r)^\top K_c^r/\sqrt{d_r}\right),\qquad
D_k=W_{O,D}\operatorname{Concat}_r\left(\sum_c A_{kc}^r V_c^r\right)+b_{O,D}.
\]

这里解码器使用标准内容交叉注意力；时间与变量信息已在查询和历史表示中编码。
编码器保留前节的显式时间/变量偏置，解码器不额外添加这两项偏置。
每个目标读取有历史观测的变量摘要。v2 对照读取 `t_i<=τ_k` 的历史节点，保留前缀查询能力。
空邻域的注意力消息为零，包括抑制输出投影的偏置；随后仍执行查询残差和前馈网络。

\[
\widetilde q_k=q_k^0+\operatorname{Dropout}(D_k),\qquad
z_k=\widetilde q_k+\operatorname{Dropout}(\operatorname{FFN}(\operatorname{LN}(\widetilde q_k))).
\]

\[
\widehat y_{c_k}(\tau_k)=w_2^\top\operatorname{SiLU}(W_1z_k+b_1)+b_2.
\]

若历史有 `N` 个观测、`C_obs` 个变量、预测有 `M` 个目标，默认解码器将 `C_obs×d` 的变量记忆读取为
`M×d` 的目标状态，再用共享的 `Linear(d,d) → SiLU → Linear(d,1)` 得到 `M×1`。
没有全局/同变量均值，也没有拼接全局密度或额外有效性标记。
改变预测目标集合不会改变历史编码，增删一个目标不会改变其余目标的输出（评估模式）。
损失和评估仍仅针对未来 Y，未来 X 无训练目标。

v3 新增了历史汇聚参数，应重新训练；旧 v2 checkpoint 可用 `memory_level=observation` 严格加载。
运行结果的 `graph_operator.architecture`、`memory_level` 与 `history_aggregation` 明确记录路径。

以下是 v2 观测点解码的历史示意图；v3 在历史隐藏表示与查询解码器之间加入前述变量级汇聚：

![v2 观测点解码历史示意](figures/joint_graph_transformer_query_decoder_zh.png)

## 深度与计算量

默认 `n_layer=1`、隐藏维度 32、4 个注意力头，另有一个查询交叉注意力解码块。
因此默认是一个历史编码块、一次变量内注意力汇聚、一个解码块；
`encoder_layers/decoder_layers/total_layers` 只统计前后两个多头注意力块，
`variable_pooling_stages` 单独记录汇聚阶段数。`LAYERS` 仅调整历史编码块数。
单层历史编码已经能看到所有合法过去观测，
因此无需靠增加层数扩大这部分邻域。但多层允许在邻居更新后的表示上再次建模，
并不与单层等价。建议用相同协议比较 1/2/3 层，再选择深度。

当前每条记录单独执行历史观测图，以接收节点分块限制注意力临时存储。
历史编码最坏时间复杂度仍为历史观测数的平方，变量汇聚对节点做共享投影与分组加权，
默认解码增加 `O(M*C_obs)` 次目标—变量交互；v2 解码为 `O(MN)` 次目标—观测交互。
编码和解码均按接收节点分块并支持注意力检查点，控制临时存储；这不会消除相应计算量。

## 运行

默认使用变量级记忆，原运行命令即可。显式选择新版与旧版对照：

```bash
MEMORY_LEVEL=variable BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh records --device cuda:0
MEMORY_LEVEL=observation BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh records --device cuda:0
```

两条路径都可组合 `USE_REVIN=1`；Python 入口对应 `--memory-level variable|observation`。

### 可选 RevIN

完整模型支持不带可学习仿射参数的均值—标准差 RevIN，默认关闭。
它与隐藏特征上的 LayerNorm 独立，通过 `USE_REVIN=1` 开启：

```bash
USE_REVIN=1 BATCH_SIZE=32 bash scripts/run_joint_graph_transformer.sh records --device cuda:0
```

将 `records` 换为 `all` 可运行全部五个数据集；`USE_REVIN=0` 运行原版对照。
Python 入口使用 `--revin --revin-eps 1e-5`；直接运行 `main.py` 时，在
`model_config.model_params` 中设置 `use_revin: true`、`revin_eps: 1.0e-5`。
Shell 的 `REVIN_EPS` 也可调整数值稳定项，必须为有限正数。

对每个样本、每个变量，以该变量的全部有效历史观测集合
`H[b,c]` 计算均值与总体方差（按观测次数加权，不按时间长度加权）：

```text
mu[b,c]    = mean(x[i] for i in H[b,c])
var[b,c]   = mean((x[i] - mu[b,c])**2 for i in H[b,c])
scale[b,c] = sqrt(var[b,c] + eps)
x_norm[i]  = (x[i] - mu[b,c_i]) / scale[b,c_i]
y_hat[k]   = y_hat_norm[k] * scale[b,c_k] + mu[b,c_k]
```

没有历史观测的变量使用 `mu=0, scale=1`，只有一个观测的变量使用该观测为均值、
`scale=1`；重复常数观测使用 `sqrt(eps)` 作为尺度。统计量停止梯度，按调用显式传递，
不会跨样本、跨批次缓存，也不会借用其它变量的数值尺度。
填充行、未来 X、未来 Y 都不参与统计量计算，时间与变量身份编码保持原输入。

归一化在历史数值进入节点编码前执行；反归一化在逐目标 MLP 后执行，
随后才交给现有训练器计算损失。因此损失和模型输出保持在原模型输入的尺度上；
若数据管线另有训练集 scaler，指标的进一步逆变换仍由原评估流程处理。
该模块没有可学习参数，关闭时旧 checkpoint 可以严格加载，旧版预测路径保持不变。
配置、manifest、汇总 CSV/JSON 和 `evaluation_protocol.json` 均记录 RevIN 开关。

这是固定历史窗口后的预测归一化：整个历史窗口共享统计量，因此开启后，
早期历史节点的数值编码也会间接依赖窗口后段的历史统计量；
不能再把这种编码解释为逐观测到达的在线因果表示。
为避免对早于历史末端的目标泄漏信息，开启时要求所有目标时间不早于最新历史观测；
否则明确报错，前缀查询任务需要单独设计前缀统计量。
RevIN 是否改善精度需与关闭版本做相同训练条件下的实验对比。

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
`evaluation_protocol.json` 明确记录编码/解码层数、历史输入、查询仅在解码器使用，以及删除均值/全局混合。

另有 13 个 processed 配置可直接交给 `main.py`，沿用相应的数据集和评估协议；
这些协议的归一化和指标空间可能不同，不应把不同协议结果混作同一表格比较。

## 验证

`tests/test_joint_graph_transformer.py` 检查显式联合分数与 SDPA 一致、不同执行方式的梯度、
未来 X/Y 值隔离、图编码节点数量、因果性、批次/置换/空历史、查询独立性、
解码器与显式交叉注意力公式的一致性，以及五个数据集的一轮合成数据训练。
这些运行检查验证实现和协议，不是正式精度实验。

`tests/test_masked_revin.py` 以及完整模型中的 RevIN 测试另外检查逐样本/变量统计量、
空历史/单点/常数的处理、逆变换、梯度与未来值隔离、开启/关闭的配置记录，
并分别运行五个数据集的开启/关闭一轮合成数据训练。

`tests/test_variable_history_encoder.py` 进一步核对分组注意力与显式公式及梯度、
观测置换、变量内重复观测、空变量/单点和大分数稳定性；完整模型测试检查 decoder 的
K/V 实际变为变量数、未来值隔离、查询独立性、两种记忆模式与 RevIN 的四种训练组合。

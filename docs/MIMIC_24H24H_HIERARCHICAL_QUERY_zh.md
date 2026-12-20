# 变量优先的查询解码与原变量关系复用

## 运行本模型

新入口默认 MIMIC 24小时历史→24小时预测、FullExo／NoExo、seed=2024–2028，共10次顺序训练，最大50轮及原早停。

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_24h24h_hierarchical_query.sh \
  --device cuda:0 --batch-size 32 --epochs 50
```

仅FullExo追加 `--input-mode FullExo`；仅NoExo追加 `--input-mode NoExo`。可用 `--seeds 2025` 运行单seed。读取原始 `mimic/processed/mimic.pt` 及原配套文件，不指向冻结的12→36插值目录。

结果写入 `results/mimic_24h24h_temporal_triple_hierarchical_query_compare_exogenous/<时间戳_PID>/`，单模式目录以FullExo或NoExo结尾。manifest、config、metrics的protocol及summary均记录 `query_aggregation: hierarchical_mean`。

仅生成10份配置：

```bash
DRY_RUN=1 bash scripts/run_mimic_24h24h_hierarchical_query.sh --device cuda:0
```

旧24→24入口默认仍用 `query_aggregation: node_attention`，保留回退版本供对照。新入口加 `--query-aggregation node_attention` 也可显式运行旧查询。新旧模型参数名、形状、数量及同seed初始化一致；查询计算本身已经改变，应重新训练以进行正式对比。

其他数据集配置可显式设置：

```yaml
model_config:
  model_name: TemporalTripleMPGNN
  model_params:
    within_aggregation: hierarchical_mean
    fusion_aggregation: hierarchical_mean
    query_aggregation: hierarchical_mean
```

## 本次修改范围

| 部分 | 修改 |
| --- | --- |
| 变量内时间注意力、X-X、Y-Y、历史X→历史Y MPGNN | 算子、参数与时间约束保持原版本 |
| 内生查询 | 读取融合历史Y；变量级门控共享原 `within_y.variable_q/k/bias` |
| 外生查询 | 读取原X记忆；变量级门控共享原 `fusion.variable_q/k/bias` |
| 两次查询的节点提取 | 原多头Q/K点积打分从全节点softmax改为sigmoid节点门控，变量内部除以合法节点数，再在非空变量间求均值 |
| 查询Q/K/V、归一化、输出投影、残差、FFN、预测头 | 保留原模块及参数；节点门控不与MPGNN节点门控强制共享 |
| 训练与数据 | 原逐变量masked MSE、原始真实未来Y标签、患者划分和归一化不变；无新增损失或训练阶段 |

这次是沿用原有连续变量门控的分层查询，没有Hard Concrete、独立关系矩阵、稀疏正则、历史辅助任务或stopgrad。

## 精确前向公式

对目标变量u、来源变量v，查询使用对应MPGNN同一组变量关系参数和同一张变量嵌入表：

\[
g^{R}_{uv}=\sigma\left(
\frac{(W^{R}_{\rm var,q}e_u)^\top(W^{R}_{\rm var,k}e_v)}{\sqrt d}+c^{R}_{\rm var}
\right),\quad
R=\begin{cases}\text{Y-Y},&\text{内生查询}\\\text{X-Y},&\text{外生查询}.\end{cases}
\]

这里复用的是参数与嵌入定义，查询没有复制一套可独立训练的关系。原MPGNN把重复节点的身份嵌入投影按变量取均值；查询直接投影同一变量嵌入，数学上相同。

两次查询各自保留原Q/K/V。设查询状态为q，来源记忆为H_j，角色嵌入为p；每个头h：

\[
Q_q^{(h)}=\operatorname{split}_h W_Q\operatorname{LN}(q+p_q),\quad
K_j^{(h)}=\operatorname{split}_h W_K\operatorname{LN}(H_j+p_j),\quad
V_j^{(h)}=\operatorname{split}_h W_V\operatorname{LN}(H_j+p_j),
\]
\[
b_{qj}^{(h)}=\sigma\left(\frac{(Q_q^{(h)})^\top K_j^{(h)}}{\sqrt{d_h}}\right).
\]

查询状态和来源记忆沿用原时间编码；仅新增了对原点积分数的sigmoid，不额外添加时间核，也不共享MPGNN的状态—时间节点门控。

定义合法集合 \(\mathcal N_v(q)=\{j:\operatorname{var}(j)=v,\ j\text{有效},\ t_j\le t_q\}\)，\(\mathcal V_q\)为至少存在一个合法来源节点的变量。两级聚合严格为：

\[
z_{qv}^{(h)}=\frac{1}{|\mathcal N_v(q)|}\sum_{j\in\mathcal N_v(q)}b_{qj}^{(h)}V_j^{(h)},
\qquad
o_q^{(h)}=\frac{1}{|\mathcal V_q|}\sum_{v\in\mathcal V_q}g^R_{uv}z_{qv}^{(h)}.
\]

分母始终是节点数和非空变量数，不是门控权重之和；没有跨全部节点的softmax，没有按节点数量分配的变量份额。复制某变量全部相同来源节点，不改变该查询阶段的变量汇聚结果；这不意味着新增真实观测不会改变上游时间编码和MPGNN状态。

\[
\widetilde q=q+\operatorname{Dropout}\left(W_o\operatorname{Concat}_h o_q^{(h)}\right),\qquad
q'=\widetilde q+\operatorname{Dropout}\left(\operatorname{FFN}(\operatorname{LN}(\widetilde q))\right).
\]

先运行读取历史融合Y的内生查询，再运行读取历史及时间可见已知未来X的外生查询。历史Y不接收未来X，查询不读取时间晚于自身的X。未来Y数值始终被屏蔽，只充当监督标签。

旧查询的零值虚拟来源不再参与新均值。没有合法来源时，直接返回输入查询状态，连查询FFN也跳过；这与旧版空来源回退行为一致。静态来源沿用原去重和时间元数据，不因跨多个时刻复制而增加权重。

## 幅值、梯度与效率

采用原始、未补偿缩放的sigmoid门控。原变量门控初始化0.5；若某个查询头的节点分数也为0，则节点门控也是0.5，两级门控的初始总系数为0.25。与旧softmax查询的输出幅值不同，这是严格门控均值带来的行为变化，未额外乘2或4补偿。已有随机Q/K保留，因此并非所有节点门控实际都恰为0.5。

历史图与未来查询的预测误差共同更新相应变量关系参数。没有梯度截断。NoExo移除X来源，外生查询直接回退；内生查询仍使用新分层均值，以便两组共享同一内生预测路径。

实现先裁掉全padding列，再按查询节点分块；通过变量计数表和标量头级边权完成两级均值，不构造 `[batch,查询数,来源数,隐藏维度]` 张量，也不逐变量调用一次完整attention。默认对查询聚合重计算，避免反向保存所有边权和计数。

查询边权不再是softmax，使用分块矩阵乘法，不能直接沿用原SDPA softmax内核；变量内时间注意力仍保留原SDPA。可用 `--chunk-size`、`--score-budget` 控制内存，用 `--profile-steps` 实测服务器耗时；未假定改动一定会加速或提高预测精度。

关键实现：`models/STRGCN/HierarchicalQuery.py`；关系参数传递在 `TemporalTripleMPGNN.decode_query`；基础前向仅增加查询路由接口，其他模型默认调用原查询。

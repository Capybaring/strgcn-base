# MIMIC 24→24：共享稀疏关系 TemporalTripleMPGNN

## 运行

在服务器仓库根目录运行，仅本模型、FullExo、seed=2024–2028，共5次顺序训练：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_24h24h_sparse_relation.sh \
  --device cuda:0 --batch-size 32 --epochs 50
```

同时对照 NoExo，在命令末尾加 `--compare-exogenous`，共10次；仅 NoExo 加 `--input-mode NoExo`。可用 `--seeds 2025` 运行单个 seed。保留原早停，50为最大轮数。

数据根目录继续放原始 `mimic/processed/mimic.pt` 与原配套文件，不使用冻结的12→36插值目录。历史为 `[0,24)` 小时，未来为 `[24,48]` 小时，时间仍按48小时归一化；患者 split_seed=42、53个Y和43个X、归一化方式均沿用既有协议。未来Y只用真实观测标签。FullExo读取历史及已知未来X，查询沿用来源时刻不晚于查询时刻的约束。

仅生成配置而不训练：

```bash
DRY_RUN=1 bash scripts/run_mimic_24h24h_sparse_relation.sh --device cuda:0
```

结果位于 `results/mimic_24h24h_temporal_triple_sparse_relation_FullExo/<时间戳_PID>/`；成对实验目录后缀为 `compare_exogenous`。每次配置、manifest、metrics中的protocol与最终summary记录新设置。关系参数 `relations.logits` 和变量编号映射随模型检查点保存；新旧版本的检查点结构不同，应重新训练。

## 与原分层门控均值版的差别

| 位置 | 稀疏关系版 |
| --- | --- |
| 变量内时间注意力、X-X、Y-Y | 保留既有实现和独立参数 |
| 历史X→历史Y | 将原变量sigmoid门控替换为全局Hard Concrete矩阵；保留原状态—时间节点门控、消息MLP、分层均值、更新MLP和残差 |
| 外生查询 | 复用同一次采样的关系矩阵，以及融合层节点门控的归一化、投影和时间差参数 |
| 训练目标 | 原逐变量masked MSE，加关系非零概率均值的稀疏正则 |

通过 `relation_learning: hard_concrete` 显式开启，且融合聚合须为 `hierarchical_mean`。新入口的X-X和Y-Y也沿用之前版本的 `hierarchical_mean`。旧入口默认 `relation_learning: none`，保持原模型行为。

## 对应公式

每个内生变量u、动态外生变量v有一个参数ℓ_uv；MIMIC参数矩阵为53×43。同一次前向传播只采样一次A，在整个batch、历史融合和所有预测查询间共享，梯度不中断：

\[
A_{uv}=\operatorname{clip}\left[(\zeta-\gamma)\sigma\left(
\frac{\log\xi-\log(1-\xi)+\ell_{uv}}{\tau}\right)+\gamma,0,1\right],
\quad\xi\sim U(0,1).
\]

推理采用确定性 `clip((ζ−γ) sigmoid(ℓ)+γ, 0, 1)`。在聚合重计算中显式传入A，反向重计算不会重新采样。

合法历史来源仍满足有效观测、属于历史X且 `t_j≤t_i`。对每个来源变量先求节点均值，再求有合法来源的变量均值：

\[
a_{iv}=\frac{1}{|\mathcal N_v(i)|}\sum_{j\in\mathcal N_v(i)}b_{ij}m_j,
\qquad a_i=\frac{1}{|\mathcal V_i|}\sum_{v\in\mathcal V_i}A_{uv}a_{iv}.
\]

节点门控沿用 `sigmoid((W_q r_i)^T(W_k s_j)/sqrt(d) + w_t^T φ(t_i−t_j)+c_b)`。时间差项通过正弦余弦分解计算，与原编码严格等价，无新增时滞核。分母由合法节点数、变量数决定，不由门控权重之和决定；关闭关系仍计入原合法邻域的分母。无合法历史邻居时返回原残差；若有合法邻居但所有关系均关闭，消息为0，仍按公式运行 `update([r_i,0])` 与残差。

内生查询保持原样。外生查询对原attention分数e增加 `log(A_uv)+logsigmoid(B的分数)`，等价于：

\[
\alpha_{qj}^{(h)}=\frac{M_{qj}A_{uv}b_{qj}\exp(e_{qj}^{(h)})}
{1+\sum_l M_{ql}A_{uv(l)}b_{ql}\exp(e_{ql}^{(h)})}.
\]

虚拟来源保留零logit、零value。A=0的边直接屏蔽；当前查询完全没有开放合法来源时直接返回输入查询，连查询FFN也跳过。B与融合共享参数，但保留原查询自身的多头Q/K/V及FFN。未来Y从不进入任何来源或门控。

\[
\mathcal L=\mathcal L_{\rm forecast}+\lambda_s\operatorname{mean}_{u,v}
\sigma\left(\ell_{uv}-\tau\log\frac{-\gamma}{\zeta}\right).
\]

仅用上述两个损失项，没有历史辅助头、历史重建损失、stopgrad或分阶段训练。NoExo没有外生来源，跳过关系采样和稀疏正则；一般样本batch有动态X时仍对完整变量关系矩阵计算正则。MIMIC无静态外生变量；在其他含静态信息的数据上，静态来源不占动态关系矩阵的列，以A=1保留原路径且时间差分数为0。

## 默认值与效率

| 参数 | 默认值 | 命令参数 |
| --- | ---: | --- |
| 稀疏正则系数λ_s | 0.0001 | `--sparse-lambda` |
| 温度τ | 2/3 | `--relation-temperature` |
| 拉伸下界γ | -0.1 | `--relation-gamma` |
| 拉伸上界ζ | 1.1 | `--relation-zeta` |
| 关系logit初值 | 2.0 | `--relation-init-logit` |

默认值是实验起点，训练后不保证达到某个固定稀疏率。稀疏关系表示预测依赖，不能仅凭它认定真实因果关系。

实现裁剪全padding列，按接收节点分块，并沿用聚合重计算和SDPA查询；边门控只构造标量矩阵，不构造 `[batch,查询数,来源数,隐藏维度]` 张量。可用 `--chunk-size`、`--score-budget` 调节峰值内存。关闭的边用于逻辑屏蔽，当前实现并未改为稀疏矩阵内核，因此不承诺稀疏率会同比降低计算时间。

关键实现：`models/STRGCN/SparseRelationMPGNN.py` 的HardConcreteRelations、SparseRelationFusion、RelationQueryAttention；模型接线与正则在 `models/STRGCN/TemporalTripleMPGNN.py`；独立入口为 `scripts/run_mimic_24h24h_sparse_relation.sh`。

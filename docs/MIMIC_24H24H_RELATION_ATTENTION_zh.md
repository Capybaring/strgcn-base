# 原查询attention＋仅外生查询复用X→Y融合结构

## 运行

默认 MIMIC 24小时历史→24小时预测，seed=2024–2028，FullExo／NoExo共10次顺序训练。最大50轮、保留原早停。

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_24h24h_relation_attention.sh \
  --device cuda:0 --batch-size 32 --epochs 50
```

仅FullExo追加 `--input-mode FullExo`；仅NoExo追加 `--input-mode NoExo`；用 `--seeds 2025` 选择单seed。

读取原始 `mimic/processed/mimic.pt` 及原配套文件。历史为[0,24)小时、未来为[24,48]小时，保留原53个Y、43个X、split_seed=42、归一化与真实未来Y标签协议。不要指向冻结的12→36插值文件。

默认开启严格可复现设置，模型结构不变。结果目录为 `results/mimic_24h24h_temporal_triple_relation_attention_strict_compare_exogenous/<时间戳_PID>/`；单模式目录后缀为对应模式名。配置、manifest、metrics和summary记录 `query_aggregation: relation_attention` 及strict设置；每次运行另保存环境、源码与测试最佳权重指纹。详见[严格复现说明](STRICT_REPRODUCIBILITY_zh.md)。

```bash
DRY_RUN=1 bash scripts/run_mimic_24h24h_relation_attention.sh --device cuda:0
```

以前的 `run_mimic_24h24h_hierarchical_query.sh` 现在同样运行此版本，避免继续调用已撤销的分层查询。旧 `query_aggregation: hierarchical_mean` 配置会明确报错，应改为 `relation_attention`。原 `run_mimic_24h24h_hierarchical_mean.sh` 仍是无关系先验的原attention对照；也可在新入口加 `--query-aggregation node_attention` 运行该对照。

## 精确修改范围

| 部分 | 本版本 |
| --- | --- |
| 时间编码、变量内注意力、X-X、Y-Y、历史X→历史Y MPGNN | 沿用原实现；MPGNN中的变量门控、节点门控、两级均值保持不变 |
| 内生查询 | 完全恢复原多头attention，读取融合历史Y；不复用Y-Y关系 |
| 外生查询 | 完全恢复原多头节点softmax及虚拟来源，仅在分数中加入共享X→Y变量关系先验 |
| 外生查询中的节点选择 | 原Q/K及时间可见性约束；不复用MPGNN状态—时间节点门控 |
| 参数、损失和数据 | 无新增参数、无新增损失；原预测头、逐变量masked MSE与数据任务保持不变 |

已移除上一版HierarchicalQuery及其两级sigmoid均值计算。不存在历史辅助任务、Hard Concrete、稀疏正则、stopgrad或分阶段训练。

## 结构复用与前向公式

复用的是原X→Y融合层的变量关系函数、同一组 `fusion.variable_q/k/bias` 参数及同一张变量嵌入表：

\[
s_{uv}=\frac{(W_{\rm var,q}e_u)^\top(W_{\rm var,k}e_v)}{\sqrt d}+c_{\rm var},
\qquad g_{uv}=\sigma(s_{uv}).
\]

该关系依赖变量身份和学习参数，是跨样本共享的变量偏好；不是每个患者临时估计的历史邻接矩阵。查询不复制一套关系参数，也不把某患者历史中没有X观测等同为永久关闭该变量的未来通路。

先执行原内生查询：

\[
q^{(0)}=\operatorname{TimeEmbed}(t_q)+e_u,\qquad
q^Y=\operatorname{QueryY}_{\rm original}(q^{(0)},H^{Y,\rm fused}).
\]

外生查询保留原Q/K/V、归一化和每头分数 \(e_{qj}^{(h)}\)。来源节点j属于X_v，合法掩码M仍检查真实可用性和 \(t_j\le t_q\)。仅增加相对变量先验 \(r_{uv}=2g_{uv}\)：

\[
\alpha_{qj}^{(h)}=
\frac{M_{qj}\,2g_{uv(j)}\exp(e_{qj}^{(h)})}
{1+\sum_l M_{ql}\,2g_{uv(l)}\exp(e_{ql}^{(h)})}.
\]

分母中的1是原零key、零value、零logit虚拟来源。实现使用 `log(2)+logsigmoid(s_uv)` 加到原attention分数上，避免先计算很小的sigmoid再取log导致数值问题。该先验在所有头间共享；每个头仍有自己的节点注意力分数。

原变量门控初始化为0.5，所以 `2g=1`，相对先验logit为0；初始查询与无先验的原attention一致。固定因子2不是新的可调超参数，并且对全部真实来源使用相同的基准缩放。因为存在虚拟来源，这个初始校准会影响真实来源总量与虚拟来源之间的比例，不能简单省略。

后续保留原输出投影、残差和FFN：

\[
o_q=W_o\operatorname{Concat}_h\sum_j\alpha_{qj}^{(h)}V_j^{(h)},\quad
\widetilde q=q^Y+\operatorname{Dropout}(o_q),\quad
q^X=\widetilde q+\operatorname{Dropout}\operatorname{FFN}(\operatorname{LN}(\widetilde q)).
\]

最后使用原预测头。没有合法来源时沿用原输入查询回退，跳过FFN；有合法来源但关系非常弱时，由原虚拟来源吸收注意力，此时仍保留原残差和FFN行为。

本版本保留节点级softmax，因此不再执行上一版“变量内部均值→变量间均值”的查询均衡。MPGNN阶段仍然是原变量与节点两级门控均值。变量关系引导和计数均衡是不同机制，本次只保留前者。

## 训练、兼容与效率

融合路径和外生查询路径的原预测误差共同更新X→Y变量关系参数。Y查询不直接复用任何Y-Y关系参数。NoExo没有X来源，新外生先验分支不参与计算；在相同参数下，其前向行为与原查询版本一致。

参数数量、state_dict键和形状都不变，同seed初始化也不变。旧检查点可以装载，但正式对比应重新训练；若装载一个非均匀关系门控的旧检查点，新外生查询会立即使用该关系，并不保证预测与无先验版本相同。

继续使用原SDPA或reference attention，按查询分块；外生先验在checkpoint内重计算，不构造节点对的隐藏维度张量，也不逐变量执行一套attention。关系变量表及映射后的节点先验计入分块预算，保留原score budget及时间约束。可以使用 `--profile-steps` 测量服务器耗时。

关键实现：`CausalGraphAttention.forward` 的可选relation输入，以及 `TemporalTripleMPGNN.decode_query` 中仅query-X传递的融合关系参数。正式预测效果需要实验验证，不能由参数复用本身保证提升。

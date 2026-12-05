# ST / Joint GraphFormer：Top-K 变量选择与均值读出

默认架构为 `selected_graph_v4`，类名仍是 `JointGraphTransformer`。
不修改外生插件、规则基线或不规则 Backbone＋MLP 的实现。

## 流程和公式

1. 保持原有观测编码：`h0_i = Linear(value_i) + P(time_i) + E(variable_i)`。
   所有编码观测仅来自历史 Y、历史 X、配置声明的已知未来 X；未来 Y 值始终隔离。
2. 逐点共享小 MLP 后，按变量求算术均值：
   `f_c = mean_{i: variable_i=c} phi(h0_i)`。此处没有注意力池化或 softmax。
   空变量使用已有身份向量作选择查询的缺省特征，空外生变量不作为候选。
3. `K_x = W_X LN(f_x)`，`Q_y = W_Y LN(f_y)`，
   `S[x,y] = K_x dot Q_y / sqrt(d)`，每个内生变量沿外生维度选 Top-K，默认 K=2。
   特征来自当前窗口的历史 Y 和全部可用 X（含已知未来 X）。
   S 是预测关联分数，不是统计相关系数或因果强度。
   内部为方便按全局变量 ID 索引而存为 V×V，仅 X×Y 块有效；有效矩阵为 Cx×Cy。
   同分时稳定选择较小变量 ID；有效外生数量不足 K 时只选实际存在的变量。
4. 图内仅筛选 X→Y 边，同变量及 X→X、Y→Y、Y→X 保留原图规则；
   所有直接图边继续满足 `source_time <= receiver_time`。
   `e_ij^h = q_i^h dot k_j^h/sqrt(dh) + variable_bias_ij^h + gamma_h S[c_j,c_i]`。
   未选 X→Y 边不进入归一化分母；取消额外 attention 时间关系偏置，节点时间编码保留。
   `variable_bias` 仍为原模型的接收/发送变量嵌入内积，不与动态 S 混淆。
   S 通过可微分偏置进入图注意力和查询注意力，解决硬 Top-K 索引本身不可微的问题。
5. 各层保留 attention 残差与 FFN 残差。图后直接
   `z_c = mean_{i: variable_i=c} H_i`，不额外学习池化权重。
6. 查询 `q_y(tau) = P_Q(tau) + E_y` 读取所有存在的 Y memory 和该 Y 选中的 X memory。
   decoder logits 也加 `gamma_decoder,h S[x,y]`；两个阶段的 gamma 分别学习。
   查询只读 memory，不相互交互；逐目标 MLP 输出标量，只监督原始有效未来 Y。

两次均值都仅遍历实际有效观测，忽略 padding。单观测直接成为该变量的均值；
无观测的变量不生成合法 memory key。`MEMORY_LEVEL=observation` 保留点级 decoder
作为消融，默认 `variable` 使用上述第二次均值。

## 未来 X 与公平比较

默认 `INPUT_MODE=FullExo`，`known_future_exogenous_var_ids=all`，与
`run_regular_linear_all.sh` 和 `run_dag_mlp_linear.sh` 的默认输入可用范围一致。
这里属于在预测起点已知整段未来 X 的设定（记录数据中为 oracle 外生实验），
并不主张这些真实未来测量在部署时天然可知。
图模型直接编码不规则 X 观测，不需要为架构兼容而插值；基线的插值是其自身适配步骤。

未来 X 首先进入观测编码和变量关联计算，可经图内合法时间边更新；
它与同变量历史 X 一起汇聚，目标查询可读取整段选中 X 的表示，
包括晚于当前目标时间的已知 X，与上述两组基线的整段已知范围一致。
不再将包含未来 X 的变量摘要标成“历史截止时刻已完成的因果前缀”。

尽管直接图边有时间方向，整窗 S 会影响选边，整段 X 摘要可用于更早预测；
因此协议记录 `strict_node_causality=False`，不宣称严格历史节点级因果性。
Top-K 限制直接 X→Y 交互；保留的其他方向及多层传播仍可能产生间接路径。

RevIN（可选）只用有效历史 X/Y 拟合均值与尺度；用同一组统计量转换已知未来 X，
预测后使用对应 Y 的历史统计量反变换。未来 X 不参与 RevIN 统计拟合。
未来 Y 真值不进入编码、选变量、归一化统计或 decoder memory。

数据划分、缩放、标签、有效 Y 宏平均指标和验证选择检查点的方式保持原有实现。
已有 Joint 模型学习率/调度器保留，未统一成所有基线相同超参数；完整公平性报告仍需
列出各模型训练配置，并在验证集上用可比调参预算选择，单个 seed 不表示显著提升。

## 命令

四个公开记录数据集（不含 DIST），K=2、batch size=32、默认 30 epochs：

```bash
BATCH_SIZE=32 TOP_K=2 bash scripts/run_joint_graph_transformer.sh records --device cuda:2
```

`INPUT_MODE=HistExo` 只用历史 X；`INPUT_MODE=NoExo` 或 `NO_EXOGENOUS=1` 移除全部 X。
`USE_REVIN=1` 启用历史统计 RevIN。`TOP_K`、`LAYERS`、`EPOCHS` 可覆盖，
`DRY_RUN=1` 只生成配置。结果仍写入独立时间戳目录，含架构和信息可用协议。

旧 checkpoint 的严格复现需使用旧配置和
`selection_top_k: null, include_future_x: false, use_time_bias: true`；
该路径保留旧注意力池化，不与新架构 checkpoint 混用。

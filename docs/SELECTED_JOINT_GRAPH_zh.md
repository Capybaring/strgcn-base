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

## 预测端观测级查询消融

```bash
DECODER_MODE=observation BATCH_SIZE=32 TOP_K=2 \
bash scripts/run_joint_graph_transformer.sh records --device cuda:2
```

该选项保留节点编码、图前均值摘要/关联矩阵、编码器 Top-K 和图注意力偏置。
只改变预测端：不做图后变量均值汇聚，不添加 S 偏置，也不使用 S 的 Top-K
掩码筛选 decoder keys。每个未来 Y 查询直接读取全部有效的图输出观测
（历史 Y、历史 X、声明已知的整段未来 X），再经过原来的残差、FFN 和 MLP。
不读取未来 Y 真值，不增加 query-to-query attention。
普通观测级 decoder 的分数仅为 `Q K^T / sqrt(d_head)`。
未来 X 仍在预测起点假定已知，不能改用旧 decoder 的 `time <= target_time`
前缀接口，否则会同时改变外生信息可见范围，无法隔离预测端设计的影响。

| 模式 | 图后均值 | decoder 使用 S 的偏置/掩码 | 用途 |
|---|---|---|---|
| 默认 `DECODER_MODE=associated` | 是 | 是 | 原 v4 结果 |
| `MEMORY_LEVEL=observation`（保持 associated） | 否 | 是 | 单独检查汇聚压缩 |
| `DECODER_MODE=observation` | 否 | 否 | 本次预测端整体消融 |

第三行的 S 仍通过编码器间接影响观测表示；仅取消 decoder 对它的显式复用。
如果第三行改善，不能仅据此归因于均值池化；可再对照第二行区分两项影响。
默认行为和现有配置不变；同一随机种子下新增开关不改变编码器/预测头的初始权重。
`decoder_association: false` 与 `memory_level: observation` 是相应模型参数。
查询关联强度参数保留以兼容相同初始化/权重，但在该分支不使用、也不产生梯度。

新结果默认保存到 `results/joint_graph_observation_decoder/<时间戳>_<PID>/`，
manifest、每组 config、summary 和 evaluation_protocol 均记录 decoder 模式。
请在新 worktree 中运行，复用成功实验配置中的真实 `tpatch_data_root`，
不要在正在批量训练的旧工作目录执行 pull/checkout；数据只读共享。

### 观测级查询的等价执行优化

仅 `DECODER_MODE=observation` 默认启用 `OPTIMIZE_OBSERVATION=1`，变量级关联查询路径保持原实现。
模型参数为 `optimize_observation`，不新增或改变 checkpoint 参数张量。

- 图前均值使用固定变量 ID 累加和计数，避免对观测 ID 执行 unique/sort。
- 复用同一次变量特征 LayerNorm；Top-K 保持稳定同分规则，省去候选数的 GPU 标量读取。
- 每个样本只进行一次稳定时间排序，同发送邻域的接收变量合并处理；减少排序、
  GPU 标量条件、索引与 attention 调用，不生成观测点 N×N 邻接矩阵。
- 小型变量选择元数据一次传入 CPU 分组，替代逐变量的 GPU 标量分支；
  该复制仍有同步成本，GPU 的端到端收益必须实测。
- 普通查询使用 `attn_mask=None`，不分配全 True 的 Q×N 掩码。

保留所有原始合法边、Top-K、未来 X 可见范围、关联偏置、残差、FFN 和损失定义。
没有变更 batch 内逐样本执行、精度、checkpoint 或关联偏置的 Q/K 扩维实现。
若显式开启非零 attention dropout，训练时回退原分组和查询掩码，以保持随机数分配。
分组形状变化可能带来浮点末位差异，不保证逐 bit 一致；以前向和梯度容差验证。
支持空观测、缺失变量、无外生变量、重复时间、K 大于有效外生数。

在相同数据和设备上对照执行速度：

```bash
# 优化版（默认）
DECODER_MODE=observation OPTIMIZE_OBSERVATION=1 BATCH_SIZE=32 TOP_K=2 \
bash scripts/run_joint_graph_transformer.sh records --device cuda:2

# 对照原观测级执行实现
DECODER_MODE=observation OPTIMIZE_OBSERVATION=0 BATCH_SIZE=32 TOP_K=2 \
bash scripts/run_joint_graph_transformer.sh records --device cuda:2
```

两条命令应先后运行，使用同一真实数据目录和训练配置。manifest、summary 和模型协议记录
`optimized_observation`，每次输出使用不同时间戳。不要把 CPU 合成测试当作服务器 GPU 加速比例。

旧 checkpoint 的严格复现需使用旧配置和
`selection_top_k: null, include_future_x: false, use_time_bias: true`；
该路径保留旧注意力池化，不与新架构 checkpoint 混用。

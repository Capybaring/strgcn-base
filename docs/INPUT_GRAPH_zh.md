# 输入端轻量图 Transformer 插件

实验名 `input_graph`。流程：真实观测编码 → 单次历史 X 到历史 Y 的图注意力 → 标量残差增强 → 原 backbone 编码 → 原预测头。支持 t-PatchGNN、Hi-Patch、mTAND。旧版 `vorodgt` 等保持原定义，实验不会混名。

## 算法

每个真实观测为 `(value, timestamp, variable_id)`。时间使用数据集原有的归一化物理时间，不使用数组位置。先计算 `h = Linear(value) + variable_embedding + RBF_time_embedding(timestamp)`。

对于真实内生历史观测 i，发送集合为全部有效历史外生观测 j，且 `t_j <= t_i`。同一时刻的重复观测分别保留。它们无需先插值到相同时间网格。

每个注意力头计算：

```
e_ij = Q(h_i)^T K(h_j) / sqrt(d_head)
       + beta_T * P(t_i)^T P(t_j)
       + beta_V * U(c_i)^T V(c_j)
alpha_ij = softmax_j(e_ij)
m_i = concat_heads(sum_j alpha_ij * V_value(h_j))
y_tilde_i = y_i + gamma * Linear(m_i)
```

时间和有向变量偏置沿用 STRGCN 图关系思路，加入内容 Q/K 注意力；实现采用和已有 GraphAttentionLayer 相同的偏置折入 Q/K 的 SDPA 计算方式。默认隐藏维度 32、2 个头、1 次聚合。没有密度、星形选边、额外 FFN、独立外生时序堆叠或编码后交叉注意力。变量编号仅用于嵌入索引，不计算编号距离。

`gamma=0` 初始化，初始预测与相同初始化的原 backbone 完全一致。第一步主要更新 gate；打开 gate 后梯度进入注意力参数。无外生邻居时原值保持不变。增强量作用在现有缩放器处理后的数值空间，最终仍由原预测头预测原标签。

## 输入与信息范围

- 只在原本有观测的 Y 位置增强输入，不改变时间、掩码、标签，也不新建观测。
- t-PatchGNN / Hi-Patch 的 patch 数值和 mTAN 的事件数值分别进行原位坐标收集与回填到新张量，不通过浮点时间匹配；保留重复和零值观测。
- 历史外生节点 role 0 才能作为来源。未来外生 role 2 与未来内生标签 role 3 不进入插件。即使通用入口使用 FullExo，也不会读取未来 X；专用入口明确使用 HistExo。
- backbone 使用 Y-only 历史。当前简单版不直接利用预测区间已知未来 X，因此与 FullExo 旧实验对比时需区分信息范围。
- 少参数不代表线性复杂度：全部合法配对的注意力成本为 O(N_Y N_X d)。接收节点分块和训练重计算控制峰值内存，不减少全部配对计算；需实测正式数据上的速度/显存。

## 运行

在仓库根目录运行，默认 batch_size=32、seed=3407、最多 30 epoch，保留原 early stopping。输出含独立 config、日志、metrics、summary.json/csv。

```bash
# 3 个 backbone × 5 个数据集 × 简单插件 = 15 次
bash scripts/run_input_graph_query_fusion.sh all all --device cuda:1

# 同时重跑无插件 original，共 30 次；双方都使用 HistExo 与 Y-only 监督
COMPARE=1 BATCH_SIZE=32 bash scripts/run_input_graph_query_fusion.sh all all --device cuda:1

# 单个实验
bash scripts/run_input_graph_query_fusion.sh hipatch mimic --device cuda:1
```

可通过 `TPATCH_DATA_ROOT`、`DIST_DATA_PATH`、`RUN_DIR`、`PYTHON` 指定路径。`DRY_RUN=1` 只生成实验配置。不要复用已经存在的 RUN_DIR。

`COMPARE=1` 的对照为 `original`（原编码器输入历史 X+Y，只监督 Y），不再是仅输入 Y 的 `base`。插件网络与损失保持原样。旧 original 全变量监督结果需要重跑；见 [公平对照协议](ORIGINAL_BACKBONES_ENDOGENOUS_EVAL_zh.md)。

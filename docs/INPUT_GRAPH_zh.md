# 输入端轻量图 Transformer 插件

实验名仍为 `input_graph`，当前为 v2 公共注意力对齐版。流程：真实历史 X/Y 观测编码 → 因果图注意力 → 仅历史 Y 的标量残差增强 → 原 backbone 编码 → 原预测头。支持 t-PatchGNN、Hi-Patch、mTAND。
结果协议记录 `aligned joint-history input graph transformer v2`，与旧 v1 的 X→Y 聚合区分。

## 算法

每个真实观测为 `(value, timestamp, variable_id)`。时间使用数据集原有的归一化物理时间，不使用数组位置。
先计算 `h = Linear(value) + variable_embedding + P_0(timestamp)`，再对每个节点进行 LayerNorm，得到 `a=LN(h)`。
默认 `P_0` 为 RBF 时间编码；关系偏置使用另一套独立参数的 RBF 时间编码 `P_G`。

对于真实内生历史观测 i，发送集合为全部有效历史 X/Y 观测 j，且 `t_j <= t_i`，包含自身。
因此 Y→Y、同变量历史边与 X→Y 跨变量边都可参与。与完整模型历史编码器采用同一合法邻域；插件只计算并回写 Y 接收端。
同一时刻的重复观测分别保留，无需先插值到相同时间网格。所有消息基于输入编码同时计算，源端 Y 不会先被修正后再参与本次注意力。

每个注意力头计算：

```
e_ij = Q(a_i)^T K(a_j) / sqrt(d_head)
       + beta_T * P_G(t_i)^T P_G(t_j)
       + beta_V * U(c_i)^T V(c_j)
alpha_ij = softmax_j(e_ij)
m_i = concat_heads(sum_j alpha_ij * V_value(a_j))
y_tilde_i = y_i + gamma * Linear(m_i)
```

插件与完整模型的 GraphAttentionLayer 共同调用 `models/STRGCN/relation_attention.py::relation_qkv`，用同一实现将内容、时间和变量偏置折入扩展 Q/K，再通过 SDPA 聚合。
默认隐藏维度 32、4 个头、每头变量关系因子维度 16、1 次聚合，与完整模型默认值一致。
没有密度、星形选边、额外 FFN 或插件内隐藏层残差。变量编号仅用于嵌入索引，不计算编号距离。

保留两项接口差异：插件将多头消息直接线性投影为标量，再加回原始 Y 数值；完整模型保留隐藏向量，并使用隐藏层残差和 FFN。
完整模型的未来目标查询解码器不加入插件，插件增强后的数据仍交由各 backbone 的原生预测流程处理。

`gamma=0` 初始化，初始预测与相同初始化的原 backbone 完全一致。第一步主要更新 gate；打开 gate 后梯度进入注意力参数。
没有 X 时，合法的 Y→Y/自身邻域仍可产生增强量；无任何合法来源的接收位置才保持原值。增强量作用在现有缩放器处理后的数值空间，最终仍由原预测头预测原标签。

## 输入与信息范围

- 只在原本有观测的 Y 位置增强输入，不改变时间、掩码、标签，也不新建观测。
- t-PatchGNN / Hi-Patch 的 patch 数值和 mTAN 的事件数值分别进行原位坐标收集与回填到新张量，不通过浮点时间匹配；保留重复和零值观测。
- 来源为 role 0 的历史 X，加上从原生 backbone 输入布局收集的真实历史 Y。未来外生 role 2 与未来内生标签 role 3 不进入插件。即使通用入口使用 FullExo，也不会读取未来 X；专用入口明确使用 HistExo。
- backbone 使用 Y-only 历史。当前简单版不直接利用预测区间已知未来 X，因此与 FullExo 旧实验对比时需区分信息范围。
- 全部合法配对的注意力成本为 O(N_Y (N_X+N_Y) d)。接收节点分块和训练重计算控制峰值内存，不减少全部配对计算；需实测正式数据上的速度/显存。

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

`COMPARE=1` 的对照为 `original`（原编码器输入历史 X+Y，只监督 Y），不再是仅输入 Y 的 `base`。
本次仅改变插件，original 及训练损失协议保持不变；见 [公平对照协议](ORIGINAL_BACKBONES_ENDOGENOUS_EVAL_zh.md)。
v2 新增 LayerNorm、独立关系时间编码与四头变量因子，旧 v1 插件权重不兼容，应重新训练。已有 v1 指标不能标为 v2 结果。

`tests/test_input_graph.py` 在复制相同公共参数后，对照完整模型的 Y 接收端原始多头消息，覆盖三种时间编码与关系偏置开关。
这验证的是公共注意力计算相同；两种输出投影与残差接口仍按各自用途保留。

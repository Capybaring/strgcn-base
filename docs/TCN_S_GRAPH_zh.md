# TCN 变量摘要、S 关联图与 fast 观测级预测

新入口不覆盖旧 MLP/均值版或变量级查询版：

```bash
BATCH_SIZE=32 bash scripts/run_tcn_s_graph.sh records --device cuda:2
```

沿用成功实验的真实 `TPATCH_DATA_ROOT` 和 Python 环境。默认四个公开记录数据集，不含 DIST。
先依次完成 FullExo 的 activity、mimic、physionet、ushcn，再完成 NoExo 的相同四数据集；
不按数据集交替两种设置。`manifest.run_order` 记录计划，summary 按实际执行顺序追加。
结果位于独立 `results/tcn_s_graph_compare/<时间戳>_<PID>/{FullExo,NoExo}/<dataset>/`。
两组保留相同划分、原始 Y 标签/掩码、缩放协议、训练种子和训练参数。

## 计算流程

1. 保持 `h_i = Linear(value_i) + P(t_i) + E_c`；不额外引入时间间隔编码。
2. 每变量按真实时间稳定排序，相同时间保留输入行顺序。
   以共享参数 TCN 替换原先的逐点 MLP 和均值摘要：
   `f_c = LastValid(TCN(LN([h_c,1, ..., h_c,Nc])))`。
   不把 TCN 输出替换为图节点，图节点仍使用原始 h_i。
3. 每变量输入在 batch 中右侧补齐，因果卷积只读自身及之前的位置；
   逐点 LayerNorm 只归一化特征维度，每个残差块后屏蔽 padding，读出最后有效位置。
   不同变量共享卷积核但不互相卷积；空变量回退到身份向量，空外生变量不参加 Top-K。
4. 每个 TCN 残差块为两层左侧填充的 Conv1d，核大小默认 3、膨胀率 1,2,4,...，
   SiLU 激活，通道维度等于 hid_dim；默认 8 个块，没有额外 TCN dropout。
   感受野 `1 + 2*(kernel_size-1)*(2**layers-1)`，默认 1021 个观测点。
   超过感受野时最后特征只覆盖序列尾部；时间编码不会将卷积邻域变成固定物理时间跨度。
   用 `TCN_LAYERS`、`TCN_KERNEL_SIZE` 显式调整，不自动改变层数。
5. 使用原来的投影生成 `S_xy = K_x dot Q_y / sqrt(d)` 和每个 Y 的 Top-K（默认 2）。
   FullExo 的 X 摘要含历史及声明已知未来 X，Y 摘要只有历史 Y。
6. 图注意力分数为 `q_i dot k_j / sqrt(d_head) + gamma_head*S[c_j,c_i]`。
   移除静态 R 对应的 adj_U、adj_V、variable_strength 参数；保留节点 E，
   保留 S 的可微分偏置、Top-K、原来的直接时间边约束以及 fast 共享建图。
   S 只作用于 X→Y，其余方向为零；本次没有额外修改原有 Y→X 传播规则。
7. 不做图后均值池化，普通观测级查询直接读取全部有效图输出。
   不在 decoder 再使用 S 或 Top-K；未来 X 仍采用预测起点已知整段轨迹的设定。
   逐目标预测 MLP、残差/FFN 与未来 Y-only 损失保持原实现。

NoExo 彻底移除历史/未来 X，只保留历史 Y 和未来 Y 查询元数据。
由于没有外生候选，S、Top-K 与 TCN 关联分支不对预测提供外生贡献；仍保留同一模型配置。
它们不接触未来 Y 真值。不能将当前关联分数解释为已识别的因果效应。

## 参数与单独运行

入口默认 `DECODER_MODE=observation`、fast 开启、`use_variable_bias=False`、
`association_encoder=tcn`、batch=32、seed=3407、epochs=30、RevIN 关闭。
可用 `TCN_LAYERS=8 TCN_KERNEL_SIZE=3 TOP_K=2 LAYERS=1 USE_REVIN=1` 覆盖对应项。
`DRY_RUN=1` 生成八组配置而不训练。不要在运行中的旧 worktree 上 pull/checkout。

只运行有外生或无外生，可使用 Python 入口（每次 output 必须是新目录）：

```bash
python scripts/run_joint_graph_transformer.py --output results/tcn_s_full_new \
  --data-root "$TPATCH_DATA_ROOT" --datasets activity mimic physionet ushcn \
  --association-encoder tcn --no-variable-bias --decoder-mode observation \
  --input-mode FullExo --batch-size 32 --device cuda:2
```

将 `--input-mode FullExo` 改成 `NoExo` 并使用另一 output 即为无外生版本。
新增 TCN/删除 R 改变了模型参数结构，不用于直接续训旧 MLP/R 模型 checkpoint。
fast 是执行路径标识，不保证 TCN 比旧 MLP/均值模型快；速度与预测效果均需正式实验评估。

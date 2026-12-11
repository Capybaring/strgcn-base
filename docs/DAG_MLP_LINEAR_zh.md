# 历史 X/Y Backbone + 未来已知 X 线性插值 + DAG 风格输出 MLP

本入口对应 `dag_mlp_linear`，用于 t-PatchGNN、Hi-Patch、mTAND。
历史 Y/X 联合进入原 Backbone，保留内部原有交互与预测头，不添加内部时间掩码。
未来 X 不进入 Backbone；它在数据打包时对齐到每个真实 Y 查询时刻，
与 Backbone 的 Y 预测拼接，经过原有 `DAGMLPFusion` 得到最终预测：

```text
base_Y = Backbone(Y_history, X_history)[Y channels]
X_query = LinearInterpolate(known_X_observations, Y_query_times)
Y_hat = Linear2(ReLU(Linear1(Concat(base_Y, X_query))))
```

MLP 默认隐藏宽度 64，无输出残差；不把 Backbone 的 X 预测通道传给 MLP。
只对未来 Y 的有效预测计算损失，联合更新 Backbone 和 MLP。
mTAND 保留原 KL 正则，不增加 X 预测监督。本次对齐的是 DAG 的输入/输出融合方式，
继续使用本仓库四个不规则数据集的划分、缩放、MSE 训练和指标，
不是对 DAG 规则数据集及全部超参数、训练协议的逐项复现。

## 线性插值

每变量使用当前窗口中声明为已知的历史与未来 X，绝不使用 Y 数值：

```text
t_left <= tau <= t_right
x_query = x_left + (tau-t_left)/(t_right-t_left) * (x_right-x_left)
```

先按真实时间排序，同刻重复观测取均值；不同时间的精确查询保留观测值，观测零值有效。
查询超出观测范围时沿用最近端点，不作无界线性外推；只有一个时刻时用常数，
没有观测或该变量未声明未来可用时填零。不额外向 MLP 添加 mask、间隔或静态分支。
线性插值是本次针对不规则观测的适配，不宣称 DAG 原论文采用这一插值规则。

插值可以使用查询右侧的已知 X，因此最终 Y(t) 可能依赖 X(s>t)。
这里要求这些 X 在预测发起时已知，属于已知未来外生实验，不施加 `native_future` 的时间前缀限制。
输入未来 Y 真值始终只作为标签，数据打包不会把它当作插值来源或 Backbone 观测。

## 运行

默认 batch size：USHCN=192，Activity/MIMIC/PhysioNet=32。批量运行时不要设置 `BATCH_SIZE=32`；如环境中已导出该变量，先执行 `unset BATCH_SIZE`。显式设置 `BATCH_SIZE` 仍可覆盖所有所选数据集，用于有意的批大小消融。

三个 Backbone、Activity/MIMIC/PhysioNet/USHCN 四个数据集，共 12 组，默认不运行 DIST：

```bash
bash scripts/run_dag_mlp_linear.sh all records --device cuda:0
```

单独运行：

```bash
bash scripts/run_dag_mlp_linear.sh tpatchgnn records --device cuda:0
bash scripts/run_dag_mlp_linear.sh hipatch records --device cuda:0
bash scripts/run_dag_mlp_linear.sh mtand records --device cuda:0
```

默认 seed=3407、30 epochs、原有早停；支持 `EPOCHS`、`SEED`、`PYTHON`、
`TPATCH_DATA_ROOT`、`RUN_DIR`、`DRY_RUN=1`。
结果保存到独立 `results/dag_mlp_linear/` 目录，配置中记录 `future_alignment: linear`，
协议中记录历史 Y/X、未来 X 可见性、插值边界规则、输出 MLP 和无 Backbone 未来 X 输入。

旧 `mlp` 变体继续使用前向填充（除非直接配置 `future_alignment: linear`）；
旧 `native_future` 的原生未来 X 输入和前缀约束保持不变。本入口不修改独立完整模型。

## 验证

`tests/test_dag_mlp_linear.py` 覆盖插值数值、边界、重复时刻、空/单点观测，
四数据集打包与 NumPy 插值对照、未来 Y 隔离、未来 X 不进入 Backbone、
MLP 显式公式与反向梯度、12 组计划及一轮合成训练和评估协议导出。

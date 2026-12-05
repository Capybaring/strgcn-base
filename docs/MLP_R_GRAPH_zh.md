# 恢复 MLP＋均值、R＋S 的 fast 观测级模型

该入口对应 `22a8149` 的模型结构：节点数值/时间/变量编码不变，图前逐点 MLP
后按变量求均值生成 S 和 Top-K，图注意力同时保留静态 R 和动态 S，
使用 fast 执行优化与普通观测级预测查询。没有 TCN，也不恢复图后的变量级池化。
预测端不显式复用 S，不按 Top-K 筛选查询 keys；预测 MLP 保持原实现。

## 已有有外生结果时，只补跑无外生

```bash
INPUT_MODE=NoExo BATCH_SIZE=32 TOP_K=2 \
bash scripts/run_mlp_r_graph.sh records --device cuda:2
```

沿用当前成功实验的真实 `TPATCH_DATA_ROOT`，运行环境保持一致。
无外生同时删除历史 X 和未来 X，只输入历史 Y；未来 Y 真值只作为标签。
保留相同的划分、Y 变量集合、预测窗口、scaler 协议、宏平均指标、学习率和调度器。
R 在剩余 Y 节点之间仍按原图规则使用；没有外生候选时 S/Top-K 不提供外生贡献。
这是完整移除 X 的对照，不是仅关闭未来 X 的 HistExo。

## 两组一起重跑

```bash
BATCH_SIZE=32 TOP_K=2 bash scripts/run_mlp_r_graph.sh records --device cuda:2
```

默认 `INPUT_MODE=compare`：先完成 FullExo 的 activity、mimic、physionet、ushcn，
再完成 NoExo 的相同四组，不交替执行；FullExo 包含声明已知的整段未来 X。
`INPUT_MODE=FullExo` 可仅跑有外生，`INPUT_MODE=HistExo` 可仅用历史外生。
默认 batch=32、seed=3407、epochs=30、图层数=1、Top-K=2、RevIN 关闭。
允许通过 `EPOCHS`、`SEED`、`LAYERS`、`USE_REVIN`、`RUN_DIR`、`PYTHON` 覆盖。

每次创建独立 `results/mlp_r_graph_<模式>/<时间戳>_<PID>/`。
compare 模式下目录为 `FullExo/<dataset>/` 和 `NoExo/<dataset>/`；
单模式目录直接为 `<dataset>/`。manifest 和 summary 记录输入模式及原始模型选项。
新建 worktree 使用本入口，不在正在训练的目录执行 pull/checkout。

验证包含与 `22a8149` 源码的参数初始化、前向及梯度对照，以及四数据集
NoExo 的小样本训练和输入/评价协议检查。CPU 容差内一致不代表 GPU 多轮训练指标逐位一致。
TCN 入口仅为保留既有实验复现，新的推荐入口为本脚本。

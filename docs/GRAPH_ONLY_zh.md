# 无关联选择模块的图注意力对照

入口 `scripts/run_graph_only.sh` 移除图前逐点特征 MLP、变量均值汇聚、
样本关联矩阵 S、Top-K 筛选及 S 的注意力偏置。这些模块和参数不实例化，
不是将 K 设置为变量总数，也不是只将关联偏置系数设为零。
保留节点数值/时间/变量编码、静态变量偏置 R、图层和预测端的残差前馈网络、
fast 观测点级查询与预测 MLP、已知未来 X 的输入范围以及只监督未来 Y 的协议。
旧入口及默认配置保持原行为。

```bash
INPUT_MODE=FullExo BATCH_SIZE=32 \
bash scripts/run_graph_only.sh records --device cuda:2
```

沿用成功实验的环境和 `TPATCH_DATA_ROOT`。默认只跑有外生的四个公开数据集，
依次 activity、mimic、physionet、ushcn；不跑 DIST。默认一层图编码器，
seed=3407、30 epochs、RevIN 关闭。

结果独立写入 `results/graph_only_FullExo/<时间戳>_<PID>/`，每个数据集有
config、日志、checkpoint 和指标，根目录有 manifest 和 summary。
`RUN_DIR` 可以指定全新的结果目录；已有目录会拒绝覆盖。
`DRY_RUN=1` 仅生成配置。`INPUT_MODE=NoExo` 跑同结构的无外生对照；
`INPUT_MODE=compare` 先跑全部 FullExo，再跑全部 NoExo。

图编码器的直接边只允许 source_time <= receiver_time，所有变量对均可连接，
X 与 Y 节点都被更新。预测查询读取全部有效观测隐藏表示，包含已知未来 X，
不按目标时间再截断，不读取未来 Y 的数值。

与匹配 NoExo 的差异是是否输入历史和已知未来 X。该对比衡量整个模型使用 X
的收益，包含图编码和目标查询两个路径；不能单独证明收益全部来自图编码器。
要归因到图编码器，还需另做跳过图层、其余输入与查询相同的有外生对照。
与旧 Top-K 模型的差异则同时包含取消筛选、取消 S 与取消关联特征网络。

运行中的实验使用独立 checkout；新实验可在新的 worktree 启动，避免在运行目录
pull 或切换版本。本文入口不修改数据文件，结果不会写入旧入口的默认结果目录。

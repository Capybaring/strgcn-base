# 全变量单图 MPGNN 消融

模型名 `TemporalJointMPGNN`，对照 `TemporalTripleMPGNN`。
仅将角色感知的 X→X、Y→Y、历史 X→Y 三路 MPGNN 替换为一张共享 MPGNN。
变量内 temporal attention（X/Y 独立参数）、变量身份嵌入、两次查询注意力和预测 MLP 保留。
“不区分内生/外生”指交互图的来源、接收端和消息参数；输入可用性与查询协议仍沿用原实验。

## 算子

所有有效历史 Y、历史 X 与声明可知的未来 X，在 temporal attention 后组成同一观测图。
输入 u_i=[h_i || E(variable_i)]；不添加角色嵌入。
邻居为所有满足 t_j<=t_i 的已知观测节点，包含自身、同时间戳、同变量节点。
共享算子执行一次同步更新：

- m_j = message_MLP(LN(u_j))
- a_i = mean(m_j : valid_j and t_j <= t_i)
- h'_i = residual_projection(u_i) + Dropout(update_MLP([LN(u_i) || a_i]))

允许 X→X、Y→Y、X→Y 和 Y→X，没有额外的定向融合阶段、Top-K、DCF 或时间衰减。
无合法来源时沿用算子残差投影；静态接收节点沿用原特征，静态来源仍可被读取。
全变量来源先按真实时间合并排序，以前缀和/searchsorted 聚合，不构造逐边隐藏张量。
未来 Y 标签不作为来源；晚于接收时间的未来 X 无法直接或间接影响该节点。
更新后的 Y 用作查询 Y memory；更新后的 X 重新拼接变量身份后投影到原 X memory 维度。
两次查询仍按目标时间约束读取来源。

该消融同时减少图传播轮数/参数量并移除方向约束，因此不是参数量或传播深度匹配实验。

## 训练

```bash
git pull --ff-only
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
JOBS=1 EPOCHS=50 INPUT_MODE=FullExo \
bash scripts/run_temporal_joint_mpgnn_multiseed.sh records --device cuda:2
```

默认 activity/mimic/physionet/ushcn；seed=2025/2026/2027，12次顺序训练；
USHCN batch=192，其余32，split_seed=42，上限50轮并早停。支持 HistExo、NoExo。
`DRY_RUN=1` 仅生成计划；`PROFILE_STEPS=5` 记录前5个batch同步计时。

独立输出：`results/temporal_attention_joint_mpgnn_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/`。
各seed保存指标、预测和协议，根目录 `summary_mean_std.csv/json` 汇总三seed结果。
原模型及输出入口保留。微型合成数据测试只验证执行流程，不代表真实数据效果。

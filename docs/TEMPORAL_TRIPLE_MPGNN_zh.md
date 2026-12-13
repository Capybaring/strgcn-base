# Temporal attention + 三路均值 MPGNN

模型名 TemporalTripleMPGNN，在 TemporalAttentionMPGNN（44d8fc1）上新增两个独立模块。

流程：

1. 数值投影 + 现有固定正弦时间编码；无变量/角色嵌入进入Q/K/V。
2. 每个变量内部的因果 temporal attention，X/Y两支路独立参数。
3. attention结果与变量嵌入拼接：[h_i || E(c_i)]。
4. X-X、Y-Y两个参数独立的均值MPGNN并行传播，输入64维，消息与输出32维。
5. 对更新后的点特征重新拼接变量嵌入，执行原历史X->历史Y均值MPGNN。
6. 查询融合历史Y，再查询目标时刻可见的历史/已知未来X，最后预测。

所有MPGNN均为：来源MLP -> 合法来源均值 -> 接收更新MLP + 残差投影。
X-X/Y-Y来源包括同角色的不同变量，也保留同变量、自身消息，与原TripleMPGNN邻域习惯一致。
三路都保留 t_source <= t_receiver 时间约束；Y-Y只含历史Y。
X-X含历史与已知未来X，但历史接收点无法读取未来X。
静态X接收点保持原特征；跨角色仍只有历史X->历史Y。
未添加时间衰减、DCF、GRU、滞后矩阵或额外损失。

X-X/Y-Y传播后再做X-Y；不是用旧特征同时独立运行三路。
独立存储来源消息，以cumsum/searchsorted求均值，没有逐边隐藏张量。
新增两路均值传播的聚合成本随观测数量线性增长；temporal attention仍有每变量长度平方成本。

## 主目录训练

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
JOBS=1 EPOCHS=50 INPUT_MODE=FullExo \
bash scripts/run_temporal_triple_mpgnn_multiseed.sh records --device cuda:2
```

只跑新模型：activity/mimic/physionet/ushcn，seed=2025/2026/2027，共12次顺序训练。
USHCN batch_size=192，其余32；50轮上限并保留早停，split_seed=42。
不接六个基线队列，不覆盖44d8fc1模型的已有输出，也不需要worktree。

输出：results/temporal_attention_triple_mpgnn_mean_seeds_2025_2026_2027_FullExo/<时间戳_PID>/。
各seed独立保存，根目录summary_mean_std.csv汇总三seed指标。
DRY_RUN=1生成12份配置；PROFILE_STEPS=5记录前5个训练batch的同步计时。

## 验证

新检查覆盖三模块参数独立、三阶段与稠密公式/梯度对照、跨变量传播、角色隔离、
未来X不能进入历史Y、padding/static/NoExo、12份计划及三seed×四数据集微型训练。
微型CPU训练不代表真实数据预测效果或GPU速度。

# 三个原生 Backbone：未来已知 X 输入与输出级 X→Y 时间约束

本实验对应 `native_future`，不是 `original`、`input_graph` 或输出端 MLP。
历史 Y、历史 X、已声明可用的未来 X 都按观测输入；未来 Y 只作为预测监督。
继续沿用四个记录数据集的划分、缩放、Y 目标集合、有效观测规则和变量宏平均指标。
此处未来 X 来自数据中实际未来观测，实验假设这些值在预测发起时已经可用；
未对临床等数据中这种可用性的现实可行性作额外证明。

## 时间约束

用户确认采用预测输出级约束：预测 Y(t) 不受任何 X(s>t) 数值影响，
但不要求每个历史 Y 中间节点表示逐时刻因果。保留所有已提供的历史 Y，
不对 Y-Y 或 X-X 添加三角注意力掩码，不替换原生图、Transformer、双向 GRU。

```text
X_view(t) = {全部已知 X 观测 (x,s): s <= t}
Y_hat(t)  = NativeBackbone(Y_history, X_view(t); query=t)[Y channels]
```

在进入原生编码器之前，按每个预测接收时刻移除晚时刻 X 的值和可见性，
清零被移除单元的时间。这样也阻断 X(s>t) 经 X/Y 隐藏表示间接影响 Y(t) 的路径。
同一条样本、同一组 X 可见范围的多个查询共享一次编码；各组共享同一套网络参数。
这比只在最终交叉边上添加掩码更严格，但不会要求 Backbone 内部成为在线因果编码器。

## 各主干的接入位置

- **t-PatchGNN**：`TPatchFusionDataset` 可选择按历史+预测区间构造 patch，
  未来 X 进入原有数值/真实时间/观测 mask 张量。`PatchQueryFusion.encode_queries`
  对每组 X 前缀调用原 `core.encode_queries`，保留 TTCN、patch Transformer、
  变量图和预测头；只选 Y 输出。patch 数随完整输入窗口配置，旧 checkpoint 不应直接复用。
- **Hi-Patch**：复用相同的 patch 输入与 X 前缀分组。每组仍运行原有点级图、
  层次 patch 图与时间汇聚，保留图边类型、原预测头和内部双向交互。
- **mTAND**：`MTANQueryDataset` 将未来 X 加入带 mask 的不规则时间行，
  继续保留同刻重复观测。每组 X 前缀运行原变分编码器和查询解码器，
  保留双向 GRU；共享时间行只在没有任何可见变量时清零时间。
  原 KL 正则继续使用，对各查询视图按实际查询数加权平均，不增加 X 预测损失。

未来 Y 从不进入三者的观测张量；训练器依然仅按 Y 的有效预测 mask 计算损失。
本路径无额外可学习融合模块，不进行 MLP 输出修正、输入 graph 修正或前向填充。

## 运行

默认 batch size：USHCN=192，Activity/MIMIC/PhysioNet=32。批量运行时不要设置 `BATCH_SIZE=32`；如环境中已导出该变量，先执行 `unset BATCH_SIZE`。显式设置 `BATCH_SIZE` 仍可覆盖所有所选数据集，用于有意的批大小消融。

三个 Backbone 顺序运行 Activity、MIMIC、PhysioNet、USHCN，共 12 组；不包含 DIST：

```bash
bash scripts/run_native_future_backbones.sh all records --device cuda:0
```

单独选择 Backbone 或数据集：

```bash
bash scripts/run_native_future_backbones.sh tpatchgnn records --device cuda:0
bash scripts/run_native_future_backbones.sh hipatch records --device cuda:0
bash scripts/run_native_future_backbones.sh mtand records --device cuda:0
bash scripts/run_native_future_backbones.sh all activity --device cuda:0
```

默认 seed=3407、30 epochs、原有验证集早停；可设置 `SEED`、`EPOCHS`、`PYTHON`、
`TPATCH_DATA_ROOT`、`RUN_DIR`，`DRY_RUN=1` 只生成配置。结果写入独立时间戳目录，
保留 manifest、逐组配置、日志、checkpoint、指标与汇总 CSV/JSON。
`evaluation_protocol.json` 的 `fusion` 字段明确记录原生主干、未来 X 输入和输出级时间约束。
旧 original/plugin 的默认语义和运行入口保持不变。

代价：每条样本需要按不同 X 前缀重复编码。未来 X 更新频繁时会明显增加耗时；
在保留原有全局混合结构的前提下，不能将一次已经混入晚时刻 X 的编码用于早时刻输出。
本版本是正确性优先的实现，应重新训练后比较精度与时间，不承诺性能提升。

## 验证

`tests/test_native_future_backbones.py` 检查真实主干的晚 X 梯度为零、
同一 X 对晚查询具有非零梯度、未来 Y 标签隔离、受限输入视图与原生计算一致、
四数据集未来 X 打包与 Y-only 监督，以及三个 Backbone × 四数据集的一轮合成数据训练。
这些是运行验证，不是正式数据集精度实验。

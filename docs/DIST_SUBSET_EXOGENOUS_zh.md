# DIST 六块外生变量对照

保留原始 10 个等时长块、各块内部训练/验证/测试 60%/20%/20% 的边界。从中固定选择零基编号 0、2、4、5、7、9（即第 1、3、5、6、8、10 块），覆盖早、中、晚时段。先选块再过滤无效窗口，所有 seed 与输入模式使用同一组窗口、9 个 Y 目标及原始未来标签。训练归一化只拟合选中块的训练窗口。部分训练时段晚于测试时段，属于跨时段评价。

| 划分 | 有效窗口 |
| --- | ---: |
| 训练 | 3117 |
| 验证 | 1133 |
| 测试 | 966 |
| 总计 | 5216 |

固定历史 600 秒、预测 150 秒，保留原始不规则观测。共 7,802,484 个有效观测值，比 MIMIC 当前 23,317 个有效窗口的 3,398,414 个有效观测值约多 1.30 倍（总量为 2.30 倍）。按 FullExo 的输入节点计，DIST 六块为 6,849,973，MIMIC 为 1,624,852，约 4.22 倍。窗口长度、变量数量和观测稀疏程度不同，六块不能视为相同计算量。

专用入口使用 TemporalTripleMPGNN 的三路分层门控均值，默认 batch_size=32、50 轮上限及原有早停，2024–2028 五个 seed，按 seed 顺序交替执行 FullExo 和 NoExo，共 10 次训练。NoExo 删除全部历史和未来 X，Y 目标不变。不会运行 GHL 或基线模型。

```bash
python scripts/run_dist_subset_exogenous.py \
  --dist-data /home/ybhuo/hq/STRGCN/data/processed/DIST.npz \
  --device cuda:2 --batch-size 32
```

默认输出至 results/dist_subset_exogenous/运行时间目录。根目录保存 manifest.json、runs.json 和两行 summary_mean_std.json/csv，每种输入模式单独计算五个 seed 的均值与样本标准差。失败运行标记为未完成。可用 --plan-only 仅生成配置，--aggregation mean 可明确改跑原始三路均值；正式训练不要传 --max-samples-per-split 或 --epochs 1 等诊断参数。

常规四数据集入口仍用完整 10 块。本次子集选取仅在专用入口生效，处理器也支持在已有配置中显式设置 selected_blocks。

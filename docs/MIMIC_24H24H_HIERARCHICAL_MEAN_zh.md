# MIMIC 24小时历史预测24小时：仅本模型

入口为 `scripts/run_mimic_24h24h_hierarchical_mean.sh`。仅运行当前 TemporalTripleMPGNN 的三路分层门控均值版，默认seed=2024–2028，FullExo与NoExo成对执行，共10次训练。模型结构、三路独立参数、变量门控、节点门控、时间约束和查询解码保持不变。

历史使用[0,24)小时，未来使用[24,48]小时，保留48小时归一化尺度。继续使用原始不规则MIMIC患者记录，不读取冻结的12→36插值文件。53个Y、43个X及split_seed=42患者划分规则不变；任务有效性按新窗口重新判断，不预先假定与12→36有效任务数完全相同。未来Y仅作真实观测标签。FullExo提供历史及已知未来X，NoExo移除所有X。

在服务器仓库根目录执行：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_24h24h_hierarchical_mean.sh --device cuda:0 --batch-size 32 --epochs 50
```

数据根目录下须有此前原始MIMIC文件 `mimic/processed/mimic.pt` 及该数据读取器所需的原配套文件；不能指向 `prepared_linear/mimic`。

仅FullExo或NoExo分别追加`--input-mode FullExo`、`--input-mode NoExo`。可用`--seeds`指定子集。默认batch=32、最大50轮，保留原早停；显存不足可用`--batch-size 16`。

结果写入`results/mimic_24h24h_temporal_triple_hierarchical_mean_strict_compare_exogenous/<时间戳_PID>/`，两种输入模式分开汇总；单模式目录以模式名结尾。manifest、每次config和summary均记录24→24任务。旧12→36入口及全局默认数据协议保持原行为。

仅生成配置、检查队列而不训练：

```bash
DRY_RUN=1 bash scripts/run_mimic_24h24h_hierarchical_mean.sh --device cuda:0
```

当前共享MIMIC入口默认启用严格可复现设置，模型结构不变；详见[严格复现说明](STRICT_REPRODUCIBILITY_zh.md)。

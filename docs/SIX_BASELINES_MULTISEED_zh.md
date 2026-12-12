# 六个原有基线：2025、2026、2027 三 seed

此入口仅增加多 seed 调度、独立输出和汇总，不修改模型、数据处理、融合、损失或评价实现。

| 类型 | 模型 | 沿用入口 | 接入方式 |
|---|---|---|---|
| 规则 | DAG、CrossLinear、XLinears | run_regular_linear_all.sh → run_regular_baselines.py | 原线性插值规则化；DAG 原生接入未来 X，另两者保留 FutureX-MLP |
| 不规则 | t-PatchGNN、Hi-Patch、mTAND | run_dag_mlp_linear.sh → run_query_fusion.py | 原 dag_mlp_linear：历史 X/Y 进入主干，已知 X 线性对齐后经输出 MLP 融合 |

不规则方案对应历史提交 e4034e6（曾用于 strgcn-dag-mlp worktree），当前代码已包含。
本入口不切换到 native_future、original 或其它插件方案。继续使用 FullExo、原始有效未来 Y 监督、
现有 MinMax/USHCN预处理空间与变量宏平均评分。数据划分固定 split_seed=42，训练 seed 分别2025/2026/2027。

USHCN batch=192，其它三个=32，与当前原入口的源配置一致，不继承环境中的 BATCH_SIZE 或 SEED。
保留原学习率、调度器、最大轮数和早停（当前常用配置最多30轮，早停patience=5）。
只有显式 EPOCHS 才统一覆盖轮数；不跟随自研模型入口自动改成50轮。

## 主目录运行

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
JOBS=1 GROUP=all \
bash scripts/run_six_baselines_multiseed.sh records --device cuda:2
```

共72组独立训练，默认 JOBS=1：三个seed和各模型、数据集顺序运行，同一时间训练一个模型。
如需三个seed并发可显式设 JOBS=3，但会共享指定GPU并竞争资源。
如需先跑新 temporal attention 模型，再只补基线的 mimic/physionet/ushcn，
使用 scripts/run_temporal_then_six.py，详见 docs/TEMPORAL_ATTENTION_MPGNN_zh.md。
CPU、主机内存和磁盘也会共享，因此并行耗时不可作为单模型速度对照。

单独跑三个规则或三个不规则模型：使用同一命令，GROUP=regular 或 GROUP=irregular。
只跑 USHCN：将 records 改为 ushcn。DRY_RUN=1 只生成配置，不加载数据和训练。
支持 PYTHON、RUN_DIR 指定解释器与新的结果根目录。旧的单 seed 入口不变。

## 输出

```text
results/six_baselines_original_seeds_2025_2026_2027_all/<时间戳_PID>/
  manifest.json
  seed_status.json
  seed_2025/
    regular/<dataset>/<model>/{config.yaml,run.log,checkpoints/,results/}
    irregular/<dataset>/<backbone>/<dataset>/2025/dag_mlp_linear/{config.yaml,run.log,checkpoints/,results/}
  seed_2026/...
  seed_2027/...
  summary_all_seeds.json
  summary_mean_std.json
  summary_mean_std.csv
```

内部目录保留原 runner 的结构。各 family 下还有 <dataset>.log 记录 runner 日志。
汇总共24行（6模型×4数据集），每行记录3个seed的MSE/MAE均值和样本标准差（ddof=1）。
缺失指标标记 complete=false，任何子任务失败均返回非零退出码；查看该模型 run.log。
计划模式生成 planned_runs.json，记录全部72个独立路径和实际batch/epoch配置。
不会改写源数据、配置模板或历史结果；新输出根目录已存在时拒绝运行。

## 验证

```bash
python -m pytest -q tests/test_six_baselines_multiseed.py
```

检查72份配置的seed/原超参数/批大小/原融合方案，独立group入口，
六模型×四数据集×三seed微型训练、汇总及失败处理。微型训练不代表真实GPU性能或精度。

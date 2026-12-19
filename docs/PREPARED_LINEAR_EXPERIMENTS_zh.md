# 离线插值数据的六基线实验

默认运行 DAG、CrossLinear、XLinears、t-PatchGNN、Hi-Patch、mTAND，PhysioNet、MIMIC、DIST、GHL 四数据集，2024–2028 五个 seed，FullExo 共 120 次顺序训练。统一 batch_size=32，保留基线原有轮数上限、优化器和早停。

## 数据放置

将 Downloads 中的整个“四数据集_线性插值_20261219”文件夹复制到服务器，可重命名为 data/prepared_linear。每个数据集目录的原名 physionet、mimic、dist、ghl 保留。

```text
data/prepared_linear/
├── physionet/
│   ├── metadata.npz
│   ├── manifest.json
│   ├── clinical_seen_scaler.npz
│   ├── clinical_seen_scaler.json
│   ├── train.npz
│   ├── valid.npz
│   └── test.npz
├── mimic/     # 与 physionet 相同的文件种类
├── dist/      # 无需 clinical_seen_scaler
└── ghl/       # 已丢弃后的版本，无需再次丢弃
```

预处理数据不纳入 Git。GHL_random_drop.npz、报告等根目录文件可保留，但训练不读取它们。入口只读取各数据集五份主体文件及医疗归一化文件，不需要重新上传原始 PT 或完整 DIST。

医疗数据的 clinical_seen_scaler.npz 使用原 TPatchRecordProcessor 和 TPatchInputScaler 在固定 split_seed=42 的训练加验证 seen records 上拟合，无测试记录。DIST、GHL 使用 metadata.npz 中预先冻结的训练窗口 MinMax。所有六个模型在同一数据集使用相同参数。全缺失填0的位置在归一化后仍置0，真实观测零值则正常变换。

如果只有早期导出的数据文件夹、缺少医疗归一化文件，在持有原始 PT 的机器上先运行以下命令，再将生成的两个文件复制到服务器各自目录。已有文件不会被覆盖。

```bash
python scripts/prepare_clinical_scalers.py \
  --data-root /path/to/四数据集_线性插值_20261219 \
  --tpatch-data-root /path/to/tpatch-data
```

## 运行

```bash
python scripts/run_prepared_linear.py \
  --data-root /home/ybhuo/hq/STRGCN/data/prepared_linear \
  --device cuda:2 --batch-size 32
```

先用 --plan-only 检查 120 份配置。可通过 --datasets、--models、--seeds 选子集。--small-model、--max-samples-per-split、--epochs 属于诊断或显式覆盖。可选 --input-modes FullExo NoExo，默认仅 FullExo。

结果在 results/prepared_linear/运行时间目录，包括 runs.json 和按模型、数据集、输入模式分别汇总的 summary_mean_std.json/csv。标准差为五个 seed 的样本标准差，缺少或失败的 seed 明确标记 complete=false。数据在源文件中已经划分和插值，训练时不会再次切分、随机丢弃或重做输入插值。

## 实际输入

- 规则模型使用 regular_history 和 regular_future_x，前者按 Y、X 顺序重排。输出使用实际 future_grid 的逐段线性权重映射至原始 Y 查询，正确处理 DIST 和 GHL 最后一个较短间隔。
- 三个不规则基线使用原始历史节点及现有 patch/mTAN 打包机制，MLP 从 aligned_future_x 读取原始查询时刻的外生向量。不会把未来规则网格当作原始查询序列。
- 未来 Y 只作为原始监督，保留相同目标掩码和逐变量宏平均评价。记录归一化参数、原生时间单位和原始源 manifest。
- MIMIC 仅两个历史规则点，PhysioNet 为九点，此分辨率来自已确定的数据协议。DAG 的 patch_len 针对短序列取不超过 seq_len/2 的整数（至少1），其他模型核心不变。

该协议改变了模型使用的网格。旧实验结果应与本协议单独汇总。医疗归一化保持此前 seen-record 方式。

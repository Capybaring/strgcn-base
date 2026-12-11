# 经典 DCF 变量级滞后时间估计与 MPGNN

## 范围和输入输出

以 8a9978a / fe98f8a 的无时间衰减结构为对照，只增加 DCF 滞后估计和 MPGNN 的标量边权。
不恢复独立时序图，不向 attention 拼接时间特征；节点编码、特征 attention、查询、损失和数据处理保持原样。

输入为隐藏编码前的历史观测标量、真实时间戳、变量 ID 和有效观测掩码。
这里的原始标量指数据适配器提供的数值，可能已经按原实验协议缩放，不是隐藏特征。
每个变量独立的正仿射缩放不改变 DCF，因此不重新读取、改写或预处理原始数据文件。
估计只使用历史动态 X 和历史 Y，不使用未来 X、未来 Y 真值或静态 X 基线。

输出 `lag[B,V_Y,V_X]`，轴由 `receiver_var_ids` 和 `source_var_ids` 明确给出。
`lag[b,y,x] > 0` 表示 X 领先 Y，该变量对在这个样本中具有这一估计滞后。
每个样本/窗口只计算一张矩阵，所有历史接收节点共享，不生成随接收时刻变化的矩阵。
矩阵是有方向的 X→Y 子矩阵，不输出因果发现结论。

## DCF 计算

对每个变量的有效历史值做整体均值、总体标准差归一化；不在每个 lag bin 内重新拟合均值方差。
对于 X 的观测 j 和 Y 的观测 i：

`delta_ij = t_i^Y - t_j^X`

`UDCF_ij = ((x_j-mean_x)/std_x) * ((y_i-mean_y)/std_y)`

只统计 `0 <= delta_ij <= max_lag` 的配对，因此当前模块估计的是 X 领先 Y 的非负延迟。
`max_lag = dcf_max_lag_fraction * (历史最大时间-历史最小时间)`，默认比例0.5。
默认17个中心均匀分布在 [0,max_lag]，间隔 `bin_width=max_lag/(bins-1)`。
每个观测对按实际时间差分配给最近中心；不插值、不对观测数量做截断采样。
区间采用 [center-width/2,center+width/2)，并裁剪到 [0,max_lag]。

`DCF_yx(k) = sum(UDCF_ij in bin k) / pair_count_yx(k)`

每个变量默认至少3条观测、标准差大于1e-6；每个 bin 默认至少5个配对才有效。
取有效 bin 中绝对 DCF 最大的中心作为滞后，保留该峰原始相关性的正负号。
并列峰选择较小的滞后。不把正、负峰平均为一个未必存在的滞后。
测量误差未作为输入提供，因此不进行测量误差方差扣除；也不做显著性检验、去趋势或周期去混叠。
这是经典全局归一化 DCF 的统计实现；不是神经估计器、ZDCF 或逐 bin Pearson 相关。
DCF 峰可能超过 [-1,1]，不会为选峰强行裁剪。

常量、过稀、无合法配对、零时间跨度的变量对标记 `supported=false`。
其 lag 数值占位为0，不代表确认零滞后；有效的零滞后与未知关系由 supported 区分。
峰值不是置信概率，周期和短窗口都可能产生歧义。bin 数量、范围和配对阈值需要验证集消融。

## 如何辅助 MPGNN

历史 X→历史 Y 的原时间约束保留，即 `delta_ij>=0`；融合只更新 Y。
来源消息 MLP 和接收端更新 MLP 的参数及结构不变。
对受支持的变量对：

`proximity_ij = exp(-0.5*((delta_ij-lag_yx)/bandwidth)^2)`

`w_ij = (1-lag_strength) + lag_strength*proximity_ij`

`bandwidth = bin_width * lag_bandwidth_bins`

默认 strength=0.5、bandwidth_bins=1。
这是以 DCF 估计滞后为中心的对齐核，而不是以0为中心的单调时间衰减。
相同变量对共享 lag，但不同观测边按实际时间差获得不同的对齐权重。
未知/静态变量对使用 w=1，不凭空设置零边，也不将相关系数正负号直接乘到消息上。

`mean_i = sum_j(w_ij * message_j) / sum_j(w_ij)`，求和只含合法历史 X。

所有来源权重在统计精度下先归一化再聚合，避免低精度下小核权重下溢。
strength=1 且整个合法邻域的核权重下溢为0时，回退到原合法邻域均值。
空邻域仍保持 Y 不变。关闭模块或 strength=0 时，直接使用原 prefix sum + searchsorted 路径。
NoExo 没有历史 X，因此与原 NoExo 模型数值等价。

DCF 在 no_grad 下计算，没有可训练参数；MPGNN 和其余网络仍由预测损失训练。
一张矩阵使用整个历史窗口，故不能宣称严格的历史接收时刻前缀隔离。
protocol 记录 prefix_causal=false，特征 attention 的直接因果掩码保持不变。

## 计算与诊断接口

DCF 对历史 X/Y 原始观测配对做分块标量乘积与 scatter-add，复杂度 O(N_X*N_Y)。
中间量不包含边×隐藏维度，不使用逐边神经 MLP 或循环状态。
MPGNN 只构造分块标量权重，再与节点消息矩阵相乘。
新增统计模块不增加任何可训练参数；默认 D32/H4 的总参数仍为36705。
模型/梯度以及默认四数据集的微型完整训练测试见 tests/test_dcf_lag.py 和 tests/test_causal_graph_mpgnn.py。

```python
diagnostics = model.estimate_lags(**batch)  # 不运行隐藏编码器和预测头
lag = diagnostics['lag']                  # [B,V_Y,V_X]，与 batch_timestamp 同单位
valid = diagnostics['supported']
x_ids = diagnostics['source_var_ids']
y_ids = diagnostics['receiver_var_ids']
curve = diagnostics['curve']              # [B,V_Y,V_X,bins]
counts = diagnostics['pair_counts']
peak_value = diagnostics['peak_correlation']
peak_pairs = diagnostics['peak_pairs']
```

时间单位沿用现有适配器的归一化实际时间。转成小时/月/毫秒时，需要乘回该数据适配器的时间缩放因子。
本模块不会把归一化数字标记成秒。诊断张量由接口返回，避免默认保存每个 epoch 的全部矩阵。

## 运行和对照

默认 batch size：USHCN=192，Activity/MIMIC/PhysioNet=32。批量运行时不要设置 `BATCH_SIZE=32`；如环境中已导出该变量，先执行 `unset BATCH_SIZE`。显式设置 `BATCH_SIZE` 仍可覆盖所有所选数据集，用于有意的批大小消融。

代码同步后，在服务器原环境执行（默认四数据集、最多50轮、保留早停）：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo LAG_DCF=1 TIME_DECAY=0 EPOCHS=50 PROFILE_STEPS=5 \
bash scripts/run_causal_graph_mpgnn.sh --device cuda:2
```

默认新结果目录：
`results/causal_graph_mpgnn_dcf_lag_no_time_decay_FullExo/<时间戳_PID>/FullExo/<dataset>/`。
原无衰减对照设 LAG_DCF=0，仍保存到 causal_graph_mpgnn_no_time_decay_FullExo。
历史结果和历史报告不改写。NoExo 使用 INPUT_MODE=NoExo。
可通过 DCF_BINS、DCF_MAX_LAG_FRACTION、DCF_MIN_PAIRS、DCF_MIN_OBSERVATIONS、LAG_STRENGTH、
LAG_BANDWIDTH_BINS 设置参数；实际值写入 config、manifest 和 metrics protocol。

```bash
python -m pytest -q tests/test_dcf_lag.py tests/test_causal_graph_mpgnn.py
python scripts/benchmark_causal_graph_mpgnn.py --device cuda:2 --batch-size 32 \
  --variants no_lag dcf_lag --output /tmp/dcf_lag_cuda_b32.json
```

本地 CPU 合成 B32 对照报告在 reports/dcf_lag_cpu_b32.json，只包含模型前向、masked MSE 和反向。
它不是实际数据/GPU速度或预测精度证据。

## 参考

- Edelson & Krolik, 1988, The Discrete Correlation Function: A New Method for Analyzing Unevenly Sampled Variability Data：
  https://ui.adsabs.harvard.edu/abs/1988ApJ...333..646E/abstract
- Larsson 的 DCF 方法说明（第6页的原始配对和分箱公式）：
  https://fermi.gsfc.nasa.gov/science/mtgs/fermi_jansky/slides/SLarsson.pdf

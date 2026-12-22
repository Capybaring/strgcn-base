# 严格可复现运行

当前MIMIC关系复用attention入口默认启用严格模式，模型结构和公式保持不变：

```bash
TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
bash scripts/run_mimic_24h24h_hierarchical_mean.sh \
  --device cuda:1 --batch-size 32 --epochs 50
```

仍为2024–2028五个seed、FullExo与NoExo，共10次。`hierarchical_query`兼容入口及共享MIMIC runner的hierarchical_mean、three_attention入口也默认启用。严格运行的结果目录增加 `_strict`，例如 `results/mimic_24h24h_temporal_triple_hierarchical_mean_strict_compare_exogenous/<时间戳_PID>/`。

## 实际启用的设置

| 范围 | 设置 |
| --- | --- |
| Python启动与cuBLAS | 每个训练子进程在导入Torch前设置PYTHONHASHSEED为该seed、CUBLAS_WORKSPACE_CONFIG=:4096:8；直接调用main.py时必要会重启解释器以真正固定hash seed |
| Python、NumPy、Torch、CUDA随机数 | 全部按训练seed重置 |
| 确定性算法 | `torch.use_deterministic_algorithms(True, warn_only=False)`，没有确定性实现的算子直接报错，不降级成警告 |
| cuDNN与精度 | deterministic=True、benchmark=False；使用IEEE FP32，禁用TF32 |
| Attention后端 | 保留原SDPA公式，严格模式只允许math后端，关闭flash、memory-efficient及cuDNN SDPA；模型的Q/K/V、门控、残差、参数数量均不变 |
| CPU并行 | OMP、MKL、Torch线程和interop线程固定为1 |
| 数据加载 | 训练、验证、测试使用相互独立的Torch Generator；worker的Python和NumPy随机数由Torch worker seed初始化。验证和测试继续不shuffle |

数据加载随机流从dropout随机流中独立出来，因此验证、测试迭代不会推进训练打乱顺序的随机流。该设置会改变旧版的随机数消耗顺序；**同seed的严格版结果不要求等于过去非严格版结果**，要求的是相同严格环境下重复运行一致。

## 记录与核对

每个模型结果目录新增 `reproducibility.json`，记录：

- Python、NumPy、Torch、CUDA/cuDNN版本，GPU名称与计算能力；
- 实际确定性标志、SDPA后端、线程数、hash seed和cuBLAS环境设置；
- Git提交、工作目录是否有改动，以及实际实现/配置文件内容的组合SHA256；源码指纹覆盖main.py及models、trainers、datasets、data_processors、utils、config、scripts中的相关源文件，包括未跟踪但未被忽略的源文件；
- 最佳epoch（从0开始）、最佳验证分数；
- 测试真正加载的model.pth路径及权重张量值的SHA256。该指纹不依赖检查点压缩包的文件名或序列化元数据。

启动时输出 `REPRODUCIBILITY`，测试加载模型时输出 `TEST_CHECKPOINT`。TPatch的metrics.json和evaluation_protocol.json也包含运行记录。原始数据划分、标签和归一化协议不变，原record_splits.npz和scaler文件继续保存。

## 快速重复检查

先只选择一个seed重复运行两次，默认会生成不同的时间戳目录：

```bash
for repeat in 1 2; do
  TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
  bash scripts/run_mimic_24h24h_hierarchical_mean.sh \
    --device cuda:1 --batch-size 32 --epochs 3 --seeds 2024
done
```

核对同一模式的epoch_result.json、最佳epoch和权重指纹、test_y_pred.npy、test_y_true.npy、test_y_mask.npy及MSE/MAE。3轮用于检查重复性，不是正式50轮结果。

其他main.py实验可在训练配置中加入 `strict_reproducibility: true`，或者直接使用 `python main.py --config_path ... --strict-reproducibility`。MIMIC runner的 `--no-strict-reproducibility` 可显式回到原运行设置，输出目录也会去掉strict标记。

## 适用边界

要求相同源代码、输入数据内容、配置、软件版本及硬件。严格模式目前针对单进程训练，不承诺不同GPU型号、Torch/CUDA版本之间逐位相同，也不承诺中断恢复与未中断训练轨迹一致。若框架没有某个CUDA算子的确定性实现，会明确失败，需要定位具体算子；不要用warn_only或关闭严格设置掩盖该错误。严格队列在普通错误时停止；明确OOM是例外，会保留失败记录并继续其他实验，不改变严格复现设置或batch size。详见[OOM处理](OOM_CONTINUATION_zh.md)。

math attention及确定性归约可能降低速度或增加显存使用，原receiver chunk和score budget仍有效。CPU完整重复训练测试可验证随机流和保存/加载流程；CUDA重复测试需要CUDA机器执行。

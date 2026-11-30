# 同构外生插件消融

新增 `homogeneous` variant，仅支持 `TPatchQueryFusion`、`HiPatchQueryFusion`、`MTANQueryFusion`（mTAND）。对应的 X 编码器分别是仓库中现有的原生 t-PatchGNN、Hi-Patch 和 mTAN variational encoder-decoder，使用与各自 backbone 相同的编码器超参数，参数独立。移除 X 分支的输出预测 MLP，只使用其预测头前特征。

Y 历史编码器、原预测头、目标变量映射均沿用现有 adapter。融合为 `H_Y + Linear(MultiheadAttention(Q=Linear(H_Y), K=Linear(H_X), V=Linear(H_X)))`，随后交给原预测头。不使用 Voronoi 几何、DGT、滞后转移或额外时间/变量 attention bias。

## 信息与特征接口

- 同构插件读取与 Voronoi variant 相同的原始有效 X 节点（role 0 历史 X、role 2 已知未来 X），不读历史 Y 或未来 Y 标签。FullExo 可见所有已提供 X，与现有 Voronoi 配置相同；HistExo/NoExo 由现有数据集控制输入。
- X 的 patch 宽度和绝对归一化时钟沿用 backbone；patch 数扩展到完整历史+预测窗口，以编码已知未来 X。保留重复观测、观测零及 mask。右端点归入末 patch。
- patch 模型在现有预测时间上暴露每个 X 变量的 pre-head 特征；这些时间×X 变量特征作为 cross-attention 的 K/V。整段没有观测的变量和补齐的预测时间不进入 K/V。
- mTAND 原生 pre-head 表示是共享多变量 latent，因此 K/V 是预测时间上的共享特征，不人为复制成每变量表示。逐样本编码，避免 ragged padding 改变 GRU 状态。
- 完全没有 X 的样本直接返回 Y 特征，无额外偏置更新；模型支持混合空/非空 X batch。
- mTAND 保留 backbone 原 forecast MSE + KL；X variational 分支使用相同 `kl_weight` 的独立 KL（按整个 batch 平均，空 X 贡献 0）。训练重参数采样，评估 posterior mean，与原生核心一致。patch 模型仍使用原预测损失。此 KL 是 variational X 编码器的正则项，应在报告消融时注明。

## 公平对照运行

在仓库根目录、已安装现有依赖的远程环境运行。数据路径与原脚本一致；不修改数据和已有结果。输出目录默认附带时间戳；训练配置中的 batch size 不变，除非显式设置 `BATCH_SIZE`。默认 seed=3407、最多 30 epochs，沿用原早停、优化器、学习率、缩放、数据划分和评估指标。每次运行保存 manifest、实际 config、日志、checkpoint、指标和 summary.csv；manifest 包括 commit、工作区状态与设备设置。参数量会随插件架构变化，结果中的 parameter_count 可用于报告。

```bash
# 三个 backbone × 五个数据集（含 DIST）× Voronoi/同构插件，顺序运行
COMPARE=1 bash scripts/run_homogeneous_query_fusion.sh all all --device cuda:1

# 单个 backbone；分别可选 tpatchgnn、hipatch、mtand
COMPARE=1 bash scripts/run_homogeneous_query_fusion.sh hipatch activity --device cuda:1

# 若当前方法为另一种 Voronoi，显式指定配对基准
COMPARE=1 REFERENCE_VARIANT=voronoi_star bash scripts/run_homogeneous_query_fusion.sh mtand ushcn --device cuda:1

# 只跑同构插件
bash scripts/run_homogeneous_query_fusion.sh tpatchgnn activity --device cuda:1

# 只生成正式配置，检查 batch size 和设备，不训练
DRY_RUN=1 COMPARE=1 bash scripts/run_homogeneous_query_fusion.sh all activity --device cuda:1
```

可设置 `PYTHON`、`TPATCH_DATA_ROOT`、`DIST_DATA_PATH`、`RUN_DIR`；设备由共用脚本解析，与既有启动入口一致。`--device cuda:1` 指进程可见的第二张卡；若额外设置 `CUDA_VISIBLE_DEVICES`，索引遵循该映射。

原 `run_voronoi_query_fusion.sh`、配置和 Voronoi 实现未改动。通用单次脚本也支持 `bash scripts/run_query_fusion.sh hipatch activity homogeneous --device cuda:1`。手写 YAML 时设置 `model_params.fusion_mode: homogeneous` 和 `dataset_params.homogeneous_plugin: true`；使用对应 QueryFusion/MTANQuery 数据集。

## 验证

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_homogeneous_plugin.py
```

测试覆盖三个原生核心、四类记录数据、FullExo/HistExo/NoExo、预测头一致性、独立参数、标签隔离、X 特征敏感性、空 X 恒等路径、有限梯度及正式配置配对。CPU 合成数据短训练仅用于验证流程，不能作为正式精度对比；完整实验请按上面的远程命令运行。

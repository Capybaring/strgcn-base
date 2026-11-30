# VoroDGT：绝对密度简化版

本入口对应新版模型图：固定变量位置的绝对密度向量直接输入小型 MLP，之后只
与来源变量嵌入拼接。旧 `voronoi_star` 是相对密度复杂版，两者单独命名，旧
检查点和结果不变。正式实验必须使用 `vorodgt`，不能沿用旧入口判断新方案。

## 一条命令：三模型 × 五数据集 × 两种密度设置

在已激活训练环境的仓库根目录运行：

```bash
COMPARE=1 BATCH_SIZE=32 bash scripts/run_vorodgt_query_fusion.sh all all --device cuda:1
```

依次运行 t-PatchGNN、Hi-Patch、mTAND；每个模型运行 Activity、MIMIC、PhysioNet、
USHCN、DIST；每组依次运行 `vorodgt_no_density`、`vorodgt`，共 30 次训练。
默认 K=2，seed=3407，最多 30 轮，保留已有配置的早停规则。批大小由环境变量
覆盖。输出使用新的 `results/query_fusion/vorodgt_...` 根目录，拒绝覆盖旧目录。
可用 `DRY_RUN=1` 检查计划，`RUN_DIR` 指定新目录；`TPATCH_DATA_ROOT` 和
`DIST_DATA_PATH` 指定数据。单个实验也支持：

```bash
BATCH_SIZE=32 bash scripts/run_query_fusion.sh hipatch mimic vorodgt --device cuda:1
```

## 与简化公式的对应

沿用接收点为中心的时间几何与星形邻居：各变量严格前后最近时间组、同步
观测和自身；重复时间保留全部值。双侧 L=(left_gap+right_gap)/2，单侧镜像
L=gap，没有正间隔则密度未知。变量索引不参与距离计算。

```text
rho_i|c = 1/L_i|c
rho_i   = [rho_i|0, rho_i|1, ..., rho_i|V-1]
d_i     = phi(rho_i)
b_ij    = eta_layer([d_i, E_cj])
e_ij    = e_base_ij * ones + lambda_layer * b_ij
alpha_ij[channel] = softmax_{j in N(i)} e_ij[channel]
message_i = sum_j alpha_ij * v_j
```

- rho 是原始绝对密度，无参考标定、相对归一化、对数输入或裁剪。
  内部复用的几何函数暂存 log(rho) 以计算长度，送入 phi 前会还原 rho。
  密度单位由模型统一的时间单位决定；使用归一化时间时不是“每小时”密度。
- phi 是 `Linear(V,d) -> SiLU -> Linear(d,d)`，固定位置对应模型全局变量 ID。
  含接收点自身变量；非 X/缺失/无法计算密度的槽位固定为 0，不移位。合法
  有限单元的密度严格为正，0 专用于未知，不添加第二个掩码向量或身份输入。
- E_cj 直接使用节点编码的同一 `variable.weight`，不新增变量嵌入表。
- 每层 eta 是 `Linear(2d,d) -> SiLU -> Linear(d,d)`，输出重排到各头、各通道。
  输入仅有 d_i 和 E_cj，没有 q/k、局部 z、a、S、u 或边类型。
- 同一接收点的同来源变量边共享调制；不同观测的内容注意力仍可不同。
  输入槽位保留了变量归属，phi 可以学习不同变量密度组合。
- 星形几何、rho、d_i 在一次前向中计算一次，各层复用；每层 Q/K/V、eta、
  门控、输出投影与 FFN 独立。E_cj 所用变量嵌入表各层共享。
- 每层注意力后一次残差，FFN 后再一次残差，层输出作为下一层输入。
  密度不拼入内容 LayerNorm，原有时间与变量关系偏置、交叉注意力和预测头保留。
- 无任何已知密度的接收点屏蔽密度调制。数值超出模型 dtype 时显式报错，
  不静默修改原始密度含义。

## no_density 对照

两版本保留相同图、phi/eta 模块和参数总数。`vorodgt_no_density` 显式绕过
phi/eta；有密度版本的每头每通道门控 lambda 初始化为 0。相同权重、零门控
时输出严格一致；训练后通过门控学习调制。没有参考扫描，trainer 不会对该
编码器调用旧版 fit_reference。检查点与结果协议写入
`architecture = VoroDGT absolute-density simplified v1` 供结果核对。

功能验证包括公式输入审计、复用变量嵌入、同变量边调制一致性、门控与梯度、
分块重计算、标签隔离、保存恢复、三模型五数据集接入和 CPU 单轮端到端训练。
这些检查不代表正式预测收益，也不保证实际 GPU 批大小的显存占用。

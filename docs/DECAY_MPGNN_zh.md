# DecayMPGNN v2：双路衰减记忆、MPGNN 与神经关系矩阵

本入口使用模型 `DecayMPGNN` v2，保留所有旧模型和入口。两路内部均允许跨变量
消息传递，尚未启用外生通道独立。不是原始 DCF 或完整 GRU-D 的复现。

## 运行

环境沿用 `requirements-exen.txt`，不新增图学习或 ODE 依赖：

```bash
pip install -r requirements-exen.txt
# 单次 Activity；直接使用可见 GPU 编号，不强制覆盖调度器的设备映射。
bash scripts/run_decay_mpgnn.sh activity --device cuda:2
# 四个 record 数据集顺序运行：Activity、MIMIC、PhysioNet、USHCN。
bash scripts/run_decay_mpgnn.sh records --device cuda:2
# 输入消融，保持目标集合与数据划分一致。
INPUT_MODE=HistExo bash scripts/run_decay_mpgnn.sh activity --device cuda:2
INPUT_MODE=NoExo bash scripts/run_decay_mpgnn.sh activity --device cuda:2
# 先全部 FullExo，再全部 NoExo。
INPUT_MODE=compare bash scripts/run_decay_mpgnn.sh records --device cuda:2
# processed 数据集（包括 DIST）显式选择；默认不运行 DIST。
bash scripts/run_decay_mpgnn.sh BE --device cuda:2
# 只导出配置，不读取数据、不训练。
DRY_RUN=1 bash scripts/run_decay_mpgnn.sh records --device cuda:2
```

默认 30 epochs、早停 5、seed=3407、D=32、4 heads、1 层路内 MPGNN。
record 默认 batch：USHCN=192，Activity/MIMIC/PhysioNet=32；不设置 BATCH_SIZE 时直接继承各数据集配置。
如已导出 BATCH_SIZE=32，先执行 unset BATCH_SIZE。processed 沿用对应旧配置的 batch 和任务长度。每次创建新目录
`results/decay_mpgnn_<INPUT_MODE>/<时间戳>_<PID>/`，保留配置、manifest、日志、checkpoint、
预测、mask、变量/窗口索引、评价协议和汇总。`RUN_DIR` 可指定不存在的输出根目录。

可用环境变量：`PYTHON`、`TPATCH_DATA_ROOT`（默认 `data/tpatch-data`）、
`PROCESSED_DATA_ROOT`（默认 `data/processed`）、`BATCH_SIZE`、`EDGE_CHUNK`（默认64）、
`LAYERS`、`EPOCHS`、`SEED`。chunk 是执行分块，不裁剪时间邻域。
全部 Python 参数见 `python scripts/run_decay_mpgnn.py --help`。

在服务器主目录运行 MPGNN 特征提取 + 图注意力融合版本，全部四个数据集、最多50轮：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master
unset BATCH_SIZE

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo EPOCHS=50 PROFILE_STEPS=5 CHECKPOINT_MESSAGES=1 \
bash scripts/run_decay_mpgnn.sh records --device cuda:2
```

该旧版本包含 GRU 式时间衰减记忆和神经关系矩阵，不使用新版本的 LAG_DCF / TIME_DECAY 开关。

## 数据流与节点信息

```text
真实观测：历史 Y、历史 X、声明已知的未来 X
                    |
共享编码 Linear([值 || 标准固定正余弦 P(t)]) + 变量 embedding
                    |
        +-----------+------------+
        |                        |
Y：逐变量衰减记忆          X：逐变量衰减记忆
   + 因果 MPGNN              + 因果 MPGNN
   允许跨 Y 变量             允许跨 X 变量
        |                        |
        +-------- X→Y matrix SDPA --+
                    |
查询：目标时间 P(t) + 目标变量 embedding
                    |
依次读取融合后 Y 记忆、X 记忆（各有独立 Q/K/V）
                    |
预测头 → 未来 Y → 既有 MSE
```

动态节点严格使用 `h0=W[value || P(t)]+b+E_variable`。
`P(t)[2k]=sin(t/10000^(2k/D))`，`P(t)[2k+1]=cos(t/10000^(2k/D))`。
使用数据集已有连续时间单位/缩放，不换成观测序号。
角色、动态/静态 embedding 进入记忆、消息函数和 attention 的 Q/K/V；不改变该初始编码公式。

静态字段由 dataset packet 的 `baseline_ids` 提供，main 显式传给模型，不能从值推断。
静态背景只保留最早可用行，跳过状态递推、接收方动态图更新和滞后统计；其编码时间特征
置零，作为无衰减背景源。已有 record adapter 的未来 baseline 副本不重复计入记忆。

输入各列为 `[B,L]`，输出 `[B,L,1]`；只有 role=3 且有效的未来 Y 行进入损失。
role 0/1/2/3 分别表示历史 X、历史 Y、已知未来 X、未来 Y 查询。

## 两路提取：衰减记忆与 MPGNN

每个变量独立维护状态，记忆参数在变量和角色之间共享：

`s_minus = exp(-softplus(rate)*(t_current-t_previous)) * s_previous`

`s = GRUCell(mean(current_h0 + current_type), s_minus)`。

同变量同时间观测作为一个集合更新，随后每行保留自己的 h0 残差，避免依赖原始行排列。
这是 GRU-D 启发的逐变量记忆，不复制原始缺失值插补机制。

路内全连接候选边通过角色与时间限定。每层使用：

`message_ji = silu(Ws*h_j + Wr*h_i + E_same_or_cross_variable) * decay(Δt)`。

节点类型先进入源/目标表示；同变量/跨变量有独立正衰减率；静态源不衰减。
对合法邻居按数量取均值，再用 GRUCell 更新接收节点。没有 QK、邻居 softmax 或 attention。
两个角色图独立运行，不存在路内 Y→X 或 X→Y 的隐含路径。

## 神经关系矩阵：DCF 配对思想 + 深度网络

v2 完全替换 v1 的高斯软分组/加权 Pearson 模块。输入仍使用标准化的历史原始动态
X/Y 观测，避免 MPGNN 跨变量混合后的表示使变量对含义模糊。对每个变量对和合法观测对：

`u_pq = phi([x_p || y_q || P_delta(t_y-t_x) || E_x || E_y])`，仅保留 `t_x<=t_y`。

`P_delta` 为标准固定正余弦，phi 为共享两层 MLP + SiLU。按历史 Y 时间排序，累积
神经特征和合法配对数量。每个时刻取历史前缀均值，拼接 `log1p(pair_count)` 输入
共享矩阵头，再经逐头 sigmoid 得到变量对关系强度。

```text
历史原始 X/Y 的内容、真实时间、变量身份
                      |
合法观测对 -> [x,y,P_delta(Δt),E_x,E_y]
                      |
               共享观测对 MLP
                      |
               每变量对前缀均值
                      |
                 矩阵头 + sigmoid
                      |
              A[样本,头,Y变量,X变量]
                      |
内生/外生节点变量身份 -> 查表 A[h,c_i,c_j]
                      |
内容分数 S -> softmax(S + log A) -> 一次聚合 V
```

**矩阵行是 Y，列是 X。** 历史接收节点使用 A(t_i)，未来查询使用完整历史矩阵 A(T0)。
同一前缀下，同一变量对的所有源节点使用相同元素，不再按融合边年龄乘高斯核。
这是一张使用 Δt 学习出的变量级关系矩阵，不能声称它还显式输出最佳滞后或完整影响曲线。
未来融合边的 Δt 仅用于时间合法性；路内衰减机制保持不变。

模块 `model.relation` 提供：
- `build(values,times,ids,roles,static,variable_embeddings)`：一条样本的前缀表。
- `matrix(tables,cutoffs,x_ids,y_ids)`：正值 A 和支持 mask，均为
  `[cutoff数,heads,Y变量数,X变量数]`。变量轴顺序由传入 IDs 指定。
- `log_matrix(...)`：同形状的 log A，直接用于 attention。batch 由模型逐样本处理；
  同一预测起点的结果组合即 `[B,H,V_Y,V_X]`。

没有合法历史配对时使用中性 A=1，支持 mask=False；不能把未知关系当作负关系删边。
静态背景不参与时间配对，使用中性先验。零 K/V 槽与无合法真实源时保持输入的逻辑不变。
矩阵没有 Top-K、相关阈值、lag bins/max、中心或带宽参数，也不加入辅助损失；共享隐藏
宽度复用 hid_dim，矩阵头数复用 attention heads。学习目标仍为既有预测 MSE。

这是受 DCF 时间差配对思想启发的研究模块，不计算 DCF/Pearson，也不假设关系随 Δt
单调变化。v1 checkpoint 参数结构与 v2 不兼容，必须新开训练目录，不能复用旧 checkpoint。

## 时间因果、损失与复杂度

- 观测编码器不含未来 Y 查询；标签先清零再做任何值运算。
- 所有消息、融合与查询读取满足 `source_time <= receiver/query_time`。
- 已知未来 X 只能更新其时刻之后的 X 状态、影响其时刻及之后的查询。
- 未来 X 从不进入历史关系估计。路内 X 无任何来自 Y 的消息。
- 查询之间无消息；改动一个目标的标签或添加另一个查询不影响其余预测。
- FullExo 是数据协议声明的未来 X 已知/oracle 条件，不能直接解释为真实部署可用。
- 保留现有划分、缩放、零值规则。record 用既有变量宏平均 MSE（既有 seen-fit 缩放）；
  processed 用既有点级训练 MSE、DAG train-standardized 评价和 checkpoint 选择。
  不同时修改这些实验协议，无 RevIN 或额外损失。

时间记忆按事件时间顺序更新，GPU 上仍含逐变量/时间循环。路内消息和神经配对含两两观测
计算，receiver checkpoint/chunk 降低峰值激活但不改变最坏二次计算量。神经配对特征复用前缀，
同一变量对的先验由矩阵查表广播；仍应先小 batch 验证真实 GPU 吞吐，再放大实验。
不能把小样本 CPU 训练结果当作完整数据性能或显存结论。

## 验证

```bash
python -m pytest -q tests/test_decay_mpgnn.py
```

测试覆盖神经矩阵与直接观测对均值公式、Δt/内容梯度、非对称矩阵行列查表、路由归一化与零槽、SDPA/reference 和 checkpoint 梯度、
跨角色隔离、X 路跨变量路径、时间前缀、未来 X、标签与 padding 防泄漏、排列/同时间集合、
静态副本、FullExo/HistExo/NoExo，以及四个 record 数据集的合成小样本完整 CLI 训练导出。
未运行完整真实数据或 CUDA 性能实验；配对特征在 X/Y 两个轴上均分块，避免持久存储完整事件对隐藏张量。

参考：
- GRU-D：https://pmc.ncbi.nlm.nih.gov/articles/PMC5904216/
- MPNN：https://proceedings.mlr.press/v70/gilmer17a.html
- DCF：https://adsabs.harvard.edu/pdf/1988ApJ...333..646E

### v2 验证记录

2026-12-08：同一 CPU 环境下，`tests/test_decay_mpgnn.py`、`tests/test_exen.py`、
`tests/test_exen_graph_transformer.py`、`tests/test_joint_graph_transformer.py` 共124项通过，
其中新模型20项。验证了独立公式、真实 Δt/观测内容梯度、矩阵行列查表、同一前缀共享矩阵、
前缀防泄漏、SDPA/reference 梯度及 record/processed 合成小样本完整训练与导出。
命令入口 dry-run 和 diff 空白检查通过；未进行完整真实数据或 CUDA 训练。

### v1 验证记录（历史版本）

2026-12-08：Python 3.12.4、PyTorch 2.15.0、CPU。新模型及 ExEn / ExEnGraphTransformer / JointGraphTransformer 匹配回归共121项通过；追加 processed DAG 完整训练/评价导出测试1项通过，合计122项。新模型独立测试共18项。四个 record 训练均使用合成小样本、一轮训练；未执行完整真实数据或 CUDA 性能实验。shell 语法、单次 dry-run、17份配置及 diff 空白检查通过。
## 执行性能优化与主目录运行

本轮优化保持 v2 神经关系矩阵、时间前缀、静态变量、损失和参数名称/形状：

- 每个样本内，独立变量的 GRU 状态按时间步批量执行；同变量同时间观测仍先取均值。
  输出一次聚合写回，避免每个观测复制整张节点张量。递推仍有时间依赖。
- MPGNN 的源/接收投影和衰减率移出分块循环；按物理时间裁剪当前块不可能读取的来源。
- 神经关系特征按观测块计算，再按变量对聚合成原有因果前缀表。
- 变量矩阵批量评估；同一次 routed attention 中重复的查询时间复用矩阵。
- SDPA 使用四维 `[1, heads, query, head_dim]` 输入。实际融合内核取决于 CUDA、
  PyTorch、GPU、精度和 additive mask，不能仅凭 `attention_backend=sdpa` 判断。

浮点求和/矩阵乘法顺序会改变，不承诺逐位相同；state_dict 仍兼容旧 v2 checkpoint。
参数相关值只在当前 forward 内复用，不跨优化步骤缓存。少量时间/变量元数据传回 CPU
生成调度，替代内层循环频繁的 GPU 标量读取；观测值与可学习计算保持在原设备。

CPU 合成基准（PyTorch 2.15.0、单线程、B=1、336输入节点+48查询、D=32/H=4）：
对照 `3e5c37d`，相同输入/权重，训练模式、checkpoint 开启，2次预热、5次计时；
forward + masked MSE + backward 中位数 **193.53ms → 64.90ms，约2.98倍**。
不含加载、optimizer、验证；不是实际 Activity 数据或 GPU 吞吐，不能直接换算 epoch。
确定性 eval 下最大预测误差8.94e-8，最大参数梯度误差9.54e-7。
原始结果：`reports/decay_mpgnn_cpu_optimization.json`。

在已有训练环境中使用主目录及远程名 `strgcn-base`：

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only strgcn-base master

TPATCH_DATA_ROOT=/home/ybhuo/hq/STRGCN/data/tpatch-data \
INPUT_MODE=FullExo BATCH_SIZE=32 PROFILE_STEPS=5 \
bash scripts/run_decay_mpgnn.sh activity --device cuda:2
```

默认30 epochs、seed3407、chunk64、checkpoint开启，结果使用新的时间戳目录。
`PROFILE_STEPS=5` 在该次运行的前5个训练batch输出同步计时 `BATCH_TIMING`；
首批含预热开销，后续 epoch 计时更接近正常吞吐。
全部四个 record 数据集可把 `activity` 换成 `records`；有无外生对照设置 `INPUT_MODE=compare`。
`CHECKPOINT_MESSAGES=0` 可关闭重算，但增加显存，建议先保留默认。

独立测相同输入下的前后向加速（先B=1，再按显存增加）：

```bash
python scripts/benchmark_decay_mpgnn.py --device cuda:2 --batch-size 1 \
  --output /tmp/decay_mpgnn_cuda_benchmark.json
python -m pytest -q tests/test_decay_mpgnn.py tests/test_decay_mpgnn_optimization.py
```

benchmark 使用 `git show 3e5c37d:...` 在内存加载旧算子，不切换目录、不执行 checkout，
不读取或改写 data、历史结果。比较预测/参数梯度后再计时。checkpoint与NoExo等
选项含义见上方原模型说明。

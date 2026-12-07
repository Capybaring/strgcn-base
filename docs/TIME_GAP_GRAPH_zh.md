# 两阶段时间间隔图注意力

入口：`scripts/run_time_gap_graph.sh`。保留旧入口、数据处理、划分、预测端观测级查询、
未来 Y 损失及宏平均指标。默认只运行 FullExo 的 activity、mimic、physionet、ushcn，
batch=32、seed=3407、30 epochs、RevIN 关闭，不含 DIST。

## 节点与变量身份

输入节点仅包含历史 Y、历史 X 和声明已知的未来 X。节点初始化为：

\[
h_i^0=W_x[x_i\Vert P(t_i)]+b_x+E_{c_i},
\quad P(t)_{2k}=\sin(t/10000^{2k/d}),\quad
P(t)_{2k+1}=\cos(t/10000^{2k/d}).
\]

时间输入为数据集提供的连续时间（可能已按原数据协议归一化），不换成观测序号，
频率固定，无额外可学习时间编码参数。预测查询同样用固定正余弦编码加共享变量嵌入。
输入值与时间的拼接后投影及变量嵌入是两步；角色不另加嵌入，只用于掩码。

STraTS（TKDD 2022，§3.2.1）将变量 lookup embedding 与数值、时间编码相加：
https://doi.org/10.1145/3516367
原文：https://vtechworks.lib.vt.edu/server/api/core/bitstreams/6402ac9a-b95a-4b0d-a34c-67a04041c58f/content
Spacetimeformer 同样提供独立变量嵌入，且将数值与时间特征拼接后投影：
https://arxiv.org/abs/2109.12218
https://spacetimeformer.readthedocs.io/en/main/_modules/spacetimeformer/spacetimeformer_model/nn/embed.html
本版本是参考这些身份表示做法，新的分阶段边与间隔 MLP 并非这些论文的复现。

## 两层边与打分

令角色 r 为 X 或 Y，历史/未来已知 X 都属于 X。第一层：
\[
\mathcal N_1(i)=\{j:r_j=r_i,\ t_j\le t_i\}.
\]
同角色内可跨变量，包含同变量及自身。不同时间只允许早到晚，同时间允许双向，
不把“同角色”误作“同一个变量”。第二层：
\[
\mathcal N_2(i)=\{j:r_j=X,\ t_j\le t_i\},\quad r_i=Y.
\]
第二层 X 完全保持第一层结果；无合法 X 邻居的 Y 也保持第一层结果（不额外应用 FFN）。
两个图层都不允许 Y 更新 X，无隐藏反向路径。

每层、每头使用同一形式，参数在层间独立：
\[
a_i=\operatorname{LN}(h_i),\quad \Delta_{ij}=t_i-t_j,
\quad e_{ij}^r=w_r^\top\operatorname{SiLU}
 \left(B_r[a_i\Vert a_j\Vert\Delta_{ij}]+b_r\right),
\]
\[
\alpha_{ij}^r=\operatorname{softmax}_{j\in\mathcal N(i)}e_{ij}^r,
\quad m_i=W_O\operatorname{Concat}_r\sum_j\alpha_{ij}^rW_V^ra_j.
\]
后接 attention residual 和 pre-LN FFN residual。没有 R、S、Top-K、密度或变量池化。
这里是拼接边特征的 GAT 打分，替代原来的纯缩放点积，不额外保留点积项。
时间间隔是每条边的特征，不能为单个节点设置唯一的邻接时间间隔。
边间隔表达节点间时间距离，不等于独立定义的采样密度估计，也不保证自动提升精度。

实现把拼接 MLP 的第一仿射层严格拆为接收项、发送项、间隔项之和，再施加 SiLU，
数学上仍为上述拼接。按角色分组、按接收节点分块并使用 checkpoint，
避免持久存储完整 N×N×2D 拼接张量，但计算仍可能为二次复杂度，不能直接使用
旧纯点积的 Flash/SDPA 内核；速度需在实际 GPU 数据上评估。

## 预测范围与命令

预测端仍为观测级交叉注意力（独立的第三个 attention block），读取所有最终观测表示，
包括晚于某个目标时刻的已知未来 X。两层指图编码器层数，不包含此预测块。
因此图编码器节点满足时间前缀约束，但不能宣称整个预测函数严格不依赖目标之后的已知 X。
未来 Y 数值从不作为输入。若需修改预测端的可见范围，应单独设计消融。

```bash
TPATCH_DATA_ROOT="/实际已成功使用的数据根目录" \
INPUT_MODE=FullExo BATCH_SIZE=32 \
bash scripts/run_time_gap_graph.sh records --device cuda:2
```

可设置 `EDGE_CHUNK=32` 降低峰值显存、`EDGE_DIM=8` 控制每头边 MLP 隐藏维度。
固定两个图层；`INPUT_MODE=NoExo` 为只用历史 Y，第二层恒等映射；
`INPUT_MODE=compare` 先跑所有 FullExo，再跑所有 NoExo。
`DRY_RUN=1` 仅生成配置；结果默认独立保存于 `results/time_gap_graph_<模式>/<时间戳>_<PID>/`。
单独 worktree 中使用，不在正在训练的目录 pull 或 checkout。

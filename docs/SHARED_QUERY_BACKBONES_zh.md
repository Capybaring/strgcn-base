# 四个 backbone，共用查询解码器与预测头

这组实验只统一预测阶段：历史 Y 查询 attention → 可用 X 查询 attention → `Linear(D,D) → SiLU → Linear(D,1)`。三个基线不加三路 MPGNN；三路变量/节点门控 MPGNN 保留在 TemporalTripleMPGNN 的 backbone 内。两次查询直接调用当前模型同一份 `CausalGraphAttention`，保留时间掩码、零值虚拟来源、残差和 FFN，不使用结构参考。

| 对照名称 | backbone 保留内容 | 到共用查询层的适配 |
| --- | --- | --- |
| `tpatchgnn` | 原 TTCN、patch Transformer、自适应图、时间聚合 | 原预测 MLP 之前的特征与变量嵌入拼接，经线性映射到 D |
| `hipatch` | 原 patch 内/间分层图与时间编码 | 同上 |
| `mtan` | 原变分编码器、潜变量 GRU 和时间 attention 特征映射 | 去掉原 `z0_to_obs`，时间特征与变量嵌入拼接后映射到 D |
| `temporal_triple` | 变量内时间 attention、三路变量/节点门控分层均值 MPGNN | 原有 Y 与 X 记忆，不新增适配层 |

必要的维度适配层计入各自 backbone 的参数量；不同 backbone 的特征粒度、内部交互、patch 参数和总参数量仍不同。这是受控 backbone 对照，不应标成原论文完整模型的结果。

## 一致的数据与训练设置

所有模型读取同一份原始不规则节点，未来 Y 仅使用真实观测标签。当前入口不读取规则插值网格或 aligned 插值 X，既不插补输入，也不插值预测值。X 缺失点保持缺失。FullExo 提供历史 Y、历史 X 和已知未来 X，静态变量处理及变量角色沿用现有协议。

| 数据集 | 历史→未来 | 划分与输入文件 |
| --- | --- | --- |
| PhysioNet | 24小时→24小时 | 原患者记录，split_seed=42 |
| MIMIC | **24小时→24小时** | 原患者记录，split_seed=42；不能拿12→36的旧插值文件代替 |
| DIST | 600秒→150秒 | 10块中选择0、2、4、5、7、9，块内60%/20%/20% |
| GHL | 60秒→15秒 | 已随机丢弃的 NPZ，10块，块内60%/20%/20% |

医疗保留现有 seen-record（训练+验证记录）MinMax；工业只用训练集 MinMax。预测损失统一为逐变量 masked MSE；优化设置统一为Adam(lr=0.003, weight_decay=0)、StepLR(step_size=10, gamma=0.5)、batch=32、最大50轮、验证MSE早停patience=5、关闭autocast，并开启严格可复现。共用解码器宽度D=32、4头、dropout=0.1；同一seed的变量/类型嵌入、两次attention和预测MLP使用相同初始权重。初始化使用独立CPU随机流，不扰动backbone随机流。

**mTAN 保留原生 KL 正则**，系数读取原模型配置，当前四数据集均为0.001。总损失为 `forecast_MSE + 0.001 * KL(q||N(0,I))`；KL沿潜变量维求和，再对batch与参考时间点求均值，与原 `MTANCore` 一致，不停止梯度。训练继续使用原重参数化采样，评估使用后验均值；验证/测试仍只报告预测MSE/MAE。其它backbone不加KL。这里统一的是预测损失、解码器和优化设置，保留backbone自身训练机制，总损失不宣称完全一致。原 mTAN 完整模型入口及其 KL 设置不变。原生网络内部的 dropout、头数等仍由各自 backbone 配置决定。Hi-Patch 在这组入口中用等价的原生 PyTorch 求和归约，避免可选 torch_scatter/PyG 外部 CUDA 归约绕过严格确定性设置；旧入口的默认归约方式不变。

## 时间约束的边界

按本次实验约定，允许原生 backbone 对全部已提供历史和已知未来 X 进行交互，一批只编码一次。共用查询层的直接读边严格检查 `source_time <= query_time`，查询 Y 只读取历史 Y，未来 Y 真值始终不进入编码器。

**这不是整个网络的前缀因果保证**：较晚 X 仍可能通过原生 backbone 改变较早记忆。查询的时间掩码只约束直接读边，不消除这些间接路径。manifest 与各次 metrics 都明确记录这个实验边界；不会将其称为完整无泄漏协议。

## 服务器运行

先将原始数据放在：

```text
/home/ybhuo/hq/STRGCN/data/tpatch-data/mimic/processed/mimic.pt
/home/ybhuo/hq/STRGCN/data/tpatch-data/physionet/processed/set-{a,b,c}_0.0.pt
/home/ybhuo/hq/STRGCN/data/processed/DIST.npz
/home/ybhuo/hq/STRGCN/data/processed/GHL_random_drop.npz
```

DIST 可以使用保留原时间轴的六块 NPZ，也可以使用原完整 NPZ，入口显式选择同样六块。GHL 应使用此前已固定随机种子丢弃的文件，不是覆盖率100%的原文件；入口不会再次随机丢弃。文件名不同可用参数指定路径。

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only origin master
python -u scripts/run_shared_query_backbones.py \
  --data-root /home/ybhuo/hq/STRGCN/data/tpatch-data \
  --dist-data /home/ybhuo/hq/STRGCN/data/processed/DIST.npz \
  --ghl-data /home/ybhuo/hq/STRGCN/data/processed/GHL_random_drop.npz \
  --device cuda:1 --batch-size 32 --epochs 50 \
  --seeds 2024 2025 2026 2027 2028
```

默认四个 backbone × 四数据集 × 五个seed × FullExo，共80次顺序训练。包含自己的模型重跑，以保证共用头初始化和实验协议一致。若只跑三个基线，在命令后增加 `--models tpatchgnn hipatch mtan`，共60次。旧结果不能直接当作本组受控实验的对应项。

加 `--plan-only` 只生成配置。`--max-samples-per-split 1 --small-model --epochs 1` 仅用于功能检查，不能作为正式实验。

当前 manifest 的协议标识为 `shared_query_backbones_v2_native_kl`，配置、metrics与汇总均记录实际KL系数；与此前取消KL的结果分开保存，不混合求平均。运行命令保持不变。

输出在 `results/shared_query_backbones/<时间戳_PID>/seed_<seed>/<dataset>/<model>/`。每次保留配置、日志、最佳权重、原始查询位置的预测与标签、metrics及严格复现指纹。根目录提供 runs 与 JSON/CSV 汇总；缺 seed 的组合 `complete=false`，均值留空。单次OOM会标记失败并继续；普通错误仍停止队列。OOM不计入成功结果，缺seed的组合保持不完整。详见[OOM处理](OOM_CONTINUATION_zh.md)。

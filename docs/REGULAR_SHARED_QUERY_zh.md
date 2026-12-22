# 三个规则 backbone：统一查询解码器与预测头

新入口 `scripts/run_regular_shared_query.py` 只运行 DAG、CrossLinear、XLinears，不运行 TemporalTripleMPGNN。默认四数据集、seed=2024–2028、仅FullExo，共60次顺序训练；最大50轮，batch=32，早停patience=5，严格可复现。

## 统一的部分

与不规则共享头实验使用同一份 `CausalGraphAttention`：先查询历史Y，再查询时间可见X，最后 `Linear(D,D) → SiLU → Linear(D,1)`。D=32、4头、dropout=0.1；同seed的变量/类型嵌入、两次attention和预测MLP初始权重相同。没有结构参考，不加三路MPGNN，不再附加原先外接的未来X融合MLP。

主预测损失是相同的逐变量masked MSE，标签仅为原始真实未来Y观测。查询直接使用真实目标时间戳，**不再先预测规则Y网格，也不对预测Y插值**。直接查询边要求 `source_time <= query_time`；按当前实验约定，允许backbone内部混合已提供的未来X，不能将查询掩码理解为整个网络的前缀因果保证。

优化设置沿用当前统一入口：Adam(lr=0.003, weight_decay=0)、StepLR(10,0.5)、以验证MSE早停、不开autocast。医疗保留训练+验证seen-record MinMax，工业仅用训练集MinMax。

## backbone 与原生损失

| 模型 | 接到统一查询前的特征 | 保留的原生辅助损失 |
| --- | --- | --- |
| DAG | TC内生patch特征与逐目标CC外生特征；X记忆取原生TC/CC特征 | 原 `beta * (TC L1 + CC历史重建L1)`，beta=0.1 |
| CrossLinear | 原预测head前的相关性/patch特征 | 无 |
| XLinears | 原预测head前的时间、变量门控特征 | 无 |

DAG只移除用于最终未来Y输出的TC `x_head`、CC `future_projection`；它们被无参数特征接口替代。TC `exog_head` 和CC `history_projection` 保留，继续原计算及梯度。辅助目标依然使用原生的已知未来X规则轨迹与历史Y规则输入；不使用未来Y真值作为输入或辅助目标。

CrossLinear、XLinear继续每个Y一个原生MS core及其原有通道顺序。X历史/未来轨迹通过这些core的原生嵌入层编码，再在目标core间等权平均，作为共享X记忆；未来轨迹仅为适配原生固定输入宽度而线性重采样，保留端点。原生样本内归一化保留，均值/标准差同时送入记忆适配层，最终查询输出按目标历史统计还原尺度。CrossLinear原来的零方差目标行为也保留：标准差为0时输出还原为历史均值。

原生特征、变量身份、时间编码和历史均值/标准差，经线性适配到共同D维。X记忆同时保留来源时刻对应的规则网格值，以免固定长度轨迹嵌入压掉未来X的中间点；该值只由历史/未来X输入网格采样，不绕过规则输入去读取原始值，也不是预测Y插值。适配层和必要的输出尺度还原属于backbone接口；不同模型仍有不同特征粒度和参数量。这组结果是“规则输入适配 + 原生backbone + 统一预测头”的对照，不能作为原论文完整模型结果替代。

## 输入线性插值与缓存

从与当前不规则对照相同的原始文件和任务划分重新生成规则输入，不直接套用此前MIMIC 12→36的冻结插值数据。

- 只在**训练集**统计全部动态变量的历史观测次数，排除静态变量及无观测的“样本—变量”组合。均值四舍五入，最低2点，作为历史规则输入长度；验证与测试共用这个长度。
- 历史间隔为 `history_duration / seq_len`，网格覆盖 `[0,history_duration)`；未来X沿用同间隔。长度和实际间隔写入metrics的 `protocol.regular_grid`。
- 历史Y/X插值仅使用历史观测；未来X仅使用历史及已声明已知的未来X。区间内线性插值，首尾常数延拓，重复时间取均值，单点延拓，无观测变量填0。
- 训练开始前完成三个split的规则输入缓存。缓存按数据、划分、归一化与网格设置生成内容指纹，三个模型和五个seed共享，后续运行直接加载；不在每轮重新插值。真实Y标签和查询时间保持原样。

## 数据与运行命令

| 数据集 | 历史→未来 | 划分 |
| --- | --- | --- |
| PhysioNet | 24小时→24小时 | split_seed=42，患者记录划分 |
| MIMIC | 24小时→24小时 | split_seed=42，患者记录划分 |
| DIST | 600秒→150秒 | 10块选0、2、4、5、7、9，块内60%/20%/20% |
| GHL | 60秒→15秒 | 随机丢弃版本，10块，块内60%/20%/20% |

GHL使用已提供的 `/home/ybhuo/hq/STRGCN/data/prepared_linear/GHL_random_drop.npz`，文件本身是原始time/values/mask格式，目录名不影响读取；不再次随机丢弃。

```bash
cd /home/ybhuo/hq/STRGCN
git pull --ff-only origin master

python -u scripts/run_regular_shared_query.py \
  --data-root /home/ybhuo/hq/STRGCN/data/tpatch-data \
  --dist-data /home/ybhuo/hq/STRGCN/data/processed/DIST.npz \
  --ghl-data /home/ybhuo/hq/STRGCN/data/prepared_linear/GHL_random_drop.npz \
  --models DAG CrossLinear XLinears \
  --device cuda:1 --batch-size 32 --epochs 50 \
  --seeds 2024 2025 2026 2027 2028
```

加 `--plan-only` 只生成60份配置。需要显式输入长度时可加 `--seq-len N`；默认使用上面的训练集统计，不读取验证/测试密度。`--grid-cache-dir` 可改变缓存位置。`--small-model --max-samples-per-split 1 --epochs 1` 仅用于功能检查。

输出独立写入 `results/shared_query_regular/<时间戳_PID>/`，原生辅助损失、网格统计、真实预测位置与严格复现指纹均记录在每次metrics中。缺seed的组合不计算正式均值。原 `run_regular_baselines.py`、`run_prepared_linear.py`、旧三规则模型和不规则共享头入口保留。

单项OOM会写失败记录并继续后续实验，普通错误保留原失败策略；原命令无需加参数。详见[OOM处理与队列退出码](OOM_CONTINUATION_zh.md)。

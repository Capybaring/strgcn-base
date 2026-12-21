# 已撤销查询结构参考

当前恢复为变量门控版本：三路 MPGNN 保留变量门控、状态—时间节点门控，以及变量内均值、变量间均值；两次查询均使用原始多头节点 attention，先读历史 Y，再读时间可见的 X。外生查询不再加入 `log(2*g_uv)`，也不共享融合层的门控参数。

正式入口：

```bash
bash scripts/run_mimic_24h24h_hierarchical_mean.sh --device cuda:0 --batch-size 32 --epochs 50
```

默认五个 seed（2024–2028）、FullExo 和 NoExo，共10次训练。严格可复现默认开启，数据、损失和三路 MPGNN 不变。旧 `relation_attention`、`hierarchical_query` 脚本均转到该版本；旧参数 `--query-aggregation relation_attention` 与旧 YAML 会明确报错，请删除或改成 `node_attention`，避免误用。

参见[变量门控版本](MIMIC_24H24H_HIERARCHICAL_MEAN_zh.md)和[严格可复现说明](STRICT_REPRODUCIBILITY_zh.md)。

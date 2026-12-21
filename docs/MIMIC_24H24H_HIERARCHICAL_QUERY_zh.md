# 已撤销分层均值查询

两次查询已经恢复为原attention；仅外生查询复用X→Y融合的变量关系，不再复用Y-Y关系。

请参阅[当前版本的公式与运行说明](MIMIC_24H24H_RELATION_ATTENTION_zh.md)。原hierarchical_query脚本已转到此版本，结果目录也会明确标识relation_attention。

正式入口为 `scripts/run_mimic_24h24h_relation_attention.sh`。旧配置中的 `query_aggregation: hierarchical_mean` 应替换为 `relation_attention`；原节点attention对照使用 `node_attention`。

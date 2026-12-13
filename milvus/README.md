# packages/milvus

Xu 语言原生 Milvus 向量数据库客户端与双模连接池驱动，兼容 Milvus v2 RESTful API（`/v2/vectordb/*`）与 HTTP/HTTPS Keep-Alive 长连接复用。

## 特性

- **集合生命周期与向量边界校验**：支持 `create_collection`（`COSINE`、`L2`、`IP`，限制维度 `1..MAX_VECTOR_DIM (65536)`）、`drop_collection` 与 `list_collections`；
- **向量实体增删改与有限浮点门禁**：支持 `insert`、`upsert`（单批上限 `MAX_BATCH_ENTITIES = 10000`、请求体上限 `MAX_REQUEST_BODY_BYTES = 16 MiB`，逐元素校验有限浮点并拦截 `NaN`/`Inf` 与非数字注入）及按条件过滤删除 `delete_by_filter`；
- **近邻搜索、混合检索与标量过滤查询**：支持 `search`、`search_filtered`、`hybrid_search`（校验子查询与重排参数为合法 JSON 对象）与 `query`（基于 `json.ArenaDoc` 零树解析）；
- **双模连接池、`MilvusClient.is_closed()` 关闭防重拨门闩、借出探活与退避重试**：`MilvusClient` 与 `MilvusPool` 同时支持 `http://` 明文套接字与 `https://` mTLS 会话，统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`set_idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 快速使用

```xu
milvus #github.com/xulang-org/packages/milvus

$p := milvus.open_pool_auth("http://127.0.0.1:19530", "root:Milvus", 8)
p.set_idle_ttl_ns(30000000000)
p.set_ping_on_borrow(true)
p.set_max_retries(2)

p.create_collection(milvus.CollectionConfig{
    name: "test_articles",
    dimension: 4,
    metric_type: "COSINE"
}) >>>

p.insert("test_articles", [
    milvus.VectorEntity{id: 1, vector: ["0.1", "0.2", "0.3", "0.4"], text: "AI Architecture"},
    milvus.VectorEntity{id: 2, vector: ["0.9", "0.8", "0.7", "0.6"], text: "Database Systems"}
]) >>>

res := p.search("test_articles", ["0.1", "0.2", "0.3", "0.4"], 2) >>>
p.close()
```

## 连接池生命周期、借出探活与超时退避重试

- **构造与并发共享**：支持 `pool`、`open_pool`、`new_pool`、`open_pool_auth` 与 `new_pool_auth`；`p.dup()` 复制客户端配置并共享底层连接池、空闲 TTL、探活、超时重试与关闭状态。
- **借出探活与超时退避重试**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出明文或 TLS 空闲连接时发送 `HEAD /healthz` 无副作用探活，支持 `probe_http()` 与 `ping()`）、陈旧明文空闲连接单次自动重拨，以及 `set_timeout_ns` / `timeout_ns` 和 `set_max_retries` / `max_retries`（对传输异常、HTTP `429` 与 `5xx` 指数退避重试）。
- **空闲 TTL 驱逐**：默认按 `transport.DEFAULT_IDLE_TTL_NS` 维护空闲存活窗口，可通过 `set_idle_ttl_ns(ttl_ns)` 动态调整，借出时惰性淘汰过期连接，或调用 `evict_expired()` 主动批量清理明文与 TLS 过期空闲连接（所有套接字关闭均在锁外执行）。
- **关闭防重拨一致性**：`close()` 幂等释放明文与 TLS 空闲连接；`is_closed()` 为 `true` 后，明文与 `https://` 业务方法统一立即返回 `milvus: pool is closed` 错误，绝不会在关闭后静默重建 TLS 连接池；在途借出连接在归还时自动释放。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验证书链与主机名（SNI，可通过 `set_tls_server_name` 覆盖），可通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义根证书与客户端双向 mTLS 证书，TLS 会话通过 `transport.PoolCache` 持久池化复用。

## `v1.52.0` 明文墙钟总截止时间、连接池超时透传与写入状态码严格解析

- **明文与加密统一单调墙钟往返及防重放**：拆分 `pool_ops.xu`，明文 `raw_request_on_fd` 与 `probe_head_at` 统一接入 `transport.roundtrip_fd_limit_timeout`（Darwin `SO_NOSIGPIPE`、16 MiB 响应上限、`gzip`/`zstd` 有界解压与残留字节检查），HTTPS 切换至 `request_with_limit` 并以 `milvus_should_retry_resp` 门控退避重试；
- **严格 `code == 0` JSON 解析替代子串判断**：修复 `insert` 与 `upsert` 通过 `"insertCount"` / `"upsertCount"` 子串判断导致业务报错被误判为成功的问题，补齐 `has_collection`、`list_partitions`、`describe_collection`、`get_by_ids`、`query` 与 `hybrid_search` 的 JSON 对象完整性与负分页拦截；
- **`MilvusPool` 全方法超时同步与半开闪断防重放**：全部池方法统一通过 `client_copy` 透传 `set_timeout_ns`，补齐借用前维度/实体参数校验、幂等操作半开闪断单次重拨与 `insert` 仅写前断连重拨（写后读 EOF 绝不重放）。

## `v1.56.0` 向量实体出站有界 LZ4 压缩批量插入与更新

- 新增独立 `milvus/compress.xu`，明文与 HTTPS 请求头升级 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_entities_payload`。
- 为 `MilvusClient` 与 `MilvusPool` 新增 `insert_compressed`、`insert_lz4`、`upsert_compressed` 与 `upsert_lz4`，借连接前校验集合名与有限向量维度，严格区分非幂等 `insert_lz4`（仅写前断连重拨）与幂等 `upsert_lz4`（陈旧连接单次故障切换）。

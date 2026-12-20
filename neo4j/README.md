# Neo4j Native Driver for Xu

Xu 语言官方原生 Neo4j 图数据库客户端与双模连接池驱动，基于 HTTP/HTTPS Cypher Transactional API 实现。

## 特性

- **参数化 Cypher、路径段防穿越与结构化结果**：支持 `execute`、`execute_params`、结构化 `query`（返回列名与二维行数据 `CypherResult`）以及 `O(N)` 线性构建的批量语句 `execute_batch`（内置 `MAX_REQUEST_BODY_BYTES = 16 MiB`、数据库名与 `tx_id` 路径段防穿越校验、非空 Cypher 语句门禁及参数 JSON 对象完整错误传播）。
- **显式多语句事务**：支持 `begin_tx()` 开启交互式 HTTP 事务（`Transaction.execute`、`commit`、`rollback`）。
- **双模无锁连接池、`Neo4jClient.is_closed()` 关闭防重拨门闩、借出探活与退避重试**：`Neo4jClient` 与 `neo4j.Pool`（`open_pool` / `new_pool`）同时支持 `http://` 与 `https://` Keep-Alive 长连接，统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 快速使用

```xu
neo4j #github.com/xulang-org/packages/neo4j

fn main() {
    $p := neo4j.open_pool("http://127.0.0.1:7474", "neo4j", "secret123", "neo4j", 5)
    p.set_idle_ttl_ns(30000000000)
    p.set_ping_on_borrow(true)
    p.set_max_retries(2)

    res := p.query("MATCH (p:Person {name: $name}) RETURN p.name", "{\"name\":\"Alice\"}") >>> (err) {
        println("Cypher error: " + err.msg())
        p.close()
        <<
    }
    println("Rows: " + str(res.rows.len))
    p.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **借出探活与陈旧连接恢复**：开启 `set_ping_on_borrow(true)` 后，借出明文或 TLS 空闲连接时自动发送 `HEAD /` 探活（支持 `probe_http()` 与 `ping()`）；对端已断开的陈旧明文连接自动单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 支持传输故障及 HTTP `429`/`5xx` 指数退避重试。
- **空闲 TTL 驱逐**：通过 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 对明文套接字与 `transport.PoolCache` TLS 会话统一执行惰性与主动超时驱逐，所有底层 `conn_close` 严格在通道锁外执行。
- **关闭一致性**：`close()` 幂等关闭明文与 TLS 空闲连接；当 `is_closed()` 为 `true` 时，包括 `https://` 查询与 `begin_tx()` 在内的所有业务调用均立即返回 `neo4j: pool is closed`，绝不在关闭后重建 TLS 连接池。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验证书链与 SNI（可通过 `set_tls_server_name` 覆盖），并可通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义 CA 与客户端双向 mTLS 证书，TLS 会话通过 `transport.PoolCache` 安全复用。

## `v1.52.0` 明文墙钟总截止时间、Cypher 错误保活回收与事务状态机加固

- **明文与加密统一单调墙钟截止时间**：明文 `raw_request_on_fd` 与 `probe_head_at` 全面切换至 `transport.roundtrip_fd_limit_timeout`（Darwin `SO_NOSIGPIPE`、16 MiB 响应上限、`gzip`/`zstd` 有界解压与残留字节检查），HTTPS 切换至 `request_with_limit` 并以 `neo4j_should_retry_resp` 阻止非瞬态错误触发重放；
- **全方法半开闪断重拨与 Cypher 业务错误保活回收**：`Pool` 全方法实现借用前数据库名/非空语句/参数 JSON 预校验与半开闪断单次重拨；当服务端返回 HTTP `200` 且内含 Cypher `"errors"` 时无损回收健康 Keep-Alive 连接，而收到空体或损坏 JSON 时显式报错并驱逐受损套接字；
- **`Transaction` 严格状态机与防重放**：新增 `Transaction.is_closed()`，在有状态事务的 `begin_tx`/`execute`/`commit`/`rollback` 中禁用自动重放以防重复写入；当事务内语句触发服务端自动回滚（Cypher `"errors"` 或过期 `404`）时立即标记 `tx.closed = true`，并支持幂等 `rollback()`。

## `v1.57.0` 图查询与批量事务出站有界 LZ4 压缩

- 新增独立 `neo4j/compress.xu`（保持 `client.xu` 491 行低于 500 行门禁），明文与 HTTPS 请求头升级为 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_cypher_payload`；
- 在 `Neo4jClient`、`Pool` 与 `Transaction` 上新增 `query_compressed`、`query_lz4`、`execute_batch_compressed`、`execute_batch_lz4` 与 `Transaction.execute_lz4`，在借用连接前校验数据库名、非空语句与参数 JSON 对象，严格区分只读 Cypher 陈旧空闲连接故障转移与写操作（`CREATE`/`MERGE`/`SET`/`DELETE`）写后断连防重放。

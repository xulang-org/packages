# Chroma Vector Database Driver for Xu

Xu 语言官方原生 Chroma AI 向量数据库客户端与双模连接池驱动（同时支持 v1 与多租户 v2 REST API）。

## 特性

- **多版本集合管理与路径段防穿越**：支持 `new_pool` / `open_pool` 与多租户 `new_pool_v2` / `open_pool_v2`（严格校验 `tenant` / `database` / `col_id` / `name` URL 路径段防止目录穿越与控制字符注入），提供 `heartbeat`、`ping`、`create_collection`、`get_collection`、`delete_collection`、`list_collections` 与 `count`。
- **向量与文档写入更新及 JSON 结构校验**：支持 `add`、`upsert`、`update`、`get_items` 与条件删除 `delete_items`（内置 `MAX_REQUEST_BODY_BYTES = 16 MiB` 请求体上限，并校验 `ids_json`/`embeddings_json`/`documents_json` 为 JSON 数组、`where_json`/`where_doc_json` 为 JSON 对象）。
- **近邻与过滤检索**：支持 `query` 与带元数据/文档过滤的 `query_filtered`（校验 `n_results` 为正数且基于 `json.ArenaDoc` 解析二维命中矩阵）。
- **双模无锁连接池、`Client.is_closed()` 关闭防重拨门闩、借出探活与空闲 TTL 驱逐**：`chroma.Client` 与 `chroma.Pool` 统一池化 `http://` 与 `https://` Keep-Alive 连接，提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 快速使用

```xu
chroma #github.com/xulang-org/packages/chroma

fn main() {
    $p := chroma.open_pool_v2("http://127.0.0.1:8000", "default_tenant", "default_database", "", 5)
    p.set_idle_ttl_ns(30000000000)
    p.set_ping_on_borrow(true)
    p.set_max_retries(2)

    col_id := p.create_collection("tech_docs") >>> (err) {
        p.close()
        <<
    }
    p.add(col_id, "[\"doc1\"]", "[[0.05, 0.61, 0.76]]", "[\"Xu Language Guide\"]")

    res := p.query_filtered(col_id, "[[0.05, 0.61, 0.76]]", 1, "", "", "") >>> (err) {
        p.close()
        <<
    }
    println("Matched groups: " + str(res.ids.len))
    p.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **借出探活与陈旧连接恢复**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出明文或 TLS 空闲连接时按 API 版本自动发送 `HEAD /api/v1/heartbeat` 或 `HEAD /api/v2/heartbeat` 探活，支持 `probe_http()` 与 `ping()`）；陈旧明文空闲连接自动单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 实现 HTTP `429`/`5xx` 指数退避重试。
- **空闲 TTL 驱逐**：支持 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 惰性或主动清理超时空闲的明文套接字和 TLS 会话，所有底层关闭系统调用均在通道锁外执行。
- **关闭防重拨守卫**：`close()` 幂等可重复调用；当 `is_closed()` 为 `true` 时，明文与 `https://` 业务方法立即拒绝请求（`heartbeat`/`ping`/`add`/`delete_collection` 返回 `false`，其余抛错方法返回 `chroma: pool is closed`），绝不在关闭后重建 TLS 连接池。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验证书链与 SNI（可通过 `set_tls_server_name` 覆盖），支持通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义 CA 与客户端双向 mTLS 证书，并在 `transport.PoolCache` 中安全复用 TLS 会话。

## `v1.52.0` 明文墙钟总截止时间、连接池超时透传与集合/查询 JSON 完整性校验

- **明文与加密统一单调墙钟往返及防重放**：拆分 `pool_ops.xu`，明文 `request_on_fd` 与 `probe_head_at` 统一接入 `transport.roundtrip_fd_limit_timeout`，HTTPS 切换至 `request_with_limit`，并通过 `chroma_should_retry_resp` 收紧客户端与 `Pool.heartbeat` 的退避重试条件；
- **`Pool` 全方法超时透传与半开闪断单次重拨**：修复 `delete_collection`、`list_collections`、`count`、`upsert`、`delete_items`、`query_filtered` 直接使用基础 `p.client` 而未同步池级 `timeout_ns` 的缺陷，全方法补齐借用前路径段与 JSON 数组预校验、HTTP `4xx` 保活回收与半开连接单次重拨；
- **集合 ID 与查询结果严格 JSON 校验**：修复 `create_collection` 在响应缺失 `"id"` 字段时静默返回原始响应体的问题，强制校验 `query`、`get_items`、`count` 与 `parse_query_json`（要求包含 `"ids"` 数组）的 HTTP `200` 响应结构并在损坏时驱逐套接字。

## `v1.56.0` 嵌入批次出站有界 LZ4 压缩写入

- 新增独立 `chroma/compress.xu`（保持 `client.xu` 486 行低于 500 行门禁），明文与 HTTPS 请求头升级 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_items_payload`。
- 为 `Client` 与 `Pool` 新增 `add_items_compressed`、`add_items_lz4`、`upsert_compressed` 与 `upsert_lz4`，借连接前校验 `col_id` 与各 JSON 数组，非幂等 `/add` 严格限制仅写前断连重拨而幂等 `/upsert` 支持陈旧连接单次重拨。

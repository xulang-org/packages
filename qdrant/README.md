# Qdrant Vector Database Native Driver for Xu Language

Native client and dual-mode connection pool for Qdrant Vector Search Engine, designed for high-performance AI Agent / RAG vector embedding retrieval.

## Features
- **Collection Management & Path-Segment Defense**: `create_collection` (`Cosine`, `Euclid`, `Dot`, enforcing `1..MAX_VECTOR_DIM (65536)`, `json.quote` distance, and strict collection path-segment validation), `collection_exists`, `delete_collection`, and `list_collections`
- **Vector Point Operations & Finite Float Bounds**: `format_vector_f32` (`NaN`/`Inf` sanitization), `upsert_point`, batch `upsert_points`, `upsert_points_raw`, `get_points`, `delete_points`, `delete_points_by_filter`, `set_payload`, `count_points`, `recommend`, and paginated `scroll` (`MAX_REQUEST_BODY_BYTES = 16 MiB`, strict finite float vector check, and JSON object/array validation)
- **Similarity & Filtered Search**: `search`, `search_filtered` (with validated JSON object `filter_json`, finite `score_threshold`, and positive `limit`), and `search_batch` powered by `json.ArenaDoc`
- **Dual-Mode Connection Pool, `Client.is_closed()` Anti-Redial Latch, Idle TTL Eviction & Retry**: Full HTTP/1.1 Keep-Alive socket and TLS session pooling across `http://` and `https://` endpoints (`Client.is_closed()`, `Client.clone_client()`, `Pool.is_closed()`, `idle_count()`, `set_idle_ttl_ns()`, `idle_ttl_ns()`, `evict_expired()`, `set_ping_on_borrow()`, `ping_on_borrow()`, `probe_http()`, `set_timeout_ns()`, `timeout_ns()`, `set_max_retries()`, `max_retries()`)

## Quick Start

```xu
@main
qdrant #github.com/xulang-org/packages/qdrant

fn main() int {
    $pool := qdrant.open_pool("http://127.0.0.1:6333", "", 8)
    pool.set_idle_ttl_ns(30000000000)
    pool.set_ping_on_borrow(true)

    if !pool.create_collection("products", 4, "Cosine") {
        pool.close()
        << 1
    }
    if !pool.upsert_point("products", 1, ["0.05", "0.61", "0.76", "0.74"], "{\"name\": \"AI Laptop\"}") {
        pool.close()
        << 1
    }

    results := pool.search("products", ["0.04", "0.60", "0.75", "0.70"], 3) >>> (err) {
        println(err.msg())
        pool.close()
        << 1
    }
    println("Matches: " + str(results.len))
    pool.close()
    << 0
}
```

## 搜索结果与响应校验

`search`、`search_filtered` 与 `scroll` 基于 `json.ArenaDoc` 解析真实 `score` 与完整 `payload` JSON 子树；HTTP 响应通过 `transport` 共享 framing 解析，完整支持 `Content-Length`、chunked 与 `gzip`/`zstd` 压缩响应，严格拒绝截断报文。

## 连接池生命周期、借出探活与超时重试

- **双模全方法池化**：`Pool` 的全部业务方法（含 `search`、`search_filtered`、`scroll`、`count_points`、`list_collections`、`upsert_points` 等）在 `http://` 与 `https://` 下均复用 Keep-Alive 连接。
- **空闲 TTL、借出探活与退避重试**：统一提供 `set_idle_ttl_ns(ttl_ns)`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow(enable)`、`ping_on_borrow()`、`probe_http()`、`set_timeout_ns(ns)` / `timeout_ns()` 与 `set_max_retries(n)` / `max_retries()`；启用 `set_ping_on_borrow(true)` 后，明文池在借出缓存套接字时发送无副作用 `HEAD /healthz` 探活并自动剔除半开死连接，`https://` 池通过 `transport.PoolCache` 执行 `HEAD` 探活；遇到空闲断连或 HTTP `429`/`5xx` 时按配置自动单次重拨与指数退避重试，且所有 `conn_close` 均在锁外执行。
- **状态可观测与关闭保护**：提供 `is_closed()`、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。调用 `close()` 后，所有明文与 `https://` 方法立即快速失败（布尔方法返回 `false`，抛错方法返回 `qdrant: pool is closed`），绝不重建 TLS 连接池。

## TLS 与双向 mTLS

支持 `http://` 与 `https://` 端点。可通过 `Client.set_tls_pem` / `set_tls_server_name` 或 `Pool.set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` / `set_tls_server_name` 配置自定义 CA、SNI 与客户端双向 mTLS 证书，TLS 会话在 `transport.PoolCache` 中按端点、SNI 与证书指纹安全复用。

## `v1.52.0` 明文墙钟总截止时间、路径注入防护与全方法半开闪断重拨

- **明文与加密统一单调墙钟往返及防重放**：拆分 `pool_ops.xu`，明文 `request_on_fd` 与 `probe_head_at` 统一接入 `transport.roundtrip_fd_limit_timeout`，HTTPS 切换至 `request_with_limit`，并通过 `qd_should_retry_resp` 阻止半截响应或超限负载在 `Client.request` 与 `qd_pool_bool_retry` 中被盲目重放；
- **修复 `Pool.delete_points` 注入与全方法半开闪断重拨**：为 `Pool.delete_points` 补齐 `validate_url_path_segment` 与 `validate_qdrant_json_array` 借用前校验，并在 `scroll`、`count_points`、`list_collections`、`collection_info`、`search_filtered` 等全方法打通半开连接单次重拨与 `4xx` 保活回收；
- **HTTP `200` 结果对象与损坏 JSON 校验**：修复 `list_collections_at` 与 `count_points_at` 缺失 `"result"` 对象时的空节点访问隐患，对 `collection_info`、`search_batch`、`get_points` 等响应强制校验 JSON 对象完整性并在损坏时驱逐套接字。

## `v1.56.0` 向量点批次出站有界 LZ4 压缩写入

- 新增独立 `qdrant/compress.xu`，明文与 HTTPS 请求头升级 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`encode_points_upsert_json` 与 `compress_points_body`。
- 为 `Client` 与 `Pool` 新增 `upsert_points_compressed`、`upsert_points_lz4`（及 `Client.upsert_points_raw_lz4`），借连接前校验集合路径段、有限浮点向量与 `payload_json` 对象，支持幂等 `PUT` 半开闪断单次故障切换。

## `v1.63.0` 批量点/检索上限、`float32` 溢出与非负 ID 校验及 TLS 陈旧重连

- 导出 `MAX_QDRANT_BATCH_POINTS = 4096` 与 `MAX_QDRANT_SEARCH_LIMIT = 16384`，在 `upsert_point*`、`upsert_points*`、`encode_points_upsert_json` 中强制校验 `id >= 0`、`points.len <= MAX_QDRANT_BATCH_POINTS` 及 IEEE-754 `float32` 向量分量不溢出（拦截 `1e300` 等超界浮点），并在 `search` / `scroll` / `recommend` 中强制 `limit <= MAX_QDRANT_SEARCH_LIMIT` 及 TLS 压缩 `PUT` 陈旧连接单次透明重拨。

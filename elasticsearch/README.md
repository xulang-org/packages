# xu-elasticsearch (Elasticsearch & OpenSearch Driver for Xu)

`packages/elasticsearch` 是纯 Xu 实现的 Elasticsearch 7.x/8.x 与 OpenSearch 1.x/2.x REST 客户端及双模连接池驱动。

## 特性

- **零 C 库依赖**：基于共享 `transport` HTTP/1.1 Keep-Alive（含 `gzip`/`zstd` 压缩响应）与 `json.ArenaDoc` 零树解析；
- **多种认证支持**：提供免认证 `open_pool`、Basic 认证 `open_pool_basic` 与 ApiKey 认证 `open_pool_api_key`；
- **索引、文档、防穿越校验与批量 NDJSON**：支持 `create_index`、`index_exists`、`refresh`、`delete_index`、`index_doc`、`get_doc`、`mget`、`update_doc`、`delete_doc`、`delete_by_query` 与高吞吐 `bulk`（内置 `MAX_REQUEST_BODY_BYTES = 64 MiB`、索引名与文档 ID 路径段防穿越校验，以及文档/Mapping/Query DSL 的 JSON 对象结构校验）；
- **全文检索、游标滚动与聚合分析**：支持 `search`、`search_match`、`scroll` / `clear_scroll`（含 `keep_alive` 查询参数防注入校验）、`count`、`search_aggs` 与 `cluster_health` / `ping`；
- **双模连接池、`Client.is_closed()` 关闭防重拨门闩、借出探活与退避重试**：`Client` 与 `Pool` 同时支持 `http://` 与 `https://` 长连接，统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 安装与使用

在项目 `xu.xun` 中声明：

```yaml
module: my_project
require:
  "github.com/xulang-org/packages": file:../packages
```

在源文件中使用：

```xu
@main

elasticsearch #github.com/xulang-org/packages/elasticsearch

fn main() int {
    $pool := elasticsearch.open_pool("http://127.0.0.1:9200", 8)
    pool.set_idle_ttl_ns(30000000000)
    pool.set_ping_on_borrow(true)
    pool.set_max_retries(2)

    if !pool.ping() {
        pool.close()
        << 1
    }
    pool.index_doc("articles", "1", "{\"title\": \"Xu Language Overview\", \"views\": 1024}") >>>
    res := pool.search_match("articles", "title", "Xu") >>>
    println("Total hits: " + str(res.total))
    pool.close()
    << 0
}
```

## 连接池生命周期、借出探活与超时退避重试

- **借出探活与陈旧连接恢复**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出明文或 TLS 空闲连接时发送携带认证头的 `HEAD /` 探活，支持 `probe_http()` 与 `ping()`）；遇到陈旧明文空闲连接自动单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 支持网络故障、HTTP `429` 与 `5xx` 指数退避重试。
- **空闲 TTL 驱逐**：通过 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 对明文连接和 `transport.PoolCache` TLS 会话统一执行惰性与主动过期淘汰，底层 `conn_close` 全部在锁外完成。
- **关闭防重拨守卫**：`close()` 幂等释放所有空闲连接并将 `is_closed()` 置为 `true`；关闭后 `ping()` 返回 `false`，其余明文与 `https://` 方法立即返回 `elasticsearch: pool is closed`，绝不在关闭后重建 TLS 连接池。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验证书链与主机名（SNI，可通过 `set_tls_server_name` 覆盖），可通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义根证书与客户端双向 mTLS 证书（兼容 Elasticsearch 8.x 默认 HTTPS 安全集群），TLS 会话在 `transport.PoolCache` 中安全复用。

## `v1.52.0` 明文墙钟总截止时间、全方法半开闪断重拨与损坏 JSON 防护

- **明文与加密统一单调墙钟截止时间**：拆分 `pool_ops.xu`，明文 `request_on_fd_ct` 与 `probe_head_at` 全面接入 `transport.roundtrip_fd_limit_timeout`（Darwin `SO_NOSIGPIPE`、64 MiB `MAX_REQUEST_BODY_BYTES` 响应上限、`gzip`/`zstd` 有界解压与残留字节检查），HTTPS 切换至 `request_with_limit` 并通过 `es_should_retry_resp` 阻止半截响应或超限错误触发非幂等 `POST` 重放；
- **全方法半开闪断重拨与保活回收**：`Pool` 全方法实现借用前索引/文档 ID/DSL 预校验、HTTP `404` 等同步 `4xx` 响应无损回收 Keep-Alive 套接字、幂等请求半开闪断单次重拨与 `bulk` 仅写前断连重拨（写后读 EOF 绝不重放）；
- **HTTP `200` 损坏 JSON 显式拦截**：`info`、`cluster_health`、`index_doc`、`get_doc`、`mget`、`bulk`、`count`、`search` 与 `search_aggs` 在收到非 JSON 对象响应时显式报错并驱逐受损套接字。

## `v1.56.0` `/_bulk` NDJSON 出站有界 LZ4 压缩批量写入

- 新增独立 `elasticsearch/compress.xu`，明文与 HTTPS 请求头升级 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_bulk_body`。
- 为 `Client` 与 `Pool` 新增 `bulk_compressed` 与 `bulk_lz4`（携带 `Content-Type: application/x-ndjson` 与 `Content-Encoding: lz4`），借连接前校验非空与体积上限，非幂等批量写入仅允许写前断连重拨并拦截 HTTP `200` 损坏 JSON。

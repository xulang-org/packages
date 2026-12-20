# packages/meilisearch

Xu 语言原生 Meilisearch 搜索引擎客户端与双模连接池驱动包。

## 特性

- **索引、异步任务与设置管理**：支持健康检查 `health` / `ping`、索引管理（`create_index`、`delete_index`，严格校验 `uid` 路径段防穿越）、异步任务查询 `get_task` / `wait_for_task`（校验非负 `task_uid` 并限制轮询上限 `10000` 次）与索引配置更新 `update_settings`（JSON 对象校验）；
- **文档 CRUD 与结构校验**：支持批量写入/更新 `add_documents`、`update_documents`（JSON 数组校验与 `MAX_REQUEST_BODY_BYTES = 64 MiB` 上限）、单文档读取 `get_document`、删除 `delete_document`（严格校验 `doc_id` 路径段）与批量删除 `delete_documents_batch`；
- **全文检索与联邦多检索**：支持 `search`、带过滤/排序/高亮选项的 `search_with_options` 以及 `multi_search`（校验 JSON 数组查询负载并基于 `json.ArenaDoc` 解析）；
- **双模无锁连接池、`MeiliClient.is_closed()` 关闭防重拨门闩、借出探活与退避重试**：`MeiliClient` 与 `MeiliPool` 同时支持 `http://` 与 `https://` Keep-Alive 连接，统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 快速使用

```xu
meilisearch #github.com/xulang-org/packages/meilisearch

$p := meilisearch.pool("http://127.0.0.1:7700", "masterKey", 5)
p.set_idle_ttl_ns(30000000000)
p.set_ping_on_borrow(true)
p.set_max_retries(2)

p.create_index("movies", "id") >>>
docs := "[{\"id\": 1, \"title\": \"Inception\"}, {\"id\": 2, \"title\": \"Interstellar\"}]"
p.add_documents("movies", docs) >>>

res := p.search("movies", "Inception", 5) >>>
p.close()
```

## 连接池生命周期、借出探活与超时退避重试

- **借出探活与陈旧连接恢复**：使用 `pool`、`open_pool` 或 `new_pool` 创建连接池；`p.dup()` 复制配置并共享底层连接池、空闲 TTL、探活、超时重试与关闭状态。开启 `set_ping_on_borrow(true)` 后，借出空闲连接时发送 `HEAD /health` 探活（支持 `probe_http()` 与 `ping()`）；对端断开的陈旧明文连接自动单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 支持 HTTP `429`/`5xx` 指数退避重试。
- **空闲 TTL 驱逐**：通过 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 对明文套接字与 `transport.PoolCache` TLS 会话执行惰性借出淘汰与主动批量驱逐，所有 `conn_close` 均在通道锁外执行。
- **关闭一致性**：`close()` 幂等关闭明文与 TLS 空闲连接；当 `is_closed()` 为 `true` 时，`health()` / `ping()` 返回 `false`，其余明文与 `https://` 方法均立即返回 `meilisearch: pool is closed`，不会在关闭后静默重建 TLS 连接池。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验证书链与 SNI（可通过 `set_tls_server_name` 覆盖），支持通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义根证书与客户端双向 mTLS 证书，TLS 会话通过 `transport.PoolCache` 持久复用。

## `v1.52.0` 明文墙钟总截止时间、连接池超时透传与任务 JSON 严格校验

- **明文与加密单调墙钟往返及防重放**：拆分 `pool_ops.xu`，明文 `raw_request_on_fd` 与 `probe_head_at` 统一接入 `transport.roundtrip_fd_limit_timeout`，HTTPS 切换至 `request_with_limit` 并以 `meili_should_retry_resp` 门控退避重试，拦截负分页参数与非瞬态错误重放；
- **`MeiliPool` 全方法超时同步与半开闪断重拨**：修复池操作绕过 `client_copy` 导致 `set_timeout_ns` 未生效的问题，全方法补齐借用前参数校验、HTTP `4xx` 连接无损复用与半开闪断单次重拨；
- **严格 JSON 结构解析替代子串匹配**：`health`、`create_index`、`delete_index`、`add_documents`、`get_document`、`get_settings` 与 `multi_search` 统一通过 `json.ArenaDoc` 严格校验 JSON 对象结构与数值 `taskUid`，收到损坏 JSON 时显式报错并驱逐连接。

## `v1.56.0` 文档批次出站有界 LZ4 压缩导入

- 新增独立 `meilisearch/compress.xu`（保持 `client.xu` 487 行低于 500 行门禁），明文与 HTTPS 请求头升级 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_documents_json`。
- 为 `MeiliClient` 与 `MeiliPool` 新增 `add_documents_compressed`、`add_documents_lz4`、`add_documents_task_compressed` 与 `add_documents_task_lz4`，借连接前校验 `uid` 路径段与 JSON 文档结构，写后读 EOF 绝不重复提交异步导入任务。

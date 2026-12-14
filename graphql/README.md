# GraphQL Client & Subscriptions (`graphql`)

Pure Xu GraphQL-over-HTTP (`POST` / `GET` / batch / introspection) and `graphql-transport-ws` WebSocket subscription client (`ws://` and `wss://`).

## Features
- **Cross-Platform Zero-Network Local Client (`new_local_client`)**: `new_local_client(handler)` and `Client.set_local_handler(handler)` (`is_local()`) execute `execute`, `query`, `query_named`, `mutate`, `query_get`, `batch_execute`, and `introspect_types` directly in-memory with zero TCP/HTTP sockets on embedded and mobile targets.
- **HTTP Queries, Mutations & Bounds**: `Client.execute`, `query`, `query_named`, `mutate`, `query_get` (HTTP `GET`), `batch_execute` (bounded by `MAX_GRAPHQL_BATCH_SIZE = 256` and `O(N)` buffer assembly), `introspect_types()`, enforcing `MAX_GRAPHQL_QUERY_BYTES = 4194304`, non-empty query validation, JSON-object `variables_json` validation, and RFC 7230 outbound header/token validation (`add_header`, `set_bearer_token`).
- **Structured Errors**: Parses `GraphQLError` (`message`, `locations`, `path_json`, `extensions_json`) and `extensions` via `json.ArenaDoc`.
- **Keep-Alive Pool, `Client.is_closed()` Anti-Redial Latch, Idle TTL Eviction, Borrow Liveness & Retry**:
  - `Client` exposes `is_closed()`, `close()`, `set_idle_ttl_ns(ttl_ns)`, `idle_ttl_ns()`, `evict_expired()`, `set_ping_on_borrow(enable)` (side-effect-free HTTP `HEAD` liveness check before reuse), `ping_on_borrow()`, `probe_http()`, `ping()`, `seed_conn(conn)`, `idle_connections()`, `set_timeout_ns(ns)`, `set_max_retries(n)` (`429` / `5xx` / transport backoff retry), `set_tls_pem(...)`, and `set_server_name(name)` / `set_tls_server_name(name)`.
- **WebSocket Subscriptions (`graphql-transport-ws`)**:
  - `Client.subscribe(init_payload_json, &req)` and `Client.subscribe_url(ws_url, ...)` reject closed or local-only clients up front, validate `init_payload_json` (JSON object), `variables_json`, and custom headers, and inherit Bearer token, mTLS PEM / SNI, `timeout_ns`, and `max_retries` handshake backoff (`subscribe_with_options`).
  - `subscribe_on_pool(&ws_pool, init_payload_json, &req)` acquires a pooled `ws://` or `wss://` connection from `websocket.WsPool` and completes the `connection_init` -> `connection_ack` -> `subscribe` handshake (rejecting malformed handshake frames cleanly).
  - `Subscription` exposes `is_closed()`, `close()`, `set_timeout_ns`, `timeout_ns`, and `ping()`, bounds consecutive control/unknown frames via `MAX_SUB_SKIP_FRAMES = 256` in `next_event()`, rejects malformed JSON subscription frames with a terminal `kind: "error"` event, and immediately closes the underlying transport on `"complete"`, `"error"`, or disconnect.

- **`v1.47.0` WebSocket 订阅帧类型隔离**：`Subscription` 严格校验入站 WebSocket 数据帧必须为 `OPCODE_TEXT` JSON 文本帧，拒绝非预期的二进制数据帧并立即安全关闭底层传输。

- **`v1.50.0` 池化订阅半开重拨、单次 `CLOSE` 帧收敛与畸形帧错误事件显式化**：拆分 `subscription_events.xu`（全包单文件严格低于 500 行），`subscribe_on_pool` 基于 `WsPool.acquire_plain_ex`/`acquire_secure_ex` 在复用空闲连接 `connection_init` 半开闪断时自动执行单次安全重拨；修复 `Subscription.close()` 重复发送两次 WebSocket `OPCODE_CLOSE` 帧的问题；`next_event()` 自动跳过跨订阅错配 `id`（受 `MAX_SUB_SKIP_FRAMES` 约束），并将非文本帧与底层 WebSocket 协议/UTF-8 错误显式上报为 `kind: "error"` 事件而非静默伪装成正常关闭。

- **`v1.57.0` GraphQL HTTP 出站有界 LZ4 压缩请求与入站 LZ4 响应解压**：新增独立 `graphql/compress.xu`（保持 `mod.xu` 492 行低于 500 行门禁），请求头升级为 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_graphql_payload`，并在 `Client` 上新增 `execute_compressed`、`execute_lz4`、`query_lz4`、`mutate_lz4` 与 `batch_execute_lz4`（阻断自定义 `headers` 覆盖 `Content-Encoding` 帧头）。

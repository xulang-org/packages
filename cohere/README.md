# xu-cohere (Cohere v2 Chat, Embed & Rerank Client for Xu)

`packages/cohere` 提供 Cohere v2 API 的纯 Xu 客户端实现，覆盖对话、流式输出、向量嵌入与重排序（Rank/Rerank）。

## 特性

- **Chat / Stream / Embed / Rerank 与零套接字本地客户端**：提供 `chat`、`chat_with`、`chat_stream`、`chat_stream_chan`、向量化与 `rerank` 接口，以及跨平台零网络内存客户端 `new_local_client`、`new_local_chat_client`、`set_local_handler`、`set_local_chat_handler` 与 `is_local()`；流式解码基于 `HttpStream.next_sse_event()` 支持多行 `data:` 事件、畸形 JSON 与内联 `error` 检测，且 `chat_stream_chan` 后台协程在任何建连/HTTP/流解码错误下均保证投递带 `err` 的终态 `done: true` 事件防止消费者阻塞；
- **出站头校验、参数边界防护、连接池空闲 TTL、借出探活与双向 mTLS**：严格校验 `api_key`、`add_header` 自定义头、有限 `temperature`、工具 `parameters_json` JSON 对象合法性、`MAX_EMBED_TEXTS`（`2048`）及 `MAX_REQUEST_BODY_BYTES`（`16 MiB`）；基于 `transport.PoolCache` 复用 HTTPS 连接，提供 `is_closed`、`close`（关闭后严格防重拨）、`set_idle_ttl_ns`、`idle_ttl_ns`、`evict_expired`、`set_ping_on_borrow`、`ping_on_borrow`、`probe_http`、`ping`、`seed_conn`、`set_timeout_ns`、`set_max_retries`、`set_tls_server_name` 与 `set_tls_pem`；
- **Arena JSON 解析**：全路径基于 `json.ArenaDoc` 解析响应载荷。

## 快速使用

```xu
@main

cohere #github.com/xulang-org/packages/cohere

fn main() int {
    $c := cohere.new_client("YOUR_API_KEY")
    c.set_max_retries(2)
    c.set_idle_ttl_ns(30000000000)
    c.set_ping_on_borrow(true)
    println(c.base_url)
    << 0
}
```

- **`v1.47.0` SSE 流内存与重排批量边界**：限制 `rerank` 文档批大小（`MAX_RERANK_DOCS = 2048`），并为 Chat v2 SSE 流注入累计文本、工具参数、工具调用数与事件帧上限（`MAX_STREAM_ACCUM_BYTES = 33554432`、`MAX_STREAM_TOOL_ARGS_BYTES = 4194304`、`MAX_STREAM_TOOL_CALLS = 1024`、`MAX_STREAM_EVENTS = 65536`）。

- **`v1.58.0` 出入站有界 LZ4 压缩协商与 `chat_with_lz4`**：非流式 Keep-Alive 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，新增 `cohere/compress.xu`（导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`compress_chat_payload`、`Client.chat_compressed` 与 `Client.chat_with_lz4`，并在借连接前拦截帧头覆写）。

- **`v1.62.0` 对话与流式请求半截响应及 TLS 证书错误防重放**：`request_retry`、`request_compressed_retry` 与 `open_stream_retry` 全面接入 `transport.is_retriable_http_client_err`，在配置 `max_retries > 0` 时严格阻断 `100 Continue` 半截响应、帧体积超限与 TLS/`x509` 证书错误触发非幂等 `chat`/`chat_stream` 重放。

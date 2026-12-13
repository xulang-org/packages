# xu-anthropic (Anthropic Claude Messages API Client for Xu)

`packages/anthropic` 提供纯 Xu 实现的 Anthropic Claude Messages API 客户端，支持同步/流式对话、工具调用、Prompt Caching 与 Extended Thinking。

## 特性

- **Messages API、零套接字本地客户端与有界 SSE 流式解码**：支持 `messages` 与 `messages_stream` / `messages_stream_chan`，并提供跨平台无网络内存客户端 `new_local_client`、`new_local_messages_client`、`set_local_handler`、`set_local_messages_handler` 与 `is_local()`；流式解码基于 `HttpStream.next_sse_event()` 支持多行 `data:` 事件拼接、半开截断检测、畸形 JSON 帧与内联 `error` 事件显式传播，并将并发 `open_blocks` 索引严格限制在 `0..1023`（`MAX_CONTENT_BLOCKS = 1024`）防止恶意大索引触发单帧 OOM；
- **出站头校验、参数边界防护、连接池空闲 TTL、借出探活与双向 mTLS**：严格校验 `x-api-key`、`anthropic-version`、`add_header` 自定义头、有限 `temperature`/`top_p` 浮点参数、`input_schema_json`/`tool_choice_json`/`extra_body_json` JSON 对象合法性及 `MAX_REQUEST_BODY_BYTES`（`16 MiB`）上限；内置 `transport.PoolCache` 长连接复用，提供 `is_closed`、`close`（关闭后严格防重拨）、`set_idle_ttl_ns`、`idle_ttl_ns`、`evict_expired`、`set_ping_on_borrow`、`ping_on_borrow`、`probe_http`、`ping`、`seed_conn`、`set_timeout_ns`、`set_max_retries`、`set_tls_server_name` 及 `set_tls_pem`；
- **零树分配 JSON 解析**：全路径采用 `#encoding/json.ArenaDoc`。

## 快速使用

```xu
@main

anthropic #github.com/xulang-org/packages/anthropic

fn main() int {
    $c := anthropic.new_client("YOUR_API_KEY")
    c.set_max_retries(2)
    c.set_idle_ttl_ns(30000000000)
    c.set_ping_on_borrow(true)
    println(c.base_url)
    << 0
}
```

- **`v1.47.0` 多模态块与 SSE 流内存边界**：新增 `document_base64_block(media_type, b64_data)`，在序列化大 JSON 前预检 `image_base64`/`document_base64`/`image_url` MIME、URL 与体积上限（`MAX_MULTIMODAL_PART_BYTES = 25165824`），并限制 Messages SSE 累计内存与帧数（`MAX_STREAM_ACCUM_BYTES = 33554432`、`MAX_STREAM_TOOL_ARGS_BYTES = 4194304`、`MAX_STREAM_TOOL_CALLS = 1024`、`MAX_STREAM_EVENTS = 65536`）。

- **`v1.58.0` 出入站有界 LZ4 压缩协商与 `messages_lz4`**：非流式 Keep-Alive 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，新增 `anthropic/compress.xu`（导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`compress_messages_payload`、`Client.messages_compressed` 与 `Client.messages_lz4`，并在借连接前拦截帧头覆写）。

- **`v1.62.0` 流式 `messages_stream` 半截响应与 TLS 证书错误防重放**：`open_stream_retry` 接入 `transport.is_retriable_http_client_err`，在配置 `max_retries > 0` 时仅对瞬态套接字超时/断连重试，严格阻断 `100 Continue` 半截响应、帧体积超限与 TLS/`x509` 证书错误触发非幂等 Messages 流式 `POST` 重放。

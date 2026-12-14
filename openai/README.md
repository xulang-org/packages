# xu-openai (OpenAI & Compatible API Client for Xu)

`packages/openai` 是为 Xu 语言构建的高性能 OpenAI 及兼容协议（DeepSeek、vLLM、SGLang、Ollama 等）客户端，基于 `json.ArenaDoc` 零树开销解析与 `transport.PoolCache` HTTP/TLS 连接池复用。

## 特性

- **全套模型接口与跨平台零套接字本地客户端**：支持 `chat`、流式 SSE 对话（`chat_stream` / `chat_stream_chan`）、`responses` API（`responses` / `responses_stream` / `responses_stream_chan`）、`completions`、`embeddings`、`rerank`、`images_generate`、`audio_transcriptions` 与 `audio_speech`；面向嵌入式与移动端提供 `new_local_client`、`new_local_chat_client`、`new_local_responses_client`、`set_local_handler`、`set_local_chat_handler`、`set_local_responses_handler` 与 `is_local()`，无需任何 TCP/HTTP 套接字即可在完整出站校验与内存 `HttpStream` SSE 帧解码下驱动本地算力内核；
- **SSE 边界安全与错误隔离**：流式解码统一基于 `HttpStream.next_sse_event()`（支持多行 `data:` 拼接与 `10 MiB` 单事件上限），对半开断连、畸形 JSON 帧及内联 `error` / `response.failed` 事件显式报错关闭流，对缺失 `[DONE]` 的正常流结束补发终态 `done: true` 防止通道消费者挂起，并将流式 `tool_calls` 槽位索引严格限制在 `0..1023`（`MAX_STREAM_TOOL_CALLS = 1024`）防止单帧 OOM；
- **出站头校验、参数/路径边界防护、连接池空闲 TTL、借出探活与双向 mTLS**：出站请求前严格校验 `api_key`、`add_header` 自定义头、`file_id`/`batch_id` URL 路径段、Multipart `filename`/`purpose` 边界、`NaN`/`Inf` 浮点参数、工具 `parameters_json`/`response_format_json`/`extra_body_json` 对象合法性以及 `MAX_REQUEST_BODY_BYTES`（`16 MiB`）/ `MAX_UPLOAD_FILE_BYTES`（`64 MiB`）体积上限；内置 `transport.PoolCache` Keep-Alive 复用，提供 `is_closed`、`close`（关闭后严格拒绝静默重拨）、`set_idle_ttl_ns`、`idle_ttl_ns`、`evict_expired`、`set_ping_on_borrow`、`ping_on_borrow`、`probe_http`、`ping`、`seed_conn`、`set_timeout_ns`、`set_max_retries`、`set_tls_server_name` 与 `set_tls_pem`。

## 快速使用

```xu
@main

openai #github.com/xulang-org/packages/openai

fn main() int {
    $c := openai.new_client("https://api.openai.com/v1", "YOUR_API_KEY")
    c.set_idle_ttl_ns(30000000000)
    c.set_ping_on_borrow(true)
    c.set_timeout_ns(15000000000)
    msgs := [openai.message("user", "用一句话介绍 Xu 语言")]
    req := openai.chat_request("gpt-4o-mini", msgs)
    resp := c.chat(&req) >>> (err) {
        println(err.msg())
        << 1
    }
    println(resp.content)
    << 0
}
```

- **`v1.47.0` 多模态与 SSE 流内存边界**：提供 `audio_base64_part(format, b64_data)`、图像/音频 MIME 与 Base64 入站预检（`MAX_MULTIMODAL_PART_BYTES = 25165824`）、批量 `embeddings`/`rerank`（`MAX_BATCH_INPUTS = 2048`）与 `images_generate`（`MAX_IMAGE_GEN_COUNT = 10`）上限，以及 Chat/Responses SSE 累计预算（`MAX_STREAM_ACCUM_BYTES = 33554432`、`MAX_STREAM_TOOL_ARGS_BYTES = 4194304`、`MAX_STREAM_EVENTS = 65536`）。

- **`v1.58.0` 出入站有界 LZ4 压缩协商与 `chat_lz4`**：非流式 Keep-Alive 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，新增 `openai/compress.xu`（导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`compress_request_payload`、`Client.chat_compressed` 与 `Client.chat_lz4`，阻断 `extra_headers` 帧头覆写并与 `gateway` 双向 LZ4 端点无缝互通）。

- **`v1.62.0` 出站有界 LZ4 转入站 SSE 流式对话与 `100 Continue` 半截响应防重放**：新增 `Client.chat_stream_compressed`、`Client.chat_stream_lz4`、`Client.chat_stream_chan_compressed` 与 `Client.chat_stream_chan_lz4`（对长上下文提示词进行出站有界压缩，同时强制 `Accept: text/event-stream` 与 `Accept-Encoding: identity` 接收未缓冲 SSE 增量流，支持与 `SharedGateway` 直接互通）；并在 `open_http_stream_retry_suffix` 与 `request_compressed_retry` 中接入 `transport.is_retriable_http_client_err`，确保收到 `100 Continue` 半截响应、帧超限或 TLS 证书错误时绝不跨 `max_retries` 重放非幂等请求。

# xu-gemini (Google Gemini API Client for Xu)

`packages/gemini` 是面向 Google Gemini REST/SSE 接口的纯 Xu 客户端，支持多模态内容块、函数声明（Function Calling）、向量嵌入与流式生成。

## 特性

- **多模态、函数调用与零套接字本地客户端**：支持 `Part`、`Content`、`FunctionDecl`、`FunctionCall` 与结构化输出配置，并提供嵌入式/移动端零网络内存客户端 `new_local_client`、`new_local_generate_client`、`set_local_handler`、`set_local_generate_handler` 与 `is_local()`（完整保留模型路径段与请求体边界校验）；
- **有界 SSE 流式增量解析**：`generate_stream` / `generate_stream_chan` 基于 `HttpStream.next_sse_event()` 支持多行 `data:` 拼接、`10 MiB` 单事件上限、半开截断检测，以及畸形 JSON 帧与内联 `{"error": ...}` 错误事件的即时传播；
- **出站头校验、模型路径段防护、连接池空闲 TTL、借出探活与双向 mTLS**：出站请求前严格校验 `x-goog-api-key`、`add_header` 请求头、`model` URL 路径段（阻断 `../`、查询符号与冒号动作劫持）、有限 `temperature`/`top_p`、工具与结构化 Schema JSON 对象合法性、`MAX_BATCH_EMBED_ITEMS`（`2048`）及 `MAX_REQUEST_BODY_BYTES`（`16 MiB`）；内置 `transport.PoolCache` 连接复用，支持 `is_closed`、`close`（关闭后严格防重拨）、`set_idle_ttl_ns`、`idle_ttl_ns`、`evict_expired`、`set_ping_on_borrow`、`ping_on_borrow`、`probe_http`、`ping`、`seed_conn`、`set_timeout_ns`、`set_max_retries`、`set_tls_server_name` 与 `set_tls_pem`。

## 快速使用

```xu
@main

gemini #github.com/xulang-org/packages/gemini

fn main() int {
    $c := gemini.new_client("YOUR_API_KEY")
    c.set_max_retries(2)
    c.set_idle_ttl_ns(30000000000)
    c.set_ping_on_borrow(true)
    println(c.base_url)
    << 0
}
```

- **`v1.47.0` 多模态与 SSE 流内存边界**：新增 `file_uri_part(mime_type, file_uri)`，在请求编码前严格校验 `inline_data` 与 `file_data` 的 MIME 格式、控制字符与体积（`MAX_MULTIMODAL_PART_BYTES = 25165824`），并强制执行 Generate SSE 累计预算（`MAX_STREAM_ACCUM_BYTES = 33554432`、`MAX_STREAM_TOOL_ARGS_BYTES = 4194304`、`MAX_STREAM_TOOL_CALLS = 1024`、`MAX_STREAM_EVENTS = 65536`）。

- **`v1.58.0` 出入站有界 LZ4 压缩协商与 `generate_lz4`**：非流式 Keep-Alive 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，新增 `gemini/compress.xu`（导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`compress_generate_payload`、`Client.generate_compressed` 与 `Client.generate_lz4`，并在借连接前校验模型路径段与帧头覆写）。

- **`v1.62.0` 流式 `generate_stream` 半截响应与 TLS 证书错误防重放**：`open_stream_retry` 接入 `transport.is_retriable_http_client_err`，在配置 `max_retries > 0` 时仅对瞬态套接字超时/断连重试，严格阻断 `100 Continue` 半截响应、帧体积超限与 TLS/`x509` 证书错误触发非幂等流式生成 `POST` 重放。

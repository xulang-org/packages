# xu-gateway (Multi-Provider AI Gateway, Bounded Semantic Cache & Inbound HTTP/SSE Server for Xu)

`packages/gateway` 提供统一的 AI 模型路由网关，支持 OpenAI / Anthropic / Gemini 协议互转、流式 SSE 代理、故障熔断降级、云边离线故障转移、令牌桶限流、连接池空闲 TTL 与借出探活联动、带单条与总内存字节预算的语义缓存，以及面向嵌入式/移动端/桌面端/服务器端的传输解耦 JSON 内核与严格 RFC 7230 入站 HTTP/1.1 + SSE 服务端。

## 特性

- **传输解耦 JSON 内核与严格入站 HTTP/1.1 + SSE 服务端（`chat_http_codec.xu`、`server_http.xu`）**：
  - `Gateway.handle_chat_json` / `SharedGateway.handle_chat_json` 零网络套接字直调；`serve_conn_fd`、`serve_http_server` 与 `serve_http` 基于 `transport/http_inbound.xu` 严格校验 RFC 7230 入站帧边界；
- **高可用路由治理、云边离线故障转移与全路由连接池透传**：提供 `new_local_gateway`、`add_local_route`、`add_local_raw_route` 与 `has_local_route`，支持云端不可达或限流熔断时无缝降级至端侧本地推理路由；
- **受限内存有界语义缓存、并发 `SharedGateway` 共享与 Redis 断连自愈（`semantic_cache.xu`、`cache_budget.xu`）**：
  - 导出 `MAX_SEMANTIC_CACHE_DIM = 65536`、`MAX_SEMANTIC_CACHE_ENTRIES = 16384`、`MAX_SEMANTIC_CACHE_ENTRY_BYTES = 1048576`（单条上限 `1 MiB`）与 `DEFAULT_SEMANTIC_CACHE_MAX_BYTES = 33554432`（默认总预算 `32 MiB`）；
  - `Gateway` 与 `SharedGateway` 同步提供 `set_semantic_cache_max_bytes` / `semantic_cache_max_bytes`、`semantic_cache_len`、`semantic_cache_bytes` 与 `clear_semantic_cache`，自动跳过超限巨型单条响应并在超出条目数或字节预算时按 FIFO 淘汰最旧缓存项。

## 快速使用

```xu
@main

gateway #github.com/xulang-org/packages/gateway

fn main() int {
    $gw := gateway.new_gateway()
    gw.enable_semantic_cache(0.92, 64)
    gw.set_semantic_cache_max_bytes(4194304)
    sg := gateway.share_gateway(~gw)
    _ := sg.close()
    << 0
}
```

- **`v1.48.0` HTTP 网关与 SharedGateway 并发连接槽位背压保护**：`Gateway` 与 `SharedGateway` 统一新增 `DEFAULT_MAX_CONCURRENT_CONNS = 256`、`MAX_CONCURRENT_CONNS_CAP = 4096`、`set_max_concurrent_conns`、`max_concurrent_conns` 与 `active_connections`，超限快速返回 `503 Service Unavailable` 并防连接槽泄漏。

- **`v1.50.0` 入站慢速连接（Slowloris/慢消费者）全路径截止时间与停滞 SSE 消费者槽位回收**：`Gateway` 与 `SharedGateway` 入站 HTTP/1.1 服务（含 `503` 背压卸载）全面接入 `transport.read_inbound_http_request` 全请求墙钟读截止时间与 `transport.write_inbound_http_response_timeout` 写截止时间；`gw_sse_fd_writer` 使用 `transport.write_inbound_all_deadline` 对每帧 SSE 输出施加写超时预算，当下游慢消费者停滞超时后立即停止套接字写入并继续非阻塞排空上游流通道，确保不拖死上游推理协程且 `active_connections()` 并发槽位 100% 确定性归零。

- **`v1.57.0` 双向有界 LZ4 聊天负载编解码与入站 HTTP 响应协商**：新增 `gateway/compress.xu` 导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`compress_chat_payload`、`compress_chat_request_lz4` 与 `decompress_chat_payload_limit`；`Gateway` 与 `SharedGateway` 的 `/v1/chat/completions`（非流式）及 `/metrics` 服务端自动支持入站 `Content-Encoding: lz4` / `x-lz4` 有界解压（超限返回 `413`）与出站 `Accept-Encoding: lz4` 压缩响应协商。

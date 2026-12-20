# xu-mcp (Model Context Protocol Client & Server for Xu)

`packages/mcp` 提供纯 Xu 实现的 Model Context Protocol (MCP `2025-03-26`) 客户端与服务端，将纯 JSON-RPC 2.0 协议分发内核（`handle_json_line`）与传输适配层（嵌入式/桌面端 Stdio 管道 `serve_stdio`、服务器端 Streamable HTTP/SSE `serve_http`）清晰解耦。

## 特性

- **跨平台零网络内存直调与三传输客户端（`new_local_client` / `new_inproc_client` / `new_http_client` / `connect_stdio`）**：
  - 嵌入式与移动端无网络直调：`new_local_client(handler)`、`set_local_handler(handler)` 与直连同进程 `mcp.Server` 的 `new_inproc_client(srv)`（`is_local()`）在不创建任何 TCP 套接字或子进程管道的前提下完整运行全部 MCP 客户端方法并支持跨 `clone_client()` 与 `agent.Agent` 并发调用；
  - 网络与子进程传输：`new_http_client`（内置 `MAX_MCP_RPC_BYTES = 10485760`、多行 SSE `data:` 聚合、JSON-RPC `id` 匹配、`Mcp-Session-Id` 与 `extra_headers` 校验、`transport.PoolCache`、`set_idle_ttl_ns`、`evict_expired`、`set_ping_on_borrow`、`probe_http`、`seed_conn`、`set_timeout_ns`、`set_max_retries`、`set_tls_pem` mTLS、`is_closed()` 关闭防重拨门闩与 `close`）与 `connect_stdio`（内置 `MAX_STDIO_LINE_BYTES = 10485760` 单行双向门禁与 `is_closed()`）；客户端出站前统一校验非空工具/提示词/资源 URI、`arguments_json` 合法 JSON 对象以及 RFC 5424 日志级别；
- **完整 MCP 协议与严格 JSON-RPC 2.0 校验**：覆盖 `initialize`、`ping`、`list_tools`（含 `ToolAnnotations`）、`call_tool`、`list_resources`、`read_resource`、`list_resource_templates`、`list_prompts`、`get_prompt`、`complete` 与 `set_logging_level`；服务端严格校验 `"jsonrpc": "2.0"`、标量 `"id"`（仅允许字符串/数值/`null` 且长度不超过 `MAX_RPC_ID_BYTES = 1024`，拒绝数组/对象/布尔型反射炸弹并返回 `-32600`）与对象型 `"params"`（非对象返回 `-32602`）；
- **多协程并发安全与 RFC 7230 入站 HTTP 帧防护服务端**：`Server` 基于通道同步会话与日志状态，支持 `dup()`、`is_closed()`、`close()`、`set_timeout_ns`、`set_max_sessions`、`handle_json_line`、`serve_stdio`、`serve_http` / `serve_http_server` / `serve_conn_fd`；基于 `transport/http_inbound.xu` 保留 HTTP/1.1 Keep-Alive 管线化余量字节，拦截 `CL.TE`/`TE.CL` 请求走私、冒号前空格、`obs-fold`、超大请求头（`431`）、超大/压缩炸弹请求体（`set_max_body_bytes` / `max_body_bytes`，默认 `DEFAULT_MAX_HTTP_BODY_BYTES = 10485760`，返回 `413`）、半开截断请求体（`400` + `Connection: close`）、`Origin` 控制字符（`403`）与畸形 `Mcp-Session-Id`（`MAX_SESSION_ID_BYTES = 256`，返回 `400`），并通过 `format_sse_data_frame` 安全封装多行 SSE 响应。

## 快速使用

```xu
@main

mcp #github.com/xulang-org/packages/mcp

fn main() int {
    $srv := mcp.new_server("demo-mcp", "1.0.0")
    srv.set_timeout_ns(10000000000)
    srv.set_max_body_bytes(4194304)
    srv.set_max_sessions(256)
    _ := srv.close()

    $c := mcp.new_http_client("https://mcp.example.com/mcp")
    c.set_bearer_token("DEMO_TOKEN")
    c.set_max_retries(2)
    c.set_ping_on_borrow(true)
    _ := c.close()
    << 0
}
```

- **`v1.48.0` Streamable HTTP 并发连接槽位准入与背压保护**：`Server` 新增 `DEFAULT_MAX_CONCURRENT_CONNS = 256`、`MAX_CONCURRENT_CONNS_CAP = 4096`、`set_max_concurrent_conns`、`max_concurrent_conns` 与 `active_connections`，在极端并发连接洪峰下返回 `503 Service Unavailable` 并确定性回收连接槽位。

- **`v1.50.0` 失败 `initialize` 防会话挤占、客户端响应 `id` 严格匹配与入站写超时保护**：`Server` 仅在 `initialize` 成功返回非错误 JSON-RPC 响应时才分配 `Mcp-Session-Id`，防止恶意畸形 `initialize` 洪泛挤占已认证活跃会话，且全路径 HTTP/SSE 响应与 `503` 过载卸载统一接入 `transport.write_inbound_http_response_timeout` 写截止时间；`Client` 新增 `parse_rpc_response_json_id` 严格校验响应 `id` 与请求 `id` 一致性（SSE 流式候选帧不再回退采用错配 `id`），并在重试循环中过滤非瞬态协议与超限错误。

- **`v1.57.0` Streamable HTTP 出入站有界 LZ4 压缩 RPC 与服务端协商响应**：新增 `mcp/compress.xu`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_rpc_payload`，`Client` 请求头升级为 `Accept-Encoding: gzip, zstd, lz4` 并新增 `rpc_call_compressed`、`rpc_call_lz4`、`call_tool_compressed`、`call_tool_lz4`（阻断 `extra_headers` 覆写 `Content-Encoding` 帧头）；`Server` 支持入站 `Content-Encoding: lz4` / `x-lz4` 有界解压与出站 `Accept-Encoding: lz4` JSON 响应压缩协商。

- **`v1.63.0` 出站有界 LZ4 转入站 SSE 增量流式调用、对象参数预检与 `100 Continue` 零重放加固**：在 `encode_rpc_request_checked`（HTTP `Client` 与 `StdioClient` 共享）中强制校验非空 `params_json` 为合法 JSON 对象；阻断 `extra_headers` 覆写 `Host`、`Content-Encoding`、`Content-Length`、`Transfer-Encoding`、`Mcp-Session-Id` 及流式模式下的 `Accept-Encoding`；全路径切换至 `transport.is_retriable_http_client_err` 杜绝 `100 Continue` 半截响应跨连接重放；并在 `mcp/compress.xu` 导出 `MAX_MCP_STREAM_EVENTS = 4096`、`Client.rpc_call_stream_lz4(method, params_json, on_event)` 与 `Client.call_tool_stream_lz4(name, arguments_json, on_event)`。

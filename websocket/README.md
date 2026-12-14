# packages/websocket

Xu 语言原生 WebSocket（`ws://` 与 `wss://`）客户端与无锁连接池驱动包，严格遵循 RFC 6455 规范。

## 特性

- **标准 HTTP Upgrade 握手与防注入**：支持 `Sec-WebSocket-Key` 动态协商、`Sec-WebSocket-Accept`（SHA-1 + Base64）安全校验、自定义请求头与子协议协商，并严格拦截 `DialOptions` / `Origin` / 子协议中的 CRLF 头部注入字符（`validate_dial_options`）；
- **RFC 6455 全格式帧与边界安全**：在 `ws://` 与 `wss://` 路径统一校验非零 `RSV1..3` 位、保留 opcode、分片或超 `125` 字节控制帧（消除超大 `PING` 反射放大）、非法 `1` 字节 `CLOSE` 负载、64 位扩展长度高位溢出与非最小长度编码，单帧与分片重组消息上限 `16 MiB`（`MAX_FRAME_BYTES`），并在任何帧协议错误或异常 EOF 时立即关闭底层连接；
- **双向 mTLS 与超时透传**：`WsClient` 与 `WsPool` 统一提供 `set_tls_pem`、`set_insecure_skip_verify`、`set_timeout_ns` 与 `timeout_ns`；
- **双栈无锁连接池 `WsPool`**：`ws://` 与 `wss://` 共享无锁元数据与时间戳通道（兼容遗留 `idle` fd 通道并统一强制校验 `is_closed()` 与借出探活），支持 `dup()`、`idle_count()`、`is_closed()`、`set_idle_ttl_ns`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow`、`ping_on_borrow()`（借出前 Ping/Pong 探活）、`ping()`、空闲断连单次透明重拨以及 `close()` 后防重拨防泄漏保护。

## 快速使用

```xu
websocket #github.com/xulang-org/packages/websocket

$p := websocket.open_pool("ws://127.0.0.1:8080/ws", 8)
p.set_idle_ttl_ns(30000000000)
p.set_ping_on_borrow(true)
p.set_timeout_ns(10000000000)

echoed := p.echo_text("Hello WebSocket!") >>>
p.close()
```

- **`v1.47.0` 分片流、控制帧防洪与连接池容量边界**：`read_message`/`read_message_secure` 与 `read_text`/`read_text_secure` 强制执行 `MAX_FRAGMENT_FRAMES = 4096`、`MAX_INTERLEAVED_CONTROL_FRAMES = 256` 与 `MAX_SKIPPED_MESSAGES = 64`（越界立即关闭连接），`open_pool` 自动钳制 `max_idle <= 4096` 防通道预分配 OOM。

- **`v1.50.0` 握手与帧总截止时间预算、RFC 6455 线级状态码/UTF-8 严格校验与池化协议违规防重放**：拆分 `utf8_validate.xu` 与 `client_msg.xu`（全包单文件严格低于 500 行），为 `ws://` 与 `wss://` 握手及完整帧读取引入墙钟总截止时间与 Darwin `SO_NOSIGPIPE`，严格校验 `101` 响应的 `Upgrade: websocket`、`Connection: Upgrade` 与未请求 `Sec-WebSocket-Protocol`；新增 `is_valid_ws_close_code`（拦截 `1005`/`1006`/`1015` 等线级非法状态码并以 `1002` 关闭）与 `is_valid_ws_utf8`（RFC 3629 严格 UTF-8 校验，拦截过长编码与 UTF-16 代理项并以 `CLOSE_INVALID_PAYLOAD = 1007` 关闭）；`WsPool` 导出 `acquire_plain_ex`/`acquire_secure_ex` 并通过 `is_ws_retriable_io_err` 确保仅在半开 I/O 闪断时单次重拨，协议错误立即断连不重拨。
- **`v1.58.0` 双栈有界 LZ4 二进制帧收发与防解压炸弹驱逐**：新增 `websocket/compress.xu`（保持 `pool.xu` 491 行低于 500 行门禁），导出 `ENCODING_LZ4`、`compress_payload_lz4` 与 `decompress_payload_lz4_limit`，为 `WsClient` 补齐明文与 `wss://` mTLS 路径的 `send_lz4` / `read_lz4_limit` / `read_lz4` / `send_lz4_secure` / `read_lz4_secure_limit` / `read_lz4_secure`，并在 `WsPool` 上提供双栈 `roundtrip_lz4_limit` 与 `echo_lz4`（借池前校验负载与输出预算，收到超限或损坏 LZ4 二进制帧时立即关闭驱逐底层连接且绝不重放）。
- **`v1.61.0` 借用连接截断/损坏 LZ4 响应帧禁重放加固**：在 `utf8_validate.xu` 的 `is_ws_retriable_io_err` 中显式排除 `"lz4"`、`"truncated"`、`"too short"`、`"mismatch"` 与 `"decompress"`，确保 `WsPool.roundtrip_lz4_limit` / `echo_lz4` 在已发送业务帧后若收到截断或损坏的 LZ4 二进制响应帧时立即淘汰连接报错，绝不触发跨连接静默重拨重放。

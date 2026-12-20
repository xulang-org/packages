# gRPC & HTTP/2 Native Driver for Xu

Xu 语言gRPC 远程过程调用客户端与 HTTP/2 连接池接口。

## 特性

- **原生 HTTP/2 协议与 RFC 7540 帧状态机校验**：支持 Client Preface、SETTINGS 协商握手、PING/ACK 保持、HEADERS 帧与 DATA 帧交互，统一强制单帧上限（`MAX_H2_FRAME_BYTES = 16384`）与控制帧洪泛上限（`MAX_H2_CONTROL_FRAMES = 512`），严格拦截流 `0` 数据/头部帧、非零长 `SETTINGS ACK`、畸形 `PING` / `WINDOW_UPDATE`（含 0 增量） / `RST_STREAM` / `GOAWAY`、无前置未完结 `HEADERS` 的孤立 `CONTINUATION`、缺失 `END_STREAM` 的尾部 `HEADERS` 及 `:path` / `metadata` CRLF/NUL 注入。
- **Protocol Buffers 编解码与边界防护**：内置高效 Varint、Tag、String、Bytes、Int 与 Fixed32/Fixed64 字段编解码器，严格拦截超过 10 字节或截断的畸形 Varint 以及负长度嵌套字段。
- **gRPC 消息帧打包与有界解压**：支持 5 字节消息头（压缩位 + 4 字节大端长度）、出站消息长度校验与基于 `transport.gunzip_limit`（`MAX_GRPC_MESSAGE_BYTES = 16777216`）的流式防 Gzip 炸弹解压。
- **一元与流式调用**：支持 Unary、Server Stream、Client Stream、Bidi Stream（含 HTTP/2 初始流窗口上限保护）、Gzip 压缩与健康检查（`health_check`）。
- **双模多流连接池**：`grpc.Pool` 同时内置 `PlainPool`（`grpc://`）与 `TlsPool`（`grpcs://` / `https://`），在单条 HTTP/2 连接上按 `stream_id = 1, 3, 5...` 无锁复用多路 RPC 流，全部三个池类型均提供空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、HTTP/2 流 `0` `FRAME_PING` 借出探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()` 与 `close()`，非零业务 `grpc-status` 保持多流连接复用而协议帧失步立即淘汰连接。

## 快速使用

```xu
grpc #github.com/xulang-org/packages/grpc

fn main() {
    $p := grpc.open_pool("127.0.0.1:9000", 5)
    defer p.close()

    // 构造 Protobuf 请求 (field 1 string: "Xu Language")
    req := grpc.encode_string_field(1, "Xu Language")

    // 发起 gRPC Unary RPC 调用
    resp := p.call_unary("/grpcbin.GRPCBin/DummyUnary", req) >>> (err) {
        println("gRPC error: " + err.msg())
        <<
    }
    println("Response payload bytes: " + str(resp.payload.len))
}
```

## 当前传输范围与 TLS / mTLS

- 支持明文 HTTP/2（h2c prior knowledge，`grpc://`）与 TLS HTTP/2（`grpcs://` / `https://`），统一支持 Unary、Server Stream、Client Stream、Bidi Stream、`grpc-encoding: gzip` 压缩以及标准健康检查（`health_check`）。
- 每次调用读取完整 DATA 消息及 HPACK trailers；`Response.status` 来自 `grpc-status`，非零状态由调用方处理。
- HPACK 支持静态表、literal 与 Huffman；通过 `HEADER_TABLE_SIZE=0` 禁用动态表。支持 CONTINUATION、PADDED 和 PING/SETTINGS ACK。
- `grpc.Pool` 同时管理明文 `PlainPool` 与加密 `TlsPool`，在单条 HTTP/2 连接上按奇数 `stream_id = 1, 3, 5...` 复用多路 RPC 流，并支持 `set_tls_pem` 配置自定义 CA 与客户端双向 mTLS 证书、`dup()` 跨协程共享、`idle_count()` 与 `close()` 完整生命周期回收。

- **`v1.48.0` HTTP/2 CONTINUATION 帧泛洪防御**：导出 `MAX_H2_CONTINUATION_FRAMES = 32`，在明文/TLS 一元调用（`call_unary_on_fd`/`call_unary_on_tls`）与双向流（`call_stream_on_fd`/`call_stream_on_tls`）四条路径同步拦截超上限或零负载无 `END_HEADERS` 的 `CONTINUATION` 泛洪攻击。

- **`v1.50.0` HTTP/2 全帧总截止时间、空 `DATA` 帧洪泛阻断、RFC 7540 `SETTINGS` 校验与连接池预校验重拨**：新增 `deadline_guard.xu` 并扩展 `pool_dual.xu`，为 `GrpcClient`、`PlainPool`、`TlsPool` 与 `Pool` 补齐 `timeout_ns`/`set_timeout_ns` 与 Darwin `SO_NOSIGPIPE`；新增 `validate_h2_settings_payload` 校验 `SETTINGS_ENABLE_PUSH`、`SETTINGS_INITIAL_WINDOW_SIZE` 与 `SETTINGS_MAX_FRAME_SIZE` 合法范围，在明文与 mTLS 一元/流式四条路径通过 `MAX_H2_EMPTY_DATA_FRAMES = 64` 与 `MAX_H2_DATA_FRAMES = 16384` 阻断 0 字节 `DATA` 帧死循环洪泛；`PlainPool` 与 `TlsPool` 导出 `get_ex`，在借用会话前完成路径/头部/窗口预校验（调用方错误参数零会话损耗），并在响应前半开闪断（`is_grpc_retriable_stale_err`）时执行单次安全重拨。

- **`v1.57.0` 双向有界 LZ4 gRPC 消息帧编解码与四端 `call_unary_lz4`**：`proto.xu` 接入 `#compress/lz4` 与 `transport.lz4_decompress_limit`，新增 `ENCODING_LZ4 = "lz4"`、`normalize_grpc_encoding`、`build_grpc_message_lz4`、`build_grpc_message_compressed` 与自定义预算限流解码 `decode_grpc_message_limit`；HTTP/2 请求头默认宣告 `grpc-accept-encoding: gzip, lz4` 并支持 `CallOptions.encoding = "lz4"` / `lz4_call_options()`，为 `GrpcClient`、`PlainPool`、`TlsPool` 与双模 `Pool` 统一新增 `call_unary_lz4` 并覆盖流式 LZ4 帧编解码。

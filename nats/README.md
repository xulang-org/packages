# xu-nats (NATS Cloud-Native Messaging Driver for Xu)

`packages/nats` 是为 Xu 语言构建的高性能、纯原生 NATS 与 JetStream 消息队列驱动包，通过 `xu.xun` 外部包机制引入。

## 特性

- **零依赖纯原生与严格帧边界防护**：纯 Xu 实现 NATS 文本流协议、`INFO ` 握手校验、CONNECT 鉴权（Token / 用户名密码）、Headers（`HPUB`/`HMSG` `NATS/1.0` 头部校验）与 `PING/PONG` 保活；内置增量 `find_crlf_from` 扫描、无 CRLF 行长上限（`MAX_NATS_LINE_BYTES = 65536`）、载荷与缓冲区上限（`MAX_NATS_PAYLOAD_BYTES = 16777216`、`MAX_NATS_BUF_BYTES = 16781312`）、控制帧循环上限（`MAX_NATS_CTRL_LINES = 256`）、出站 `subject`/`reply_to`/`headers` 注入拦截与严格尾部 `\r\n` 校验；
- **全消息模式与连接状态可观测**：支持 Pub/Sub 广播、Queue Group 负载均衡订阅、Request-Reply 同步调用及 JetStream 发布确认，`Client`、`TlsClient` 与 `TlsNatsClient` 统一提供 `is_closed()` 并在协议失步时通过 `abort_conn()` 立即关闭连接并清空污染缓冲；
- **双模无锁连接池与业务错误隔离**：提供明文 `nats.Pool`（`new_pool` / `new_pool_auth`，支持 `seed_fd`）与加密 `nats.TlsPool`（`new_tls_pool` / `new_tls_pool_token` / `new_tls_pool_auth`，支持 `set_tls_pem` 双向 mTLS 与 `seed_conn`），统一支持空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 `PING/PONG` 探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()` 与 `close()`，在 JetStream 业务错误或同步 `-ERR` 下保留健康连接而在失步断连时立即淘汰。

## 安装与使用

在项目 `xu.xun` 中声明：

```yaml
module: my_project
require:
  "github.com/xulang-org/packages": file:../packages
```

在源文件中使用：

```xu
@main

nats #github.com/xulang-org/packages/nats

fn main() int {
    $nc := nats.connect("127.0.0.1:4222") >>>
    sub := nc.subscribe("orders.new") >>>
    nc.publish("orders.new", "{\"order_id\": 1001, \"item\": \"Xu Book\"}") >>>
    msg := nc.next_msg() >>>
    println("Received on [" + msg.subject + "]: " + msg.data)
    _ := sub
    nc.close()
    << 0
}
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 以及无锁并发会话池 `new_tls_pool`（搭配 `set_tls_pem` 配置自定义根证书与客户端双向 mTLS 证书）。TLS 握手或认证失败均直接返回错误，不会回退到明文。

## `v1.49.0` 压缩载荷防护、`_INBOX` 订阅生命周期与双池闪断重拨

- 新增 `MAX_NATS_DECOMPRESSED_BYTES = 16777216`、`MAX_NATS_HEADERS = 256`、`compress_payload`、`decompress_payload_limit` 与识别 `Content-Encoding` 头的 `decompress_header_msg_limit`，防御 Gzip/Zstd 解压炸弹与头部条目膨胀。
- 在 `request` 与 `request_headers`（含新增 `TlsNatsClient.unsubscribe_after` / `TlsNatsClient.request_headers` / `Pool.request_headers` / `TlsPool.request_headers`）中立即发送 `UNSUB sid 1` 自动注销一次性 `_INBOX` 订阅，并在收到 `-ERR` 时立即调用 `abort_conn()` 杜绝污染连接回池；同时为 `Pool` 与 `TlsPool` 全量操作补齐陈旧空闲套接字闪断单次重拨。

## `v1.55.0` 有界 LZ4 压缩发布与 `HeaderMessage` 自动限流解压

- 接入 `#compress/lz4` 与 `transport.lz4_decompress_limit`，新增 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 编码常量，扩展 `compress_payload`、`decompress_payload_limit` 与 `decompress_header_msg_limit` 支持 `"lz4"` / `"x-lz4"` 逐块预算限流编解码（严格受 `MAX_NATS_DECOMPRESSED_BYTES = 16 MiB` 或调用方 `max_bytes` 保护）。
- 为 `Client`、`TlsNatsClient`、`Pool` 与 `TlsPool` 四端统一补齐 `publish_compressed` 与 `publish_lz4`，自动携带 `Content-Encoding: lz4` 头部并复用双池陈旧空闲套接字写前闪断单次重拨。

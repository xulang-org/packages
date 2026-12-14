# RabbitMQ Native Driver for Xu Language

AMQP 0-9-1 compliant native protocol driver and dual-mode connection pool for RabbitMQ.

## Features
- **AMQP 0-9-1 Protocol**: Handshake (`Connection.Start`, `Tune`, `Open`), Publisher Confirms, QoS, and Channel Lifecycle
- **Exchanges & Queues**: `declare_exchange`, `declare_queue`, `bind_queue`
- **Publish & Consume**: `publish`, `publish_props`, `get`, `get_delivery`, `basic_consume`, `next_delivery`, `basic_ack`, `basic_nack`
- **Wire Bounds & Desync Protection**: Enforces signed frame length bounds (`MAX_AMQP_FRAME_BYTES = 16 MiB`), reassembled body bounds (`MAX_AMQP_BODY_BYTES = 64 MiB`) and exact body-chunk overshoot checks, bounded heartbeat skipping (`MAX_AMQP_HEARTBEAT_SKIP`), `Client.is_closed()` / `TlsClient.is_closed()`, structured `Connection.Close` / `Channel.Close` reply-code decoding across plaintext and TLS, and immediate socket closure on framing desync or mid-frame EOF
- **Dual-Mode Lock-Free Pools**: Plaintext `rabbitmq.Pool` (`open_pool` / `new_pool`, with `seed_fd`) and encrypted `rabbitmq.TlsPool` (`new_tls_pool` / `new_tls_pool_auth`, with `set_tls_pem` mTLS and `seed_conn`), both providing `set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired` idle TTL eviction, non-mutating AMQP 0-9-1 `Channel.Flow`->`Channel.Flow-Ok` `set_ping_on_borrow` / `ping_on_borrow` / `ping()` liveness probing, `is_closed()`, `idle_count()`, `dup()`, and `close()`

## Quick Start

```xu
rabbitmq #github.com/xulang-org/packages/rabbitmq

fn main() {
    $client := rabbitmq.open("127.0.0.1", 5672, "guest", "guest", "/") >>> (err) {
        println("Connect failed: " + err.msg())
        <<
    }

    client.declare_queue("orders", false)
    client.publish("", "orders", "{\"order_id\": 1024}")
    msg := client.get("orders", true)
    println("Received: " + msg)
    client.close()
}
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 以及无锁 AMQPS 会话池 `new_tls_pool`（搭配 `set_tls_pem` 配置自定义 CA 与客户端双向 mTLS 证书），自动完成 AMQP 0-9-1 协议握手与虚拟主机打开，绝不回退到明文。

## `v1.49.0` 压缩消息体、跨信道串帧防御与双池闪断重拨

- 新增 `MAX_AMQP_DECOMPRESSED_BYTES = 67108864`、`MAX_AMQP_HEADERS = 256`、`validate_amqp_shortstr`、`validate_amqp_headers`、`validate_publish_properties`、`compress_delivery_payload` 与 `decompress_delivery_limit`，在 `Delivery` 与 `DecodedProps` 中透传 `content_encoding`，并为 `TlsClient` 与 `TlsPool` 补齐 `publish_props`。
- 在多帧消息体重组阶段严格校验 AMQP `channel == ch_id`，拦截跨信道帧交织污染并立即断开失步连接；同时为明文 `Pool` 与 `TlsPool` 全量操作支持陈旧空闲连接弱网闪断自动淘汰与单次重拨。

## `v1.55.0` 独立 `compress.xu` 模块与四端有界 LZ4 消息体编解码

- 独立拆分 `rabbitmq/compress.xu`，接入 `#compress/lz4` 与 `transport.lz4_decompress_limit`，新增 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compressed_publish_properties`，使 `compress_delivery_payload` 与 `decompress_delivery_limit` 原生支持 `"lz4"` / `"x-lz4"` 有界编解码并拦截超限 LZ4 解压炸弹。
- 为 `Client`、`TlsClient`、`Pool` 与 `TlsPool` 四端补齐 `publish_compressed` 与 `publish_lz4`，自动写入 AMQP Basic 属性 `content-encoding: lz4`。

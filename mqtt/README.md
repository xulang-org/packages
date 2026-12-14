# xu-mqtt (MQTT 3.1.1 IoT & Messaging Driver for Xu)

`packages/mqtt` 是为 Xu 语言构建的高性能、纯二进制报文格式的 MQTT 3.1.1 协议驱动库，通过 `xu.xun` 外部包机制引入。

## 特性

- **零依赖纯二进制实现**：纯 Xu 实现 MQTT 变长剩余长度与固定/可变报头封包；
- **全会话生命周期与认证**：支持 `CONNECT`（含用户名/密码、KeepAlive 与 Last Will 遗嘱消息）、`CONNACK` 校验、`PINGREQ` / `PINGRESP` 探活与 `DISCONNECT` 优雅断开；
- **多级 QoS 发布与订阅**：支持 QoS 0、QoS 1（`PUBACK`）、QoS 2（`PUBREC`/`PUBREL`/`PUBCOMP`）及 `SUBSCRIBE` / `UNSUBSCRIBE`；
- **协议帧边界与异常断连防护**：在明文 `Client` 与 `TlsMqttClient` 中统一校验出站 UTF-8 字段 `65535` 字节上限与报文 `MAX_PACKET_BYTES`（`16 MiB`）上限防止 16 位长度截断，拒绝保留包类型、非最小编码 varlen、非法 `PUBLISH QoS 3` 与 `QoS > 0` 零 Packet ID，限制等待控制帧跳过次数（自动应答穿插 `PINGREQ` 并识别服务端 `DISCONNECT`），提供 `is_closed()` 并在协议违规或断连时立即关闭底层套接字；
- **双模无锁连接池**：提供明文 `mqtt.Pool`（`new_pool` / `new_pool_auth`，支持 `seed_fd`）与加密 `mqtt.TlsPool`（`new_tls_pool` / `new_tls_pool_auth`，支持 `set_tls_pem` 双向 mTLS 与 `seed_conn`），统一提供空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 `PINGREQ/PINGRESP` 探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()` 与 `close()`。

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

mqtt #github.com/xulang-org/packages/mqtt

fn main() int {
    $client := mqtt.open("127.0.0.1:1883", "xu_iot_node_1") >>>
    if client.ping() {
        println("Broker online")
    }
    client.subscribe("sensor/temperature", 0) >>>
    client.publish("sensor/temperature", "{\"temp\": 23.5, \"unit\": \"C\"}", 1) >>>
    client.disconnect()
    << 0
}
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 以及无锁 MQTTS 会话池 `new_tls_pool` / `new_tls_pool_auth`（搭配 `set_tls_pem` 配置自定义根证书与设备双向 mTLS 证书），关闭时在锁外发送 `DISCONNECT` 并安全回收套接字。

## `v1.49.0` 发布主题通配符拦截、有界压缩与双池闪断重拨

- 新增 `MAX_DECOMPRESSED_BYTES = 16777216`、`MAX_SUBSCRIBE_TOPICS = 256`、`validate_publish_topic`（严格拦截空串、NUL 及 `+`/`#` 通配符发布主题防止 Broker 强制踢线）、`compress_payload` 与 `decompress_payload_limit`。
- 在 `next_message` 消费循环中自动应答穿插的 `PINGREQ`（回写 `PINGRESP`）并识别 `DISCONNECT`，同时为明文 `Pool` 与 `TlsPool` 全量操作支持陈旧空闲连接弱网闪断单次重拨。

## `v1.55.0` 四端有界 LZ4 遥测载荷压缩发布与防炸弹解压

- 接入 `#compress/lz4` 与 `transport.lz4_decompress_limit`，新增 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`，扩展 `compress_payload` 与 `decompress_payload_limit` 支持 `"lz4"` / `"x-lz4"` 有界编解码（超出 `max_bytes` 或 `MAX_DECOMPRESSED_BYTES = 16 MiB` 立即中止解压）。
- 为 `Client`、`TlsMqttClient`、`Pool` 与 `TlsPool` 四端补齐带 `validate_publish_topic` 前置通配符校验的 `publish_compressed` 与 `publish_lz4`。

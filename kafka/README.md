# Apache Kafka Driver for Xu

`packages/kafka` 是专为 Xu 语言设计的原生 Apache Kafka 分布式流处理与消息队列客户端，纯 Xu 实现 Kafka 二进制协议，无需 C 库（如 librdkafka）或 JNI 包装。

## 特性

- **纯原生实现、帧边界与畸形批次防护**：基于 TCP/TLS Socket、Big-Endian 二进制协议、`#hash/crc32` Castagnoli CRC32C 强校验与有界 Gzip/Zstd 多批次累计解压上限（`MAX_KAFKA_FRAME_BYTES = 67108864`、`MAX_KAFKA_DECOMPRESSED_BYTES = 67108864`、`MAX_KAFKA_STR_BYTES = 32767`），严格校验 `round_trip` 响应 `correlation_id`、RecordBatch v2 `magic == 2`、非零 CRC32C 及 Metadata/Admin/SASL 数组计数剩余字节边界，并在帧失步或 I/O 异常时立即关闭连接。
- **生产、消费与 SASL 认证**：支持单条/批量消息生产（`produce`、`produce_key_value`、`produce_batch`）、偏移量拉取（`fetch`、`fetch_records`）、Consumer Group 协调、SASL/PLAIN 认证以及探活/元数据发现（`ping`、`metadata`），明文 `Client` 与 `TlsClient` 均提供 `is_closed()`。
- **双模无锁连接池与业务错误隔离**：明文 `kafka.Pool`（`open_pool` / `new_pool` / `new_pool_sasl_plain`）与加密 `kafka.TlsPool`（`new_tls_pool` / `new_tls_pool_sasl_plain`）统一提供空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 `ApiVersions` 探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()`、`close()`（支持 `seed_fd` / `seed_conn`），精确区分帧失步淘汰与 Broker 业务错误码（连接仍同步可安全归还池复用），所有套接字关闭严格在锁外执行。

## 快速上手

```xu
kafka #github.com/xulang-org/packages/kafka

fn main() {
    pool := kafka.open_pool("127.0.0.1:9092", "my-app", 5)
    $client := pool.get() >>> (err) {
        pool.close()
        <<
    }
    _ := client.ping()
    pool.put(client)
    pool.close()
}
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 单连接握手，以及无锁并发 `new_tls_pool` / `new_tls_pool_sasl_plain`（配合 `set_tls_pem` 配置自定义根证书与客户端双向 mTLS 证书）持久化复用 TLS 会话，证书或 SASL 校验失败直接报错，不会回退到明文。

## `v1.49.0` 压缩批次预算与弱网重拨加固

- 新增 `MAX_KAFKA_BATCH_RECORDS = 262144`、`MAX_KAFKA_RECORD_HEADERS = 1024`、`decompress_records_payload_limit`、`parse_fetch_records_limit` 与严格校验截断/尾随残余的 `parse_fetch_records_strict`，对多批次 Gzip/Zstd 载荷按剩余内存预算 `rem_budget` 实时限流防解压炸弹。
- 为 `TlsClient` 与 `TlsPool` 补齐 `produce_compressed`，为 `Client`、`TlsClient`、`Pool`、`TlsPool` 四端统一提供受限内存预算拉取 `fetch_records_limit`，并在 `Pool` 与 `TlsPool` 全量操作上支持陈旧空闲套接字弱网闪断自动淘汰与单次重拨。

## `v1.54.0`（面向 Xu `0.18.2`）RecordBatch v2 LZ4 压缩支持

- 新增 `COMPRESSION_LZ4 = 3`，在 `build_record_batch_compressed`、`build_record_batch_multi_compressed`、`produce_compressed`、`produce_batch_compressed` 与 `decompress_records_payload_limit` / `fetch_records_limit` 全链路接入 Xu `0.18.2` `#compress/lz4` 与 `transport.lz4_decompress_limit` 有界解压，并共享原生 ARM64/SSE4.2 Castagnoli CRC32C 硬件加速。

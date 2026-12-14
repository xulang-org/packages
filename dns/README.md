# packages/dns

Xu 语言原生 DNS（RFC 1035 TCP DNS 与 RFC 7858 DNS-over-TLS / DoT）解析器与双模无锁连接池驱动包。

## 特性

- **原生二进制报文编解码与严格边界校验**：支持 12 字节头部打包、兼容根域 `"."` 的 `validate_domain`（拦截控制字符、空白、空内部标号、> 63 字节标号与 > 253 字节域名）、报文长度边界（`MIN_DNS_PACKET_BYTES = 12`..`MAX_DNS_PACKET_BYTES = 65535`）、资源记录总数上限（`MAX_DNS_RR_COUNT = 4096`）、响应标志位 `QR == 1` 强校验、指向 12 字节头部的非法压缩指针（`ptr < 12`）与自指环路拦截，以及非截断（`TC == 0`）报文中的残缺 Question/RR/RDATA 拒绝；
- **多记录类型与统一随机事务校验**：统一 `resolve_a` 与通用 `query` 路径走随机 `tx_id` 校验，支持 `A`、`AAAA`、`CNAME`、`TXT`、`MX`、`SRV`、`NS` 等常用 DNS 资源记录查询，`Client` 与 `TlsClient` 均提供 `is_closed()`；
- **双模无锁连接池与 RCODE 隔离**：提供 TCP 明文 `DnsPool`（`pool` / `open_pool`，支持 `seed_fd`）与 DNS-over-TLS（端口 853）`TlsPool`（`new_tls_pool`，支持 `set_tls_pem` 双向 mTLS 与 `seed_conn`），统一提供空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出根域 `NS` 事务 ID 校验探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()` 与 `close()`，在合法 `NXDOMAIN` 等 `RCODE` 响应下保留同步连接而在 `tx_id` 失步或畸形报文时立即断连淘汰。

## 快速使用

```xu
dns #github.com/xulang-org/packages/dns

$p := dns.pool("127.0.0.1:5353", 5)
ips := p.resolve_a("example.com") >>>
for ip in ips {
    println("Resolved IP: " + ip)
}
p.close()
```

## DNS-over-TLS (DoT) 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 以及无锁 DoT 会话池 `new_tls_pool(endpoint, max_idle)`（搭配 `set_tls_pem` 配置自定义 CA 与客户端双向 mTLS 证书），在同一持久化 TLS 会话上复用 2 字节长度前缀 DNS 帧查询。

- **`v1.51.0` 已知 RR RDATA 严格边界校验、TCP/DoT 全帧墙钟总截止时间与双池半开闪断重拨**：新增 `decode_rr_data_checked`，在兼容 EDNS0 `OPT = 41` 等扩展记录的同时严格校验 `A`（4 字节）、`AAAA`（16 字节）、`CNAME`/`NS`/`PTR`、`TXT`（逐字符串长度不越界 `rdlen`）、`MX`、`SRV` 与 `SOA` 记录的 RDATA 长度与域名压缩指针边界；补齐默认超时 `DEFAULT_DNS_TIMEOUT_NS = 5000000000` 与单调墙钟全帧读写截止时间（阻断慢速逐字节滴灌），在借用空闲连接前前置执行 `validate_domain`，并为 `DnsPool`（`checkout_fd_ex`）与 `TlsPool`（`get_ex`）补齐半开陈旧连接单次安全重拨（`is_dns_retriable_stale_err`）。

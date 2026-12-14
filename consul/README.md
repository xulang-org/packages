# Consul Service Discovery & KV Native Driver for Xu Language

Native client and dual-mode connection pool for HashiCorp Consul service mesh, distributed locking, and key-value configuration center.

## Features
- **KV & Prefix Store with Path-Traversal Defense**: `put_kv`, `get_kv`, `delete_kv`, `get_kv_pair`, `list_kv`, `put_kv_cas`, `delete_kv_prefix`, and `watch_kv` with `MAX_KV_KEY_BYTES = 1024`, `MAX_KV_VALUE_BYTES = 16 MiB`, and strict rejection of `.` / `..`, `?`, `#`, `\`, `%00`/`%2f`/`%5c`, and control characters in KV keys
- **Service Registration & Health Discovery**: `register_service`, `register_service_with_check`, `deregister_service`, `discover_service`, and `healthy_services` with URL path-segment and port (`0..65535`) validation
- **Distributed Sessions & Locks**: `create_session`, `renew_session`, `destroy_session`, `acquire_kv_lock`, and `release_kv_lock`
- **Dual-Mode Connection Pool, `Client.is_closed()` Anti-Redial Latch, Borrow Probe & Retry**: Reusable HTTP/1.1 Keep-Alive pooling for both `http://` and `https://` endpoints with `Client.is_closed()` and `Pool.is_closed()` (blocking post-close plaintext TCP and TLS re-dials), `idle_count()`, `set_idle_ttl_ns()`, `evict_expired()`, `set_ping_on_borrow()`, `ping_on_borrow()`, `probe_http()`, `ping()`, `set_timeout_ns()`, and `set_max_retries()`

## Quick Start

```xu
consul #github.com/xulang-org/packages/consul

fn main() {
    $pool := consul.open_pool("http://127.0.0.1:8500", "", 8)
    pool.set_idle_ttl_ns(30000000000)
    pool.set_ping_on_borrow(true)
    pool.set_max_retries(2)

    pool.put_kv("app/config/timeout", "30s")
    val := pool.get_kv("app/config/timeout") >>> (err) {
        pool.close()
        <<
    }
    println("Config: " + val)

    pool.register_service("order-1", "order-service", "127.0.0.1", 8080)
    pool.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **构造与共享**：使用 `new_pool` / `open_pool` 创建池，`p.dup()` 复制客户端配置并共享底层连接池、空闲 TTL、探活、超时重试与关闭状态。
- **借出探活、陈旧连接恢复与退避重试**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出明文或 TLS 空闲连接时发送 `HEAD /v1/status/leader` 无副作用校验，支持 `probe_http()` 与 `ping()`）；对端已关闭的陈旧明文连接自动单次重拨，并支持通过 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 配置超时及 HTTP `429`/`5xx` 指数退避重试。
- **空闲 TTL 驱逐**：通过 `set_idle_ttl_ns(ttl_ns)` 与 `idle_ttl_ns()` 管理空闲存活阈值，借出时惰性驱逐超时连接，也可调用 `evict_expired()` 主动批量清理明文与 TLS 过期空闲连接（所有套接字关闭均在通道临界区外执行）。
- **关闭一致性**：`close()` 幂等且同时排空明文与 TLS 空闲连接；`is_closed()` 为 `true` 后，所有明文与 `https://` 方法均立即拒绝执行（布尔方法返回 `false`，抛错方法返回 `consul: pool is closed`），不会在关闭后静默重建 TLS 连接池。

## TLS 与双向 mTLS

支持 `http://` 与 `https://` 端点。HTTPS 默认启用系统根证书校验与 SNI（可通过 `set_tls_server_name` 覆盖），可通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义 CA 与客户端双向 mTLS 证书；TLS 会话按端点与证书指纹在 `transport.PoolCache` 中安全复用。

- **`v1.51.0` 明文墙钟总截止时间、业务拒绝无损连接复用、非瞬态错误防重放与畸形响应显式报错**：明文 `request_on_fd` 接入 `transport.roundtrip_fd_limit_timeout`（单调墙钟截止时间与有界 `gzip`/`zstd` 解压），新增 `consul_should_retry_resp` 阻止半截响应、超限或 TLS 错误触发非幂等请求重放；修复 `Pool` 布尔变更方法（`put_kv`、`put_kv_cas`、`acquire_kv_lock`、`release_kv_lock`、`renew_session` 等）在收到合法 HTTP `200 "false"` 业务拒绝时误销毁连接或触发重拨的问题；新增 `parse_kv_pairs_checked` 并在 `get_kv_pair`、`list_kv`、`watch_kv` 与 `healthy_services` 中对 HTTP `200` 损坏 JSON 或非法 Base64 显式报错。
- **`v1.58.0` 出入站有界 LZ4 压缩编解码与 CAS 防重放隔离**：新增 `consul/compress.xu`，明文与 HTTPS mTLS 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_consul_payload`，并在 `Client` 与 `Pool` 上补齐 `request_compressed`、`put_kv_compressed` / `put_kv_lz4`、`put_kv_cas_lz4` 与 `register_service_lz4`（借连接前执行键路径段、端口与负载上限校验，区分幂等 `put_kv`/`register_service` 陈旧连接自动故障切换与 `?cas=` 条件写入写后 EOF 绝不重放）。

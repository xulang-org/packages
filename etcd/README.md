# Xu etcd v3 原生分布式配置与协调驱动 (etcd v3 Driver)

`packages/etcd` 是为 Xu 语言编写的高性能 etcd v3 云原生分布式键值存储与微服务协调客户端驱动。

## 特性

- **纯原生依赖**：基于 etcd v3 官方 HTTP/JSON gRPC-Gateway 接口与 Xu 标准库 `#encoding/base64`、`json.ArenaDoc` 零树解析，无需 CGo 或外部 protobuf 编译器。
- **KV、前缀、CAS 事务与输入边界门禁**：支持 `put`、`get` / `Pool.get_key`、`get_prefix`、`delete`、`delete_prefix`、`exists`、`compare_and_swap`、`put_if_absent` 与 `txn_raw`（`/v3/kv/txn`，内置 `MAX_REQUEST_BODY_BYTES = 16 MiB` 请求体上限、非空键校验、`txn_raw` JSON 对象结构验证及正数 `lease_id`/`ttl_seconds` 门禁）。
- **租约管理与鉴权**：支持 `authenticate`（Basic Token 交换）、`new_pool_token`、分布式租约授予（`lease_grant`）、带租约写入（`put_with_lease`）、续约（`lease_keepalive`）、剩余寿命（`lease_ttl`）与撤销（`lease_revoke`）。
- **双模无锁连接池、`Client.is_closed()` 关闭防重拨门闩、借出探活与空闲 TTL 驱逐**：`etcd.Client` 与 `etcd.Pool` 同时支持 `http://` 与 `https://` 且统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨），完整具备 `idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 引入依赖

在项目的 `xu.xun` 中声明：

```xun
require:
  "github.com/xulang-org/packages": file:../../packages
```

## 快速使用

```xu
etcd #github.com/xulang-org/packages/etcd

fn main() {
    $p := etcd.open_pool("http://127.0.0.1:2379", 8)
    p.set_idle_ttl_ns(30000000000)
    p.set_ping_on_borrow(true)
    p.set_max_retries(2)

    p.put("/config/app/title", "Xu High-Performance Service") >>>
    val := p.get_key("/config/app/title") >>> (err) {
        println("读取失败: " + err.msg())
        p.close()
        <<
    }
    println("配置值: " + val)

    lease_id := p.lease_grant(30) >>> (err) {
        p.close()
        <<
    }
    p.put_with_lease("/services/node-1", "127.0.0.1:8080", lease_id)
    p.delete("/config/app/title")
    p.lease_revoke(lease_id)
    p.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **构造与共享**：通过 `new_pool`、`open_pool` 或 `new_pool_token` 创建连接池；`p.dup()` 克隆配置字符串并共享底层套接字池、TTL、探活、超时重试配置与关闭状态。
- **无副作用借出探活与陈旧连接恢复**：开启 `set_ping_on_borrow(true)` 后，借出空闲明文或 TLS 连接时自动发送 `HEAD /health` 探活（支持手动调用 `probe_http()` 与 `ping()`）；即使未开启借出探活，遇到对端提前关闭的陈旧明文空闲连接也会自动销毁并单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 对传输错误、HTTP `429` 与 `5xx` 执行指数退避重试。
- **空闲 TTL 驱逐**：默认启用 `transport.DEFAULT_IDLE_TTL_NS` 空闲超时；可通过 `set_idle_ttl_ns(ttl_ns)` 动态调整，借出时惰性剔除过期连接，也可随时调用 `evict_expired()` 主动批量回收过期空闲连接（所有底层 `conn_close` 均在锁外执行）。
- **关闭一致性**：`close()` 幂等可重复调用，`is_closed()` 实时反映关闭状态。关闭后明文与 `https://` 业务方法均立即拒绝请求（布尔方法返回 `false`，抛错方法返回 `etcd: pool is closed`），绝不静默重建 `PoolCache` 或重拨新连接；在途借出连接在归还时自动关闭。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 基于 Xu `crypto/tls` 默认校验服务端证书链与主机名（SNI，可通过 `set_tls_server_name` 覆盖），并可通过 `Client.set_tls_pem` / `Pool.set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义根证书与客户端双向 mTLS 证书，握手后的 TLS 1.2/1.3 会话在 `PoolCache` 中安全池化复用。

- **`v1.51.0` 明文墙钟总截止时间、全方法半开闪断重拨、非瞬态错误防重放与畸形 JSON/Base64 显式报错**：拆分 `pool_ops.xu`，明文 `request_on_fd` 全面切换至 `transport.roundtrip_fd_limit_timeout`（Darwin `SO_NOSIGPIPE`、单调墙钟截止时间、16 MiB 响应上限与有界 `gzip`/`zstd` 解压）；新增 `etcd_should_retry_resp` 将 `max_retries` 严格限制于瞬态传输错误与 HTTP `429`/`5xx`（杜绝半截响应、超限或 TLS 错误重放非幂等写操作），为 `Pool` 全量 KV/CAS/事务与租约方法补齐半开陈旧连接单次重拨，并通过 `etcd_json_b64_checked` 对 HTTP `200` 响应中的损坏 JSON 与非法 Base64 显式抛错。
- **`v1.58.0` 出入站有界 LZ4 压缩编解码与 CAS/事务防重放隔离**：新增 `etcd/compress.xu`，明文与 HTTPS mTLS 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_etcd_payload`，并在 `Client` 与 `Pool` 上补齐 `request_compressed` / `request_lz4`、`put_compressed` / `put_lz4`、`put_with_lease_lz4`、`txn_raw_lz4` 与 `compare_and_swap_lz4`（借连接前完成非空键与 JSON 结构校验，区分幂等 `put` 陈旧连接自动故障切换与 `txn` / CAS 写后 EOF 绝不重放）。

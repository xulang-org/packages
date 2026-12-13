# Nacos Native Driver for Xu

Xu 语言官方原生 Alibaba Nacos 驱动，提供微服务动态服务注册与发现（Naming Service）以及分布式配置中心（Config Service）功能。

## 特性

- **服务发现与注册 (Naming Service)**：支持实例注册（`register_instance`）、心跳续约（`send_heartbeat` / `send_beat`，内置端口 `1..65535` 与有限浮点 `weight` JSON 防注入校验）、优雅下线（`deregister_instance`）及实例列表/健康节点查询（`list_instances`、`list_healthy_instances`）。
- **动态配置中心与鉴权 (Config & Auth)**：支持 `login` 获取 `accessToken`、`new_pool_token`、配置发布（`publish_config`，内置 `MAX_CONFIG_BYTES = 16 MiB` 与 `data_id`/`group` 标识符防控制字符校验）、精准读取（`get_config`）与删除（`remove_config`）。
- **双模无锁连接池、`Client.is_closed()` 关闭防重拨门闩、借出探活与空闲 TTL 驱逐**：`nacos.Client` 与 `nacos.Pool` 同时支持 `http://` 与 `https://` Keep-Alive 连接复用，统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。
- **纯 Xu 原生实现**：基于 `json.ArenaDoc` 零树解析与标准库网络原语，无需 Java/C 动态链接库。

## 快速使用

```xu
nacos #github.com/xulang-org/packages/nacos

fn main() {
    $p := nacos.open_pool("http://127.0.0.1:8848", "public", 5)
    p.set_idle_ttl_ns(30000000000)
    p.set_ping_on_borrow(true)
    p.set_max_retries(2)

    p.register_instance("order-service", "127.0.0.1", 8080, "DEFAULT_GROUP")
    p.publish_config("application.yaml", "DEFAULT_GROUP", "server:\n  port: 8080\n")

    cfg := p.get_config("application.yaml", "DEFAULT_GROUP") >>> (err) {
        println("Config not found")
        p.close()
        <<
    }
    println("Config: " + cfg)
    p.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **构造与共享**：使用 `new_pool`、`open_pool` 或 `new_pool_token` 创建池；`p.dup()` 克隆配置并共享底层连接、TTL、探活、超时重试与关闭状态。
- **借出探活与退避重试**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出空闲连接时自动发送 `HEAD /nacos/v1/console/health/liveness` 探活，支持 `probe_http()` 与 `ping()`）；遇到陈旧明文空闲 fd 自动单次重拨，并支持 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries`（对网络错误、HTTP `429` 与 `5xx` 指数退避重试）。
- **空闲 TTL 驱逐**：支持 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 对明文套接字和 TLS 会话执行惰性与主动过期回收，所有底层 `conn_close` 均在通道锁外完成。
- **关闭一致性**：`close()` 幂等关闭全部空闲连接并将 `is_closed()` 置为 `true`；关闭后 `http://` 与 `https://` 调用均立即拒绝（布尔方法返回 `false`，抛错方法返回 `nacos: pool is closed`），不会在关闭后重新拨号。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认执行根证书链与 SNI 校验（可通过 `set_tls_server_name` 覆盖），并支持通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义 CA 与客户端双向 mTLS 证书，TLS 会话通过 `transport.PoolCache` 持久复用。

- **`v1.51.0` 帧头覆写拦截、`Pool.timeout_ns` 全链路透传、非瞬态错误防重放与畸形响应显式报错**：拆分 `pool_ops.xu`，明文 `request_on_fd` 全面切换至 `transport.roundtrip_fd_limit_timeout`（单调墙钟截止时间与有界 `gzip`/`zstd` 解压），禁止 `extra_headers` 覆写 `Host`/`Content-Length`/`Transfer-Encoding`/`Connection` 等 HTTP 帧头；通过 `client_copy` 将 `Pool.timeout_ns` 完整透传至长轮询 `listen_config` 及全部明文/HTTPS 操作；新增 `nacos_should_retry_resp` 防止非瞬态错误触发重放，修复布尔方法在 HTTP `200 "false"` 或 `403` 时误销毁连接的问题，并在 `list_instances` 收到损坏 HTTP `200` JSON 时显式抛错。
- **`v1.58.0` 出入站有界 LZ4 配置发布压缩与连接池故障切换**：新增 `nacos/compress.xu`，明文与 HTTPS mTLS 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_nacos_payload`，并在 `Client` 与 `Pool` 上补齐 `request_compressed`、`publish_config_compressed` / `publish_config_lz4` 与 `publish_config_typed_lz4`（拦截 `extra_headers` 覆写 `Content-Encoding` 并在借连接前完成 `data_id`/`group` 及 `MAX_CONFIG_BYTES` 校验）。

# Prometheus Native Metrics Driver for Xu Language

Native Prometheus metrics collection, formatting, registry, and Pushgateway client & dual-mode connection pool for Xu applications.

## Features
- **Metric Types & Cardinality Safety**: `Counter`, `Gauge`, `Histogram`, and `Summary` with multidimensional label dimensions, exposition newline/CR injection sanitization, and per-metric cardinality cap (`MAX_METRIC_SERIES = 16384`, `set_max_series`, `dropped_series`)
- **Registry**: Concurrent collection (`dup()`), sample grouping, and standard exposition formatting
- **Pushgateway Path-Segment Safety & Bounds**: HTTP/1.1 & HTTPS/mTLS metric pushing (`MAX_PUSH_BODY_BYTES = 16 MiB`) with `Pusher.is_closed()` anti-redial latch, strict `job` and `grouping_labels` URL segment traversal/control-char validation, timeout, and `429`/`5xx` exponential backoff retry
- **Dual-Mode Connection Pool & Borrow Liveness**: Socket/TLS reuse with `is_closed()`, `set_idle_ttl_ns()`, `evict_expired()`, `set_ping_on_borrow()` (`HEAD /-/healthy`), `probe_http()`, `ping()`, `set_timeout_ns()`, `set_max_retries()`, and multi-connection concurrency

## Quick Start

```xu
prometheus #github.com/xulang-org/packages/prometheus

fn main() {
    $reg := prometheus.new_registry()

    $http_requests := prometheus.new_counter("http_requests_total", "Total incoming HTTP requests")
    http_requests.inc_labels([
        prometheus.Label{name: "method", value: "GET"},
        prometheus.Label{name: "handler", value: "/api/v1/users"}
    ], 10)

    reg.register_counter(http_requests)

    output := reg.gather()
    println(output)
}
```

## 连接池生命周期、借出探活与超时退避重试

- **构造与并发共享**：使用 `new_pool` / `open_pool` 创建连接池，支持 `set_auth_header` 与 `p.dup()` 跨协程共享连接池、空闲 TTL、探活、超时重试及关闭状态。
- **借出探活与退避重试**：开启 `set_ping_on_borrow(true)` 后，借出空闲明文或 TLS 连接时自动发送 `HEAD /-/healthy` 探活（支持 `probe_http()` 与 `ping()`）；对端已断开的陈旧明文连接自动单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 对传输故障、HTTP `429` 与 `5xx` 执行指数退避重试。
- **空闲 TTL 驱逐**：支持通过 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 惰性或主动驱逐过期空闲明文套接字与 TLS 会话（所有底层 `conn_close` 严格在通道锁外执行）。
- **关闭一致性**：`close()` 幂等排空明文与 TLS 空闲连接；`is_closed()` 为 `true` 后，`push_metrics` / `ping` 在明文与 `https://` 模式下均立即返回 `false`，绝不在关闭后静默重建 `PoolCache` 或重拨连接。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验系统根证书与 SNI（可通过 `set_tls_server_name` 覆盖），并支持通过 `Pusher.set_tls_pem` / `Pool.set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义根证书与客户端双向 mTLS 证书，TLS 会话通过 `transport.PoolCache` 安全池化复用。

- **`v1.47.0` Registry 生命周期与有界 `/metrics` 服务端**：`Registry` 支持 `MAX_REGISTRY_METRICS = 4096`、同名指标去重更新、`is_closed()`/`close()`/`clear()`/`set_max_metrics()`/`metric_count()`/`dropped_metrics()`，`set_max_series` 钳制上界且 `Summary` 过滤 `Inf`/`NaN`；`serve_metrics_conn`/`serve_metrics_once`/`serve_metrics` 采用 `transport.read_inbound_http_request` 64 KiB 头部上限与超时保护（支持 `GET`/`HEAD` 及 `405`/`404` 响应）。

- **`v1.51.0` 桶/分位数与标签去重防护、`+-Inf` 防 `NaN`、`/metrics` 慢消费者写超时及连接池前置参数隔离**：新增 `MAX_HISTOGRAM_BUCKETS = 256` 与 `MAX_SUMMARY_QUANTILES = 32`，在 `sort_labels_filtered` 中对重复标签名去重并在 `Histogram`/`Summary` 中自动剥离保留的 `"le"` / `"quantile"` 标签，同时在 `Histogram.observe_labels` 与 `Gauge.add_labels` 中忽略 `+-Inf` 以杜绝 `_sum` 退化为 `NaN`；`Registry` `/metrics` 服务端接入 `transport.write_inbound_all_deadline` 与 `write_inbound_http_response_timeout` 防止停滞慢消费者永久挂起工作协程；`Pusher` 与 `Pool` 明文传输切换至 `transport.roundtrip_fd_limit_timeout`，在借用空闲套接字前前置校验路径与 `auth_header`（修复非法 `auth_header` 耗尽空闲连接或死循环重拨问题），并为 `Pool` 补齐 `push_replace_metrics` 与 `delete_job`。

- **`v1.54.0`（面向 Xu `0.18.2`）`Histogram`/`Summary` 与标签 `pdqsort` 加速**：`histogram_summary.xu` 与 `metric.xu` 全面切换至标准库 `sort.f64s` 与 `sort.pdq_slice_func`，将 4096 样本滑窗分位数与多维标签排序从手写 $O(N^2)$ 插入排序升级为 $O(N \log N)$ 原生排序。

- **`v1.57.0` Pushgateway 出站有界 LZ4 压缩推送与 `/metrics` 抓取端 LZ4 响应协商**：新增 `prometheus/compress.xu`，升级 `Accept-Encoding: gzip, zstd, lz4`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_metrics_body`，为 `Pusher` 与 `Pool` 新增 `push_compressed`、`push_lz4`、`push_replace_compressed`、`push_replace_lz4`、`push_metrics_lz4` 与 `push_replace_metrics_lz4`（借用前校验 `job`/标签/`auth_header`，严格区分幂等 `PUT` 陈旧连接切换与累加 `POST` 写后防重放），并在 `Registry` `/metrics` 抓取服务端支持 `Accept-Encoding: lz4` 压缩输出。

# InfluxDB 2.x Driver for Xu

`packages/influxdb` 是专为 Xu 语言设计的原生 InfluxDB 2.x 时序数据库驱动与双模连接池库，无需依赖外部 C 库，直接支持 InfluxDB v2 HTTP/HTTPS REST API。

## 特性

- **Line Protocol 有限浮点安全与精度控制**：提供 `Point` 结构体与 `O(N)` 线性批量构建器，支持 `write_point`、`write_points`、`write_points_precision`（严格校验精度为 `ns`/`us`/`ms`/`s`）、`write_line`、`write_raw`（内置 `MAX_WRITE_BODY_BYTES = 64 MiB` 上限）及按时间区间删除 `delete_data`，在 `add_field_f64` / `add_field_float` 与 `to_line` 入口拦截 `NaN`/`+Inf`/`-Inf`、空 measurement 及零字段数据点。
- **Flux 查询与记录解析**：支持 `query_flux` 获取 Annotated CSV，以及 `query_flux_records` 直接解析结构化 `[]FluxRecord`。
- **双模无锁连接池、`Client.is_closed()` 关闭防重拨门闩、借出探活与退避重试**：`influxdb.Client` 与 `influxdb.Pool`（`open_pool` / `open_pool_client` / `new_pool`）同时池化 `http://` 与 `https://` Keep-Alive 连接，统一提供 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 快速上手

```xu
influxdb #github.com/xulang-org/packages/influxdb

fn main() {
    $pool := influxdb.open_pool(
        "http://127.0.0.1:8086",
        "my-super-secret-token",
        "xu-org",
        "xu-bucket",
        8
    )
    pool.set_idle_ttl_ns(30000000000)
    pool.set_ping_on_borrow(true)
    pool.set_max_retries(2)

    $pt := influxdb.new_point("cpu_metrics")
    pt.add_tag("host", "server-01")
    pt.add_field_float("usage_user", "12.35")
    pt.add_field_int("cores", 8)

    pool.write_point(pt) >>> (err) {
        pool.close()
        <<
    }

    flux := "from(bucket: \"xu-bucket\") |> range(start: -1h)"
    records := pool.query_flux_records(flux) >>> (err) {
        pool.close()
        <<
    }
    println("Records: " + str(records.len))
    pool.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **借出探活与陈旧连接恢复**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出空闲明文或 TLS 连接时自动发送 `HEAD /ping` 校验存活，支持 `probe_http()` 与 `ping()`）；遇到陈旧明文空闲套接字自动淘汰并单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 支持网络错误及 HTTP `429`/`5xx` 指数退避重试。
- **空闲 TTL 驱逐**：支持 `set_idle_ttl_ns(ttl_ns)` 与 `evict_expired()` 统一管理明文套接字与 `transport.PoolCache` TLS 会话的过期驱逐，所有套接字关闭均在通道临界区外执行。
- **关闭一致性**：`close()` 幂等可重复调用；关闭后 `is_closed()` 返回 `true`，明文与 `https://` 业务方法立即返回 `influxdb: pool is closed`，不会在关闭后静默重建 `PoolCache` 重拨。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认执行证书链与 SNI 校验（可通过 `set_tls_server_name` 覆盖），并可通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义根证书与客户端双向 mTLS 证书，TLS 会话通过 `transport.PoolCache` 安全池化复用。

## `v1.49.0` 明文 HTTP 压缩限流、Gzip 批量写入与 Flux CSV 流式解析

- 在明文 HTTP `request_on_fd_limit` 中接入 `Accept-Encoding: gzip, zstd` 与 `transport.read_response_fd_limit` 有界解压防炸弹。
- 新增 `Content-Encoding: gzip` 批量写入 `Client.write_raw_gzip` / `Pool.write_raw_gzip`、无需一次性构造全量 `[]FluxRecord` 的增量流式解析 `parse_flux_csv_stream` 与 `Pool.query_flux_stream`，并在 `Pool` 全量方法补齐陈旧空闲套接字闪断单次重拨。

## `v1.53.0` 单调墙钟截止时间、无时间戳写后防重放与 Flux CSV 内嵌错误拦截

- 明文 HTTP `request_on_fd_limit` 全面接入 `transport.roundtrip_fd_limit_timeout` 单调墙钟截止时间往返，并通过 `influx_should_retry_resp` 与 `influx_lines_have_explicit_ts` 区分显式带时间戳的幂等点与服务端打戳写入，确保无时间戳 `write_line`/`write_raw`/`write_raw_gzip`/`write_points` 在写后读 EOF 时绝不重放产生重复采样点。
- `Pool` 全方法执行借用前 `Point`/精度/`delete_data` 时间窗与 Flux 非空预检，HTTP `4xx` 业务拒绝无损保留 Keep-Alive 连接；`parse_flux_csv_checked` 与 `parse_flux_csv_stream` 严格拦截未闭合 CSV 引号、列数不匹配、非法 `table` 索引以及 HTTP `200` 内嵌 `,error,reference` 运行时错误表。

## `v1.56.0` 行协议出站有界 LZ4 批量压缩写入

- 明文与 HTTPS 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`，并在 `compress_stream.xu` 中新增 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_write_body`。
- 为 `Client` 与 `Pool` 新增 `write_raw_compressed`、`write_raw_lz4` 与 `write_lines_lz4`（保留 `write_raw_gzip` 兼容），借连接前完成空负载与长度预检，显式时间戳幂等批次支持陈旧连接重拨，无时间戳批次严格限制仅写前断连重拨。

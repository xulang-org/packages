# Xu ClickHouse 原生分析型数据库驱动 (ClickHouse OLAP Driver)

`packages/clickhouse` 是为 Xu 语言编写的高性能 ClickHouse 分析型数据库（OLAP）原生 HTTP/HTTPS 驱动与双模连接池。

## 特性

- **纯原生依赖**：基于 Xu 标准库 HTTP/1.1 Keep-Alive、`transport` 压缩解压（`gzip`/`zstd`）与 `json.ArenaDoc` 实现，无需 CGo 或外部动态库。
- **丰富 SQL 查询、表名防注入校验与高吞吐批量写入**：支持 `exec`、`query`、`query_tsv`、参数化查询 `query_params`、结构化 `query_json` / `query_json_each_row` 以及线性 `O(N)` 组装的批量写入 `insert`、`insert_tsv`、`insert_json_each_row`（内置 `MAX_QUERY_BODY_BYTES = 64 MiB`、`[A-Za-z_][A-Za-z0-9_]*` / `db.table` 表标识符校验防止 `INSERT INTO` SQL 注入，以及 `insert_json_each_row` 逐行 JSON 对象结构校验）。
- **双模连接池、`Client.is_closed()` 关闭防重拨门闩、借出探活与退避重试**：`clickhouse.Client` 与 `clickhouse.Pool`（`open_pool` / `new_pool`）同时池化 `http://` 明文连接与 `https://` TLS/mTLS 会话，统一支持 `is_closed()`（关闭后明文 TCP 与 TLS 均立即拒绝重拨）、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 引入依赖

在项目的 `xu.xun` 中声明：

```xun
require:
  "github.com/xulang-org/packages": file:../../packages
```

## 快速使用

```xu
clickhouse #github.com/xulang-org/packages/clickhouse

fn main() {
    $pool := clickhouse.open_pool("http://127.0.0.1:8123", "default", "", "default", 8)
    pool.set_idle_ttl_ns(30000000000)
    pool.set_ping_on_borrow(true)
    pool.set_max_retries(2)

    pool.exec("CREATE TABLE IF NOT EXISTS demo (id UInt64, val Float64) ENGINE = Memory") >>> (err) {
        pool.close()
        <<
    }
    pool.insert_tsv("demo", [["1", "10.5"], ["2", "20.8"]]) >>> (err) {
        pool.close()
        <<
    }
    rows := pool.query_tsv("SELECT count(), avg(val) FROM demo") >>> (err) {
        pool.close()
        <<
    }
    println("Rows: " + str(rows.len))
    pool.close()
}
```

## 连接池生命周期、借出探活与超时退避重试

- **借出探活与退避重试**：支持 `set_ping_on_borrow(true)` / `ping_on_borrow()`（借出明文或 TLS 空闲连接时发送 `HEAD /ping` 无副作用探活，支持 `probe_http()` 与 `ping()`）；对端提前断开的陈旧明文连接自动单次重拨，配合 `set_timeout_ns` / `timeout_ns` 与 `set_max_retries` / `max_retries` 支持传输错误、HTTP `429` 与 `5xx` 指数退避重试。
- **空闲 TTL 驱逐**：通过 `set_idle_ttl_ns(ttl_ns)` 配置空闲存活时间，借出时惰性剔除过期连接，也可调用 `evict_expired()` 主动批量回收明文与 TLS 过期连接（底层 `conn_close` 严格在锁外执行）。
- **关闭一致性**：`close()` 幂等关闭明文与 TLS 空闲连接；`is_closed()` 置位后，所有业务方法（含 `https://` 路径）立即返回 `clickhouse: pool is closed`，杜绝关闭后静默重连。

## TLS 与双向 mTLS

同时支持 `http://` 与 `https://` 端点。HTTPS 默认校验系统根证书与 SNI（可通过 `set_tls_server_name` 覆盖），并支持通过 `set_tls_pem(root_ca_pem, cert_pem, key_pem, insecure_skip_verify)` 配置自定义 CA 与双向 mTLS 客户端证书，TLS 会话在 `transport.PoolCache` 中持久池化复用。

## `v1.49.0` 明文 HTTP 压缩限流、Gzip 出站写入与流式 TSV 解析

- 在明文 HTTP `request_on_fd_limit` 中接入 `Accept-Encoding: gzip, zstd` 与 `transport.read_response_fd_limit` 有界解压防炸弹，并在 `probe_head_at` 统一使用有界响应解码防止池化残留字节串包。
- 新增出站 Gzip 压缩写入 `Client.exec_gzip` / `Pool.exec_gzip`、零全表数组物化逐行流式解析 `parse_tsv_stream` 与 `Pool.query_tsv_stream`，同时在 `Pool` 全量查询与写入路径补齐陈旧空闲套接字闪断单次重拨。

## `v1.53.0` 单调墙钟截止时间、写后防重放隔离与 HTTP `200` 损坏 JSON 拦截

- 明文 HTTP `request_on_fd_limit` 与 `probe_head_at` 全面切换至 `transport.roundtrip_fd_limit_timeout` 单调墙钟截止时间往返，HTTPS 出站请求头补充 `validate_outbound_http_head` 校验，并通过 `ch_should_retry_resp` 防止半截响应、超限或证书错误触发非幂等 SQL 重放。
- `Pool` 全方法补齐借用前 SQL 长度、表标识符与 `JSONEachRow` 对象预校验（异常参数不触碰空闲连接），HTTP `4xx` 语法/查询错误无损归还 Keep-Alive 套接字，只读 `SELECT`/`SHOW`/`DESCRIBE`/`EXPLAIN`/`WITH` 允许半开闪断单次重拨而变更写入（`exec`/`exec_gzip`/`insert_json_each_row`/`insert_tsv`）严格限制为仅写前断连重拨；同时 `query_json` 与 `query_json_each_row` 对 HTTP `200` 缺失 `meta`/`data` 数组或非对象行显式报错。

## `v1.55.0` 出入站 HTTP 有界 LZ4 压缩查询与写入

- 明文 HTTP 与 HTTPS mTLS 请求头统一升级为 `Accept-Encoding: gzip, zstd, lz4`（配合 `transport.decompress_body` 对响应 `Content-Encoding: lz4` / `x-lz4` 执行逐块上限解压），并在 `stream_compress.xu` 中新增 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_query_body`。
- 为 `Client` 与 `Pool` 新增出站压缩方法 `exec_compressed`、`exec_lz4`、`query_compressed` 与 `query_lz4`（保留 `exec_gzip` 兼容），严格延续借用前 SQL 长度预检、只读查询半开闪断单次重拨以及变更语句写后断连绝不重放的边界语义。

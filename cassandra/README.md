# Cassandra & ScyllaDB Native Driver for Xu

Xu 语言官方原生 Apache Cassandra 与 ScyllaDB 宽列分布式数据库驱动，基于 CQL Binary Protocol v4 二进制协议实现。

## 特性

- **原生 CQL 二进制协议 (v4) 与帧头强校验**：实现 `STARTUP`、`AUTH_RESPONSE`（`PasswordAuthenticator`）、`QUERY`、`PREPARE`、`EXECUTE`、`BATCH`、`RESULT`、`ERROR` 编解码，统一校验响应帧版本位（`0x83..0x85`）、拒绝未协商压缩标志位、校验 `stream` ID 一致性并实施有符号帧长与短串上限（`MAX_CQL_FRAME_BYTES = 16777216`、`MAX_CQL_SHORT_BYTES = 65535`）。
- **结构化查询、预编译与大行数分配防护**：支持 `execute`、`query_rows`、参数绑定与批量原子语句，`decode_rows_result` 严格拦截负单元长度（`< -2`）、零列非零行与截断大行数响应包的内存分配放大，`Client` 与 `TlsClient` 均提供 `is_closed()` 并在短写/帧失步时立即关闭连接。
- **双模无锁连接池与同步错误复用**：明文 `cassandra.Pool`（`open_pool` / `new_pool` / `new_pool_auth`）与加密 `cassandra.TlsPool`（`new_tls_pool` / `new_tls_pool_auth`）统一支持空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 CQL v4 `OPTIONS`->`SUPPORTED` 无副作用探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()`、`close()`（支持 `seed_fd` / `seed_conn`），在帧完整消费的 `OPCODE_ERROR` 业务错误下保留健康连接复用，在帧失步或断连时立即淘汰。

## 快速使用

```xu
cassandra #github.com/xulang-org/packages/cassandra

fn main() {
    $p := cassandra.open_pool("127.0.0.1:9042", "", 5)
    defer p.close()

    p.execute("CREATE KEYSPACE IF NOT EXISTS test_xu WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};")
    p.execute("CREATE TABLE IF NOT EXISTS test_xu.users (id int PRIMARY KEY, name text);")
    p.execute("INSERT INTO test_xu.users (id, name) VALUES (1, 'Alice');")
    res := p.execute("SELECT * FROM test_xu.users WHERE id = 1;")
    println("Query: " + res)
}
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 以及无锁并发会话池 `new_tls_pool` / `new_tls_pool_auth`（搭配 `set_tls_pem` 配置自定义 CA 与客户端双向 mTLS 证书），在复用前自动完成 CQL v4 `STARTUP` 握手与可选密码认证。

## `v1.49.0` 受限内存分页流与双池闪断单次重拨

- 为 `cassandra.Pool` 与 `cassandra.TlsPool` 新增 `query_paged_stream(cql, consistency, page_size, max_pages, on_page)`，按页流式拉取并在消费完每一页后即可丢弃页缓冲；内置最大页数预算与“空页且 `paging_state` 不推进”死循环检测。
- 在明文 `Pool` 与 `TlsPool` 全量查询、预编译与批量操作上支持陈旧空闲连接弱网闪断自动淘汰与单次重拨。

## `v1.53.0` CQLv4 累计单调墙钟截止时间、借用前预检与双池写后防重放隔离

- 新增 `DEFAULT_CQL_TIMEOUT_NS = 10s`、`connect_timeout`、`*_on_fd_timeout`、`tls_connect_config_timeout` 及 `TlsClient`/`Pool`/`TlsPool` 的 `set_timeout_ns`/`timeout_ns`，为明文（Darwin `SO_NOSIGPIPE`）与 mTLS CQLv4 帧读写施加累计单调墙钟截止时间，并对未协商压缩标记（`flags & 1`）、流 ID 错配或长度越界帧立即 `abort_conn()` 淘汰失步套接字。
- 新增 `is_cql_readonly_stmt`、`validate_cql_batch_args`、`is_cql_retriable_prewrite_err` 与 `is_cql_retriable_stale_read_err`：`Pool` 与 `TlsPool` 在借出连接前完成 CQL、分页预算与 Batch 参数预校验，服务端 `OPCODE_ERROR` 无损归还连接，只读 `SELECT`/`LIST` 与 `PREPARE` 支持半开闪断单次重拨，而 `INSERT`/`UPDATE`/`DELETE`/`BATCH`/`EXECUTE` 变更在写后读 EOF 时绝不重放。

## `v1.59.0` CQLv4 帧级与大值 Blob 四端有界 LZ4 压缩编解码（`compress.xu`、`tls_pool_compress.xu`）

- 新增 `FLAG_COMPRESSION = 1`、`COMPRESSION_LZ4 = "lz4"`、`ENCODING_LZ4 = "lz4"`、`build_startup_frame_lz4`、`compress_cql_body_lz4` / `decompress_cql_body_lz4_limit`（按 CQLv4 规范采用 4 字节大端 `uncompressed_len` + 有界 LZ4 流，校验 `out.len == uncompressed_len` 防伪造长度放大）、`build_frame_lz4` / `build_resp_frame_lz4` / `build_query_frame*_lz4` / `build_execute_frame_lz4` / `build_batch_frame_lz4` 以及大值参数辅助 `val_blob_lz4` / `decode_blob_lz4_limit`；同时保持普通未协商连接对 `flags & 1` 压缩帧的严格拒绝语义。
- 为 `Client`、`TlsClient`、`Pool`（`seed_fd_lz4`）与 `TlsPool`（`seed_conn_lz4`）四端补齐 `query_lz4_limit` / `query_lz4` / `execute_lz4` / `batch_lz4`，在超限解压炸弹或长度错配帧时立即 `abort_conn()` 淘汰连接且绝不重放变更语句。

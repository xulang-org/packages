# xu-postgres (PostgreSQL Driver for Xu)

`packages/postgres` 是为 Xu 语言构建的纯 Xu 实现的 PostgreSQL 协议驱动，独立于标准库存在，通过 `xu.xun` 的 `require:` 引入。

## 特性

- **纯 Xu 协议栈**：实现 PostgreSQL Wire Protocol 3.0 的查询和认证路径；
- **广泛认证支持**：内置 Trust、Cleartext、MD5 以及安全标准 SCRAM-SHA-256；
- **防 SQL 注入**：Extended Query Protocol（Parse / Bind / Execute / Sync），参数不拼装进 SQL；
- **标准驱动与连接池**：适配 `#database/sql/driver`，支持 DSN `connect_timeout` / `timeout` 超时参数解析、`connect(ctx)` 截止时间透传、`open_db`、`open_pool`、`open_pool_with_ttl`（配置 `max_idle_time_ns` 与 `max_lifetime_ns`），并在 `ping`/`exec`/`query`/`prepare`/`begin_tx`/`copy_*` 全路径发生断连、I/O 超时或 `ReadyForQuery` 前协议帧失步时立即销毁失效套接字并驱逐出连接池；
- **协议帧边界与超大负载防护**：执行有符号包长与 `DataRow` 字段长度校验、SCRAM 短帧与启动阶段报文步数上限保护、单帧 `16 MiB` 与查询/`COPY OUT` 累计 `64 MiB`（`MAX_PG_RESULT_BYTES`）内存上限，以及异步 `NotificationResponse` 队列 FIFO 有界上限（`1024` 条）；
- **无锁原生 `WirePool`**：提供多协程安全的 `new_wire_pool(dsn, max_idle)`（支持 `dup`、`idle_count`、`is_closed`、`set_idle_ttl_ns`、`idle_ttl_ns`、`set_ping_on_borrow`、`ping_on_borrow`、`set_timeout_ns`、`timeout_ns`、`evict_expired`、`seed_fd`、`ping`、`query_sql`、`exec_sql` 与超时/断连单次透明重拨）；
- **有界 `pgvector` 编解码与有限浮点校验**：提供 `vector_encode`、`vector_encode_f64`、`vector_encode_checked`、`vector_encode_f64_checked`、`vector_decode`（执行 `MAX_PGVECTOR_DIM = 65536` 维度上限保护并拒绝 `NaN`/`Inf` 畸形字面量）与 SQL 索引构建辅助；
- **直接连接**：`postgres.open(dsn)` 返回 `driver.Conn`，接收 `[]driver.NamedValue` 参数。

## 安装与引入

在你的项目 `xu.xun` 中声明：

```yaml
module: my_project
require:
  "github.com/xulang-org/packages": file:../packages
```

## 使用示例

### 配合 `#database/sql` 标准库使用

```xu
@main

#database/sql
postgres #github.com/xulang-org/packages/postgres

fn main() int {
    dsn := "postgres://postgres:postgres@127.0.0.1:5432/xu_demo?sslmode=disable"
    $db := sql.open(postgres.driver(), dsn)
    db.ping() >>> (err) {
        println(err.msg())
        << 1
    }

    db.exec("CREATE TABLE IF NOT EXISTS demo (id INT, name TEXT)") >>> (err) {
        println(err.msg())
        << 1
    }
    db.exec("INSERT INTO demo (id, name) VALUES ($$1, $$2)", 1, "Xu") >>> (err) {
        println(err.msg())
        << 1
    }

    $rows := db.query("SELECT id, name FROM demo") >>> (err) {
        println(err.msg())
        << 1
    }
    while rows.next() {
        cells := rows.take() >>> (err) {
            println(err.msg())
            << 1
        }
        println(str(cells[0] as int) + ": " + (cells[1] as string))
    }
    rows.close()
    db.close() >>> (err) {
        println(err.msg())
        << 1
    }
    << 0
}
```

## TLS

`sslmode=disable` 保持明文连接；`require`、`verify-ca` 和 `verify-full` 先完成 PostgreSQL SSLRequest，再在同一 TCP 连接上升级到 TLS。默认执行证书链和主机名校验；自签名根证书可通过 `sslrootcert=/absolute/path/ca.pem` 指定。证书错误、主机名错误和服务器拒绝升级都会使连接打开失败，不会回退到明文。

## 模块边界与迁移

数据库协议、认证、DSN 和 SQL 驱动实现统一位于本模块。通用连接池与事务管理由 `#database/sql` 提供，驱动契约由 `#database/sql/driver` 提供。标准库不再维护另一份 `postgres` 驱动。

从旧标准库路径 `#database/sql/postgres` 迁移时，在项目 `xu.xun` 声明上面的依赖，并将导入改为 `#github.com/xulang-org/packages/postgres`；`sql.open(postgres.driver(), dsn)` 的调用方式保持不变。

驱动使用根 packages 模块的版本，与 Xu 产品版本独立。

- **`v1.47.0` 脏事务自动回滚隔离与连接池容量钳制**：解析 `ReadyForQuery`（`Z`）事务状态指示符（`I`/`T`/`E`），在 `WirePool` 与 `PgConn.reset_session` 归还连接前对未提交或失败事务自动执行 `ROLLBACK`（回滚失败立即驱逐关闭套接字），并在 `open_pool`/`new_wire_pool` 中钳制 `MAX_POOL_OPEN_CONNS = 16384` 与 `MAX_POOL_IDLE_CONNS = 4096`。

- **`v1.49.0` `COPY TO` 增量流式导出与半开事务状态同步**：新增 `PgConn.copy_to_stream(query, on_chunk)` 按固定块增量消费 `COPY ... TO STDOUT` 数据而无需将整张结果表物化在内存中；在 `copy_from` 发送前校验单行上限与 SQL NUL 字节，在 `begin_tx` 中拦截重复嵌套开启事务，并在 SQL 执行异常返回 `ReadyForQuery`（`'T'`/`'E'`）后同步更新 `s.tx` 以保障连接池归还时必触发脏事务自动回滚。

- **`v1.53.0` 跨多帧单调墙钟截止时间、`SQLSTATE` 误判修复与 `WirePool` 写后防重放**：新增 `DEFAULT_PG_WIRE_TIMEOUT_NS = 10s`、`conn_from_fd_timeout`、`conn_from_tls` 与 `PgState.deadline_ns`，为明文（Darwin `SO_NOSIGPIPE`）与 TLS 多包 `RowDescription`/`DataRow`、命名预处理、`COPY` 及 `wait_notification` 全程施加累计单调墙钟截止时间；修复含 `"connection"` 字样的非 `FATAL`/`PANIC` 服务端 `SQLSTATE` 业务错误被误判为断连的问题，全路径前置拦截 SQL 内嵌 NUL 字节，并在 `WirePool` 中通过 `is_pg_readonly_sql` / `is_pg_prewrite_err` 严格隔离只读查询闪断重拨与 DML/写型 CTE 写后防重放。

- **`v1.54.0`（面向 Xu `0.18.2`）SCRAM-SHA-256 零十六进制往返认证**：`auth.xu` 与 `tlsauth.xu` 全面切换至 `hmac.sum256_bytes` 与 `sha256.sum256_bytes`，配合 Xu `0.18.2` 零分配预计算 Midstate `pbkdf2.key_sha256` 消除认证握手中间十六进制编解码开销。

- **`v1.60.0` `BYTEA` 大字段有界 LZ4 编解码、`COPY` 流式压缩与连接池读写辅助**：新增 `postgres/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`MAX_PG_LZ4_PACKET_BYTES = 16777216`、`MAX_PG_LZ4_BYTES = 67108864`、`compress_bytea_lz4`、`decompress_bytea_lz4_limit`、`encode_bytea_hex_lz4`（`\x<hex>` 线级十六进制格式）、`decode_bytea_hex_lz4_limit`（兼容 `OID 17` 二进制单元格、`encode(..., 'hex')` 文本与原始 LZ4 帧并拦截解压炸弹）、`bytea_sql_literal_lz4`、`bytea_param_lz4`，以及 `PgConn`（明文与 mTLS、`exec_bytea_lz4` / `query_bytea_lz4_limit` / `copy_from_bytea_lz4` / `copy_to_lz4_limit`）、无锁 `WirePool`（借用前 NUL/包长预校验、只读 `SELECT` 闪断重拨与 DML 写后防重放的 `exec_bytea_sql_lz4` / `query_bytea_lz4_limit`）与 `database/sql.DB`（`pool_exec_bytea_lz4` / `pool_query_bytea_lz4_limit`）全套有界 LZ4 读写接口。

- **`v1.63.0` `pgvector` 空向量与 `float32` 溢出拦截、检索条数上限与参数化 HNSW 索引 DDL**：在 `pgvector.xu` 导出 `MAX_PGVECTOR_SEARCH_LIMIT = 65536`、`MAX_PGVECTOR_HNSW_M = 128` 与 `MAX_PGVECTOR_EF_CONSTRUCTION = 2000`；在 `vector_encode_checked`、`vector_encode_f64_checked` 与 `vector_decode` 中拒绝空向量（`v.len == 0`）及超过 IEEE-754 `float32` 上限（如 `1e300`）的 `f64` 分量；在 `pgvector_search_sql` 强制执行 `limit <= MAX_PGVECTOR_SEARCH_LIMIT`；并新增带 `m` 与 `ef_construction` 边界校验的 `pgvector_create_hnsw_index_sql`。

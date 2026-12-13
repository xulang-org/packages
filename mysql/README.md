# xu-mysql (MySQL / MariaDB Driver for Xu)

`packages/mysql` 是为 Xu 语言生态打造的纯 Xu 实现的 MySQL / MariaDB 协议驱动包，符合标准库 `#database/sql/driver` 规范，通过 `xu.xun` 外部包机制引入。

## 特性

- **零依赖纯原生**：纯 Xu 原生实现 MySQL wire text protocol 与握手，无需 CGO 或 libmysqlclient；
- **标准数据库接口与池生命周期**：接入标准库 `#database/sql` 抽象体系（`sql.open(mysql.driver(), dsn)`、`open_pool`、`open_pool_with_ttl`），支持 DSN `connect_timeout` / `timeout` / `read_timeout` / `write_timeout` 解析与 `connect(ctx)` 截止时间透传，全路径断连、I/O 超时、畸形帧或结果集超界失步立即关闭底层句柄并防止脏连接回池；
- **解码边界与超大负载防护**：拒绝 64 位 length-encoded 负数/溢出长度（`0xFE` 高位溢出）、严格校验列定义与行尾部 `EOF` 包与冗余字节、处理 TLS 初始握手短读分片，并强制实施单包 `16 MiB - 1` 与单次结果集 `64 MiB`（`MAX_RESULT_BYTES`）累计内存上限；
- **动态任意数量参数绑定**：`database/sql` 与本驱动统一支持任意数量 `driver.NamedValue` 参数（含二进制 `COM_STMT_EXECUTE` 预编译协议）；
- **无锁原生 `WirePool`**：提供 `new_wire_pool(dsn, max_idle)`，支持 `COM_PING` 借出探活（`set_ping_on_borrow` / `ping_on_borrow`）、空闲 TTL 淘汰（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、超时配置（`set_timeout_ns` / `timeout_ns`）、超时与断连单次重拨以及 `COM_QUIT` 优雅回收；
- **认证支持**：完整支持 `mysql_native_password` 与 `caching_sha2_password` 密码握手认证；
- **数据库操作**：支持 CRUD、事务（`begin`/`commit`/`rollback`）、预编译语句（`prepare`）和连接探测（`ping`）；
- **丰富 DSN 格式**：支持 Go 风格 `user:pass@tcp(host:port)/db` 及标准 URL `mysql://user:pass@host:port/db`。

## 安装与使用

在你的项目 `xu.xun` 中声明：

```yaml
module: my_project
require:
  "github.com/xulang-org/packages": file:../packages
```

在源文件中使用：

```xu
@main

#database/sql
mysql #github.com/xulang-org/packages/mysql

fn main() int {
    dsn := "root:123456@tcp(127.0.0.1:3306)/my_db"
    $db := sql.open(mysql.driver(), dsn)
    db.ping() >>> (err) {
        println("Ping failed: " + err.msg())
        << 1
    }

    db.exec("INSERT INTO users (name, age) VALUES (?, ?)", "Ada", 25) >>> (err) {
        println(err.msg())
        << 1
    }

    $rows := db.query("SELECT id, name FROM users WHERE age >= ?", 18) >>> (err) {
        println(err.msg())
        << 1
    }
    while rows.next() {
        vals := rows.take() >>> (err) {
            println(err.msg())
            << 1
        }
        println(vals[1] as string)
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

DSN 的 `tls=true`、`tls=required` 或 `tls=verify` 会在 MySQL 初始握手后发送 `CLIENT_SSL` 请求，并在同一 TCP 连接上升级到 TLS；服务端不声明 TLS、握手失败、证书链或主机名校验失败都会使连接打开失败，不会回退到明文。`tlsrootcert=/absolute/path/ca.pem` 可指定自签名根证书。

## 模块边界与迁移

数据库协议、认证、DSN 和 SQL 驱动实现统一位于本模块。通用连接池与事务管理由 `#database/sql` 提供，驱动契约由 `#database/sql/driver` 提供。标准库不再维护另一份 `mysql` 驱动。

从旧标准库路径 `#database/sql/mysql` 迁移时，在项目 `xu.xun` 声明上面的依赖，并将导入改为 `#github.com/xulang-org/packages/mysql`；`sql.open(mysql.driver(), dsn)` 的调用方式保持不变。

驱动使用根 packages 模块的版本，与 Xu 产品版本独立。

- **`v1.47.0` 脏事务自动回滚隔离与连接池容量钳制**：解析 `OK_Packet` 与结果集 `EOF_Packet` 的 `status_flags`（`SERVER_STATUS_IN_TRANS`），在 `WirePool` 与 `MysqlConn.reset_session` 归还连接前自动回滚未提交事务（失败立即驱逐关闭套接字），并在 `open_pool`/`new_wire_pool` 中钳制 `MAX_POOL_OPEN_CONNS = 16384` 与 `MAX_POOL_IDLE_CONNS = 4096`。

- **`v1.49.0` `O(1)` 逐行流式查询与全路径事务标志同步**：新增 `WirePool.query_stream_sql(query, on_row)`（`stream_rows.xu`），在受限内存下按行增量回调并支持提前终止时安全排空剩余 `EOF_Packet` 或淘汰失步套接字；拦截 SQL NUL 字节与嵌套 `begin_tx`，并在 `exec`/`query`/`commit`/`rollback` 全路径同步 `SERVER_STATUS_IN_TRANS` 至 `s.tx`。

- **`v1.53.0` 跨包单调墙钟截止时间、`ERR_Packet` 误判修复与 `WirePool` 写后防重放**：新增 `DEFAULT_MYSQL_WIRE_TIMEOUT_NS = 10s`、`conn_from_fd_timeout`、`conn_from_tls` 与 `MysqlState.deadline_ns`，为明文（Darwin `SO_NOSIGPIPE`）与 TLS 多包结果集、`COM_STMT_PREPARE`、`COM_STMT_EXECUTE`（补齐二进制结果集末尾 `EOF_Packet` 事务状态提取）及 `query_stream_sql` 全程施加累计单调墙钟截止时间；修复含 `"connection"` 字样的服务端 `mysql: Error` 被误判为断连重拨的问题，借用前拦截 SQL NUL 字节，并在 `WirePool` 中通过 `is_mysql_readonly_sql` / `is_mysql_prewrite_err` 严格隔离只读查询闪断重拨与 DML 写后防重放。

- **`v1.60.0` `BLOB` / `LONGBLOB` 大字段有界 LZ4 编解码与连接池读写辅助**：新增 `mysql/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`MAX_MYSQL_LZ4_PACKET_BYTES = 16777215`、`MAX_MYSQL_LZ4_BYTES = 67108864`、`compress_blob_lz4`、`decompress_blob_lz4_limit`、`encode_blob_hex_lz4`、`blob_sql_literal_lz4`（`X'...'` 字面量）、`decode_blob_hex_lz4_limit`（兼容二进制 `BLOB` 单元格、`HEX(col)` 文本、`X'...'`/`0x...` 与原始 LZ4 帧并拦截解压炸弹）、`blob_param_lz4`，以及 `driver.Conn`（明文与 mTLS、`conn_exec_blob_lz4` / `conn_query_blob_lz4_limit`）、无锁 `WirePool`（借用前 NUL/包长预校验、只读 `SELECT` 闪断重拨与 DML 写后防重放的 `exec_blob_sql_lz4` / `query_blob_lz4_limit`）与 `database/sql.DB`（`pool_exec_blob_lz4` / `pool_query_blob_lz4_limit`）全套有界 LZ4 读写接口。

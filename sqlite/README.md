# SQLite 驱动

通过 `require:` 引入的 `#database/sql/driver` 适配器。每个连接持有一个原生 SQLite 数据库句柄，SQL 操作共享同一个数据库会话；`:memory:`、提交和回滚因此具有跨操作语义。

## 运行依赖与迁移

默认路径是纯 Xu 包 `sqlite_native`：运行时 `dlopen` 系统 `libsqlite3`（不再依赖 `sqlite.xulib` / `xu-c-1` 静态桥）。原生资源通过内部整数句柄管理，必须调用 `close` 释放数据库；它幂等可重复调用，并通过 `SqliteConn.is_closed()` 与 `SqliteStmt.is_closed()` 暴露显式关闭状态查询。

## DSN 查询参数、嵌入式低内存配置与上下文截止时间中断

- **DSN 参数透传与受限内存/闪存保护（`parse_dsn_options`、`embedded_low_memory_options`）**：
  - `sqlite.open("app.db?busy_timeout=3000&_journal_mode=WAL&_foreign_keys=on&_txlock=immediate")` 与 `file:...` URI 支持自动解析 `busy_timeout` / `_busy_timeout` / `timeout`、`_journal_mode=WAL`、`_foreign_keys` / `_fk`、`_txlock=immediate|exclusive` 以及 `_ro` / `mode=ro`；
  - 面向嵌入式 SoC 与移动端后台受限 RAM/Flash 场景，提供 `embedded_low_memory_options(cache_kb)` 预设及 `_cache_size` / `cache_size_kb`（`[0, 1048576]` KiB）、`_synchronous`（严格白名单 `off|normal|full|extra`）、`_temp_store`（严格白名单 `default|file|memory`）、`_mmap_size`（`[0, 2147483648]` B）与 `_journal_size_limit`（`[0, 2147483648]` B）校验，非法枚举或超界参数在建连期立即报错并自动关闭底层 `sqlite_native` 句柄（零泄漏）；
- **执行期 `context` 超时中断**：`SqliteConn` 与 `SqliteStmt` 的 `exec_context` / `query_context` 对携带 `deadline_ns` 的上下文自动动态收紧 `sqlite3_busy_timeout` 并启动截止时间监控协程调用 `sqlite_native.interrupt(handle)`，确保慢查询或行锁等待在截止时间到达时及时中断并统一返回 `"context deadline exceeded"`。

## 引入与使用

```xu
@main
sqlite #github.com/xulang-org/packages/sqlite
#database/sql/driver

fn main() int {
    conn := sqlite.open_with_options(":memory:", sqlite.embedded_low_memory_options(256))
    created := conn.exec("CREATE TABLE users (name TEXT)", []driver.NamedValue{})
    if created.err.len > 0 { conn.close()
        << 1 }
    conn.close()
    << 0
}
```

- **`v1.47.0` 低内存池化与原生脏事务回滚**：新增面向嵌入式与移动端的 `open_low_memory_pool(path, cache_size_kb, max_open, max_idle)`，钳制 `open_pool`/`open_pool_with_options` 容量上限（`MAX_POOL_OPEN_CONNS = 16384`、`MAX_POOL_IDLE_CONNS = 4096`），并在 `SqliteConn.reset_session`/`close` 中自动回滚通过原生 `BEGIN` 开启的未提交脏事务。

- **`v1.48.0` 断电快速自检与 WAL 闪存空间回收**：新增 `recovery.xu`，导出 `WalCheckpointStats`、`quick_check_conn`、`integrity_check_conn`、`wal_checkpoint_truncate` 与一键断电重放并截断 `.sqlite-wal` 的 `recover_and_verify_path`。

- **`v1.53.0` 事务回滚与只读标志生命周期隔离、词法级多语句事务追踪及脚本截止中断**：新增 `tx_query_only` 严格隔离连接级 `opts.read_only` 与只读事务临时 `PRAGMA query_only=ON`，确保 `reset_session`/`rollback` 绝不误关只读连接的保护且失败 `begin_tx` 绝不污染后续连接；修复 SQLite 因冲突自动回滚后调用 `tx.rollback()` 报错 `"no transaction is active"` 导致事务态卡死的问题，执行完毕后立即调用 `clear_bindings` 释放大对象绑定内存；为 `exec_script` 补齐跳过注释与引号的词法级 `BEGIN`/`COMMIT`/`ROLLBACK` 追踪、路径与 SQL 内嵌 NUL 字节拦截，以及带截止时间看门狗自动 `interrupt` 的 `SqliteConn.exec_script_context`。

- **`v1.60.0` 原生 `SQLITE_BLOB` 大字段有界 LZ4 编解码与 WAL 池化键值存储**：新增 `sqlite/compress.xu`，提供严格对齐 `sqlite_native` `16 MiB` 快照上限的 `ENCODING_LZ4 = "lz4"`、`MAX_SQLITE_LZ4_BYTES = 16777216`、`compress_blob_lz4`、`decompress_blob_lz4_limit`、`encode_blob_hex_lz4`、`blob_sql_literal_lz4`（`X'...'`）、`decode_blob_hex_lz4_limit`、`blob_param_lz4`，以及带防注入表名/键名校验的 `driver.Conn`（`conn_init_lz4_table`、`conn_put_blob_lz4`、`conn_get_blob_lz4_limit`、`conn_delete_blob_lz4`、`conn_exec_blob_lz4`、`conn_query_blob_lz4_limit`）与 `database/sql.DB` 连接池（`pool_init_lz4_table`、`pool_put_blob_lz4`、`pool_get_blob_lz4_limit`、`pool_delete_blob_lz4`）事务安全有界 LZ4 读写接口。

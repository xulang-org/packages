# sqlite_native (Pure-Xu SQLite3 FFI Driver & Handle Registry)

`packages/sqlite_native` 基于 Xu `#ffi` 与 `#ffi/dl`（独立进程槽位 `SLOT = 4`）按需 `dlopen` 系统 `libsqlite3`（可通过 `XU_SQLITE_LIBRARY` 覆盖），以整数句柄注册表向上层 `packages/sqlite` 提供并发安全的原生 SQLite3 能力，无需构建外部 C 桥接或 `.xulib`。

## 生命周期与并发 FFI 安全契约

- **飞行中引用计数（`O_REFS`）与退役隔离（`O_CLOSING`）**：注册表在释放互斥锁进入 `libsqlite3` C 调用期间对数据库、预处理语句和缓冲区句柄施加引用计数锁定；`close`、`finalize`、`buffer_free`、`buffer_take_string`、`buffer_take_bytes` 立即设置退役标记使句柄对后续查找不可见（100% 幂等防重复关闭/重复释放），待飞行中 C 调用退出后在注册表锁外安全执行 `sqlite3_finalize`、`sqlite3_close_v2` 或 `ffi.free`；
- **多语句与并发关闭回滚**：`prepare` 在多语句尾扫描内存不足或数据库并发关闭时自动 `sqlite3_finalize` 回滚临时 `sqlite3_stmt*`，杜绝孤儿语句泄漏；
- **存活句柄诊断与有效性判定**：导出 `is_loaded()`、`live_handles()`、`live_databases()`、`live_statements()`、`live_buffers()` 以及 `is_valid_db(id)`、`is_valid_stmt(id)`、`is_valid_buffer(id)`。

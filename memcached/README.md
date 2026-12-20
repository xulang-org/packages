# xu-memcached (Memcached Client for Xu)

`packages/memcached` 是为 Xu 语言构建的高性能、零依赖 Memcached 纯原生协议客户端（同时支持文本协议与 SASL/CAS 扩展），通过 `xu.xun` 外部包机制引入。

## 特性

- **纯原生实现与严格帧边界防护**：采用标准 Memcached 协议，零外部 C 库依赖；内置 `find_crlf_from` 增量扫描、无 CRLF 行长上限（`MAX_MC_LINE_BYTES = 65536`）、16 MiB 精确值上限与缓冲余量（`MAX_MC_VALUE_BYTES = 16777216`、`MAX_MC_BUF_BYTES = 16781312`）、`stats` 行数上限（`MAX_MC_STATS_LINES = 4096`），严格校验 `VALUE` 数字长度、尾部 `\r\n` 并拒绝未知畸形响应行；
- **全套存储与 CAS**：支持 `set`、`add`、`replace`、`append`、`prepend`、`get`、`gets` / `cas`、`get_multi`、`delete`，出站严格校验键合法性、非负 `incr`/`decr` 步长与 16 MiB 值上限；
- **原子计数、运维与失步清理**：支持 `incr` / `decr`、`touch`、`version`、`flush_all` 与 `stats`，`Client` 与 `TlsClient` 均提供 `is_closed()` 并在协议失步时立即关闭连接与清空缓冲；
- **双模无锁连接池与缓存未命中复用**：明文 `memcached.Pool`（`new_pool` / `open_pool`）与加密 `memcached.TlsPool`（`new_tls_pool`）统一提供空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 `version` 校验探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()`、`close()`（支持 `seed_fd` / `seed_conn`），在缓存未命中（`END`）时保留健康连接回池复用，在 `ERROR` / `SERVER_ERROR` 或帧失步时立即淘汰。

## 安装与引入

在项目 `xu.xun` 中声明：

```yaml
module: my_project
require:
  "github.com/xulang-org/packages": file:../packages
```

在源文件中使用：

```xu
@main

memcached #github.com/xulang-org/packages/memcached

fn main() int {
    pool := memcached.new_pool("127.0.0.1:11211", 5)
    $conn := pool.get() >>>
    conn.set("user:token", "xyz_token_value", 0, 3600) >>>
    tok := conn.get("user:token") >>>
    println("Token: " + tok)
    pool.put(conn)
    pool.close()
    << 0
}
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem` 以及无锁并发会话池 `new_tls_pool`（搭配 `set_tls_pem` 配置自定义根证书与客户端双向 mTLS 证书），TLS 握手或证书校验失败直接报错，不会回退到明文。

## `v1.52.0` 慢速响应墙钟总截止时间、半开闪断防重放与协议失步中止加固

- **全命令单调墙钟总截止时间与多键条目洪泛预算**：拆分 `pool_ops.xu`，在保持 `Client{fd, buf, addr}` 三字段完全兼容的前提下新增 `DEFAULT_MC_TIMEOUT_NS = 5s`、`MAX_MC_ITEMS_COUNT = 4096`、`MAX_MC_TOTAL_VALUE_BYTES = 32 MiB`、Darwin `SO_NOSIGPIPE`、`dial_timeout`、`client_from_fd` 及 `Pool` / `TlsPool` / `TlsClient` 的 `set_timeout_ns` / `timeout_ns`；
- **参数准入与协议失步立即中止**：发送前校验非负 `flags`、`exptime`、`cas_token` 与 `delta`；当存储、删除、`touch`、`flush_all` 或 `version`（强制要求 `"VERSION "` 前缀）返回非法状态令牌时立即调用 `abort_conn()` 关闭并驱逐失步套接字；
- **双池半开闪断单次重拨与非幂等防重放**：`Pool`（补齐 `incr` / `decr`）与 `TlsPool` 实现借用前参数预校验（非法参数不损耗空闲连接）、缓存未命中（`END` / `CLIENT_ERROR`）连接无损归还、只读与幂等写入半开闪断单次重拨，以及 `incr` / `decr` 仅写前断连重拨（写后读 EOF 绝不重放）。

## `v1.59.0` 高频大值 `FLAG_LZ4` 四端有界压缩存储与 CAS 写后防重放（`compress.xu`）

- 新增 `FLAG_LZ4 = 16`、`ENCODING_LZ4 = "lz4"`、`compress_value_lz4`、`decompress_value_lz4_limit`、`decode_item_lz4_limit` 以及 `Client`、`TlsClient`、`Pool`、`TlsPool` 四端 `set_lz4`、`cas_lz4`、`get_item_lz4_limit`、`get_lz4_limit`、`get_lz4`、`gets_lz4_limit`、`gets_lz4`（及 `Client.add_lz4` / `replace_lz4`）。
- 写入自动合并 `flags | FLAG_LZ4` 位标志，读取强制校验 `FLAG_LZ4` 与 `transport.lz4_decompress_limit` 逐块防解压炸弹预算，并在完成协议帧读取后无损回收健康连接；在 `Pool` 与 `TlsPool` 中，`cas_lz4` 严格限制在写前断连（`is_mc_retriable_prewrite_err`）单次重拨，写后读 EOF 绝不重放。

## `v1.61.0` 借用连接响应解码失败禁重放加固（`client.xu`）

- 收紧 `is_mc_retriable_stale_read_err` 黑名单（显式拦截 `"lz4"`、`"truncated"`、`"too short"`、`"mismatch"` 与 `"decompress"`），确保池化连接在收到损坏载荷或解压预算拒绝时快速失败，绝不误判为半开陈旧连接并向备用连接静默重放请求。

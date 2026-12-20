# ZooKeeper Native Driver for Xu

Xu 语言官方原生 Apache ZooKeeper 分布式协调服务驱动，同时支持 4LW 运维命令与原生 Jute 二进制会话协议（ZNode CRUD / Ephemeral 节点）。

## 特性

- **4LW 运维与响应边界防护**：支持 `ruok`、`stat`、`mntr`、`conf` 等 4 字节 ASCII 4LW 命令校验与响应体上限保护（`MAX_ZK_4LW_BYTES = 4194304`）。
- **Jute 二进制会话协议与 `xid` 失步断连防护**：支持 `connect_session` / `tls_connect_session` 会话握手（校验 `neg_tmo > 0`、`sid != 0` 与完整 `passwd`）、ZNode 路径规范校验（`validate_zk_path`）、`ping`、`create`、`get_data`、`set_data`、`exists`、`delete` 与 `get_children`，内置帧长上限（`MAX_ZK_FRAME_BYTES = 16777216`）、连续 Watcher 跳过上限（`MAX_ZK_SKIP_WATCH_FRAMES = 16384`）、`MAX_ZK_WATCH_EVENTS = 4096` 队列上限，并在收到未知 `xid`、畸形 Watcher 帧或截断响应体时立即关闭会话，彻底消除失步死循环；`Client`、`Session`、`TlsClient` 与 `TlsSession` 均提供 `is_closed()`。
- **双模无锁连接池与临时节点会话保活**：提供明文 `zookeeper.Pool`（`open_pool` / `new_pool` / `new_pool_timeout`，支持 `seed_fd`）与加密 `zookeeper.TlsPool`（`new_tls_pool` / `new_tls_pool_timeout`，支持 `set_tls_pem` 双向 mTLS 与 `seed_conn`），统一支持空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 Jute `OP_PING` (`xid = -2`) 探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`idle_count()`、`dup()`、`close()`；在 `ERR_NO_NODE`、`ERR_NODE_EXISTS`、`ERR_BAD_VERSION`、`ERR_NOT_EMPTY` 等同步业务错误下保留健康 Jute 会话（避免误杀会话导致 Ephemeral 临时节点丢失），在会话过期或协议帧失步时立即淘汰。

## 快速使用

```xu
zookeeper #github.com/xulang-org/packages/zookeeper

fn main() {
    $p := zookeeper.open_pool("127.0.0.1:2181", 5)
    defer p.close()

    if p.ruok() {
        println("ZooKeeper is healthy (imok)")
    }
    stats := p.stat() >>> (err) {
        <<
    }
    println("Stats:\n" + stats)
}
```

## TLS 与双向 mTLS 连接池

使用 `tls_connect`、`tls_connect_config` 或 `tls_connect_pem` 建立带系统/自定义根证书验证、客户端证书与 SNI 的 TLS 连接；高并发场景可直接使用 `new_tls_pool(endpoint, max_idle)` 搭配 `set_tls_pem` 复用持久化 TLS 1.2/1.3 会话，TLS 握手或证书校验失败直接报错，绝不回退到明文。

- **`v1.51.0` Jute 握手与穿插 Watch 全程墙钟总截止时间、独立 I/O 超时与双池半开闪断防重放**：拆分 `pool_ops.xu`，限制握手响应上限 `MAX_ZK_CONNECT_RESP_BYTES = 4096`，引入不受服务端恶意超大 `neg_tmo` 支配的独立 `io_timeout_ns`（默认 `DEFAULT_ZK_IO_TIMEOUT_NS = 10s`）与 `OP_CLOSE` 500ms 有界写超时；修复 4LW 静默吞掉读错误返回截断文本的缺陷，并为穿插 `xid == -1` Watch 通知的 Jute 往返全程施加单调墙钟总截止时间；在 `Pool`（`get_session_ex`）与 `TlsPool`（`get_ex`）中实现借用会话半开闪断单次自动重拨，严格区分只读操作闪断重拨（`is_zk_retriable_stale_read_err`）与变更操作（`create`/`set_data`/`delete`）仅写前断连重拨（`is_zk_retriable_prewrite_err`，写后读 EOF 绝不重放）。

- **`v1.60.0` 四端 ZNode 大配置数据有界 LZ4 压缩编解码与连接池防重放保护**：新增 `zookeeper/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`MAX_ZK_LZ4_NODE_BYTES = 16776192`、`compress_znode_lz4`、`decompress_znode_lz4_limit`，并在 `Session`、`TlsSession`、明文 `Pool` 与 mTLS `TlsPool` 四端补齐 `create_lz4`、`set_data_lz4`、`get_data_lz4_limit` 与 `get_data_lz4`（借用会话前完成路径与压缩边界校验，只读 `get_data_lz4*` 保留陈旧会话单次故障切换而 `create_lz4`/`set_data_lz4` 写后读 EOF 绝不重放）。

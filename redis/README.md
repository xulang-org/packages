# xu-redis (Redis Client for Xu)

`packages/redis` 是为 Xu 语言构建的高性能、零依赖独立 Redis 客户端库，支持 RESP2 与常用 RESP3 类型，通过 `xu.xun` 的 `require:` 机制作为外部生态库引入。

## 特性

- **协议编解码**：纯 Xu 实现 RESP2 与常用 RESP3 标量、聚合类型；
- **高性能有界缓冲与失步断连防护**：内置增量 CRLF 扫描（`find_crlf_from`）、单行 `64 KiB`（`MAX_LINE_BYTES`）无换行流式洪水拦截、单帧 `16 MiB`（`MAX_RESP_BYTES`）批量负载与 `100,000` 聚合元素/键值对上限；提供 `Client.is_closed()` 与 `TlsClient.is_closed()`，在畸形帧、缺失尾部 CRLF、超界响应或对端异常断连时立即关闭底层连接并清空残留缓冲；
- **全套数据结构 API**：支持 String、Hash、List、Set、Sorted Set (ZSet)、Key/TTL 管理及通用底层 `do()` 命令；
- **批量与流水线**：支持 `mget`/`mset` 批量操作与 `Pipeline` 流水线高吞吐批量执行；
- **URL 标准解析**：支持 `redis://[:password@]host[:port][/db]` 标准连接字符串；
- **双模无锁连接池**：`redis.Pool`（明文）与 `redis.TlsPool`（`rediss://` / 双向 mTLS）均采用无锁三通道（`meta` + `idle_conns` + `idle_since`）架构，统一支持 ACL 自动鉴权、DB 选择、空闲 TTL 主动/惰性驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 `PING/PONG` 探活与死连接自动剔除（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`dup()` 共享、`idle_count()` 与 `close()` 锁外安全回收；
- **类型安全**：`Value` 抽象包装，提供 `as_string`、`as_int`、`as_bool`、`as_strings`、`is_nil` 等安全转换。

## 安装与引入

在你的项目 `xu.xun` 中声明外部依赖：

```yaml
module: my_project
require:
  "github.com/xulang-org/packages": file:../packages
```

在源文件中引入并使用：

```xu
@main

redis #github.com/xulang-org/packages/redis

fn main() int {
    // 1. 直连或通过 URL 连接
    $client := redis.open_url("redis://127.0.0.1:6379/0") >>>
    
    // 2. 基础 Key-Value
    client.set("greeting", "Hello Xu") >>>
    val := client.get("greeting") >>>
    println(val)
    
    // 3. 批量操作 (MSET / MGET)
    client.mset(["k1", "v1", "k2", "v2"]) >>>
    vals := client.mget(["k1", "k2"]) >>>

    // 4. 有序集合 (Sorted Set / ZSet)
    client.zadd("leaderboard", 100.5, "Alice") >>>
    client.zadd("leaderboard", 95.0, "Bob") >>>
    leaders := client.zrange("leaderboard", 0, -1) >>>

    // 5. 流水线 (Pipeline)
    $pipe := client.pipeline()
    pipe.set("p1", "v1")
    pipe.incr("p_cnt")
    results := client.exec_pipeline($&pipe) >>>

    // 6. 连接池
    pool := redis.new_pool_url("redis://127.0.0.1:6379/0", 10)
    $conn := pool.get() >>>
    pong := conn.ping() >>>
    pool.put(conn)

    client.close()
    << 0
}
```

## Value 类型与 1.0.0 迁移

`Value.raw` 保存完整 RESP 编码。数组、map、set、push 的 `elements()` 返回保留类型的 `[]Value`；map 按键、值交替排列。NULL、空字符串、整数、错误和嵌套聚合不会互相转换。推荐使用 Value 构造函数；旧的手工结构字面量需要新增 `raw` 字段。

`as_strings()` 只接受全部元素都是字符串的数组/set，遇到 NULL、整数或嵌套值会报错。包含缺失键的 MGET 请调用 `do(["MGET", ...])` 后逐项读取 `elements()` 与 `is_nil()`；不能把 NULL 当作空字符串。`arr_val` 是旧的字符串视图，通用回复应使用 `elements()`。

当前支持 RESP3 的 map、set、push、bool、double、big number、verbatim 和 blob error；attributes、流式字符串与未知长度聚合明确拒绝。double/big number 保留数值文本。深度最多 64 层、聚合最多 100,000 项、单条响应最多 16 MiB。收到 push 不会自动派发订阅消息。

协议回归入口：在仓库根运行 `make test`。

## TLS 与双向 mTLS 连接池

使用 `tls_connect(endpoint, default_port)`、`tls_connect_config` 或 `tls_connect_pem` 建立带系统/自定义根证书验证、客户端证书与 SNI 的 TLS 连接；高并发场景可直接使用 `new_tls_pool` / `new_tls_pool_url` 搭配 `set_tls_pem` 复用持久化 TLS 1.2/1.3 会话。

## `v1.52.0` 慢速响应墙钟总截止时间、半开闪断防重放与事务帧对齐加固

- **全帧与管线累计单调墙钟截止时间**：新增 `DEFAULT_REDIS_TIMEOUT_NS = 10s`、`MAX_PIPELINE_COMMANDS = 65536`、`MAX_PIPELINE_BYTES = 32 MiB`、Darwin `SO_NOSIGPIPE`、`dial_timeout`、`client_from_fd`、`do_timeout`、`exec_pipeline_timeout` 及 `Pool` / `TlsPool` / `TlsClient` 的 `set_timeout_ns` / `timeout_ns`，对多帧聚合与流水线读取全程共享单一墙钟截止预算，同时保持 `Client{fd, buf, addr}` 三字段完全兼容；
- **前置参数准入与 `MULTI/EXEC` 队列错误排空**：拦截空命令参数、负数据库索引、非正 `set_ex`/`set_px` 过期时间、奇数 `mset` 键值切片及 `zadd`/`zincrby` 非有限 `NaN`/`+-Inf` 分数；修复 `exec_tx` 在入队命令返回 `-ERR` 时提前退出导致残留队列响应与 `-EXECABORT` 污染连接缓冲的问题；
- **双池半开闪断单次重拨与非幂等防重放**：`Pool` 与 `TlsPool` 新增 `get_ex` 借用来源标记与拨号后 `is_closed()` 竞态校验；同步 `-WRONGTYPE`/`-ERR` 业务回复无损归还连接，只读/幂等命令（`is_redis_readonly_cmd`）在半开闪断上自动单次重拨，而 `INCR` 等非幂等变更仅在写前断连（`is_redis_retriable_prewrite_err`）时重拨，写后读 EOF 绝不重放。

## `v1.59.0` 高频大值四端有界 LZ4 压缩存储（`compress.xu`）

- 在保持 `Client{fd, buf, addr}` 三字段 ABI 完全兼容的前提下，新增 `ENCODING_LZ4 = "lz4"`、`compress_value_lz4`、`decompress_value_lz4_limit` / `decompress_value_lz4` 以及 `Client`、`TlsClient`、`Pool`、`TlsPool` 四端对称的 `set_lz4`、`set_ex_lz4`、`get_lz4_limit`、`get_lz4`、`hset_lz4`、`hget_lz4_limit`、`hget_lz4`（及 `Client.mget_lz4_limit`）。
- 借出连接前完成键长、字段长、正数 TTL 与 `MAX_RESP_BYTES` 预算校验；读取路径在完整消费线上 RESP Bulk 帧并无损归还健康连接后执行 `transport.lz4_decompress_limit` 逐块防解压炸弹校验；`Pool` / `TlsPool` 中幂等 `SET`/`SETEX` 与只读 `GET`/`HGET` 支持陈旧连接闪断单次重拨，而 `HSET` 严格限制在写前断连重拨、写后读 EOF 绝不重放。

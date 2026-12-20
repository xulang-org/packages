# Xu MongoDB 原生文档型数据库驱动 (MongoDB Driver)

`packages/mongodb` 是为 Xu 语言编写的高性能 MongoDB 原生客户端驱动。

## 特性

- **纯原生实现**：直接基于 TCP Socket 实现 MongoDB Wire Protocol（`OP_MSG` opcode 2013）。
- **轻量 BSON 引擎**：内置高效的 BSON 二进制格式编码与解码器。
- **核心操作与认证**：支持 `hello` / `ping`、标准库 `#crypto/pbkdf2` 驱动的 SCRAM-SHA-256 双向签名认证、CRUD、游标分页、聚合与 `run_command`。
- **双模无锁连接池**：`mongodb.Pool`（`new_pool` / `new_pool_auth`）与 `mongodb.TlsPool`（`new_tls_pool` / `new_tls_pool_auth`）均采用无锁三通道（`meta` + `idle_conns` + `idle_since`）架构，支持 `hello` + SCRAM-SHA-256 自动握手、空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 BSON `{ping: 1}` 探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping`）、`is_closed()`、`dup()` 跨协程共享、`idle_count()` 与 `close()` 锁外回收。

## 引入依赖

在项目的 `xu.xun` 中声明：

```xun
require:
  "github.com/xulang-org/packages": file:../../packages
```

## 快速使用

```xu
mongodb #github.com/xulang-org/packages/mongodb

fn main() {
    $client := mongodb.open("127.0.0.1:27017") >>> (err) { println(err.msg())
        << }
    defer client.close()

    // 构造 BSON 文档: { "name": "Ada", "role": "Engineer" }
    doc := mongodb.build_doc(
        mongodb.bson_string("name", "Ada") + 
        mongodb.bson_string("role", "Engineer")
    )

    // 写入文档
    client.insert_one("testdb", "users", doc) >>> (err) {
        println("写入失败: " + err.msg())
        <<
    }

    // 查询文档
    role := client.find_first_string("testdb", "users", "role") >>> (err) {
        println("查询失败: " + err.msg())
        <<
    }
    println("Ada 的角色: " + role)
}
```

## 响应校验

按 [BSON 1.1 格式](https://bsonspec.org/spec.html) 的字段边界与有符号 32 位长度（`decode_i32_signed`）严格校验根与嵌套文档/数组、二进制与 `code_w_scope` 长度及终止字节，拒绝负数长度反转，深度最多 64 层。字符串内容和子文档里的 `ok` 不会决定根命令状态。明文 `Client.run_command` 与加密 `TlsClient.run_command` 100% 对齐校验 `responseTo`、`OP_MSG` framing（含可选 `checksumPresent` 尾部校验位裁剪）、根 `ok`、`writeErrors` 和 `writeConcernError`，并提供 `is_closed()`；当发生帧长度越界、`responseTo`/opcode 失步、畸形 BSON 或短读 EOF 时立即关闭底层连接防止后续命令串包。

`decode_wire_msg_doc` 同时支持未压缩 `OP_MSG` (`2013`) 与 `OP_COMPRESSED` (`2012`，`COMPRESSOR_NOOP = 0` 与 `COMPRESSOR_ZSTD = 3` 有界解压，严格校验 `uncompressedSize` 一致性防伪造解压炸弹，支持 `encode_op_compressed_zstd`）；未知必需 flags 与其他 sections 明确拒绝。`find_first_string` 从 `cursor.firstBatch[0]` 读取字符串字段。报文最大 16 MiB；认证与拓扑发现仍由服务端负责；TLS 连接可通过 `tls_connect(endpoint, 27017)` 建立，并复用同一 BSON 帧接口。

在仓库根运行 `make test` 验证。


## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem`、`tls_connect_auth` 以及无锁并发会话池 `new_tls_pool` / `new_tls_pool_auth`（配合 `set_tls_pem` 配置自定义根证书与客户端证书）。TLS 握手、证书错误和 SCRAM 认证失败均直接返回错误，不会回退到明文。

## `v1.49.0` `OP_COMPRESSED` 有界解压、自动 `killCursors` 游标流与双池闪断重拨

- 新增 `OP_COMPRESSED = 2012`、`OP_MSG = 2013`、`COMPRESSOR_NOOP = 0`、`COMPRESSOR_ZSTD = 3`、`encode_op_compressed_zstd` 与 `decode_wire_msg_doc`，在明文与 TLS 双路径严格拦截 `uncompressedSize` 越界与实际解压字节不匹配炸弹。
- 为 `Client`、`TlsClient`、`Pool`、`TlsPool` 四端新增受 `MAX_MONGO_CURSOR_STREAM_BYTES = 67108864` 预算保护的 `find_stream`（及 `TlsClient.get_more`/`kill_cursors`），在回调提前终止或 `getMore` 异常时自动发送 `killCursors` 杜绝服务端悬挂游标泄漏；同时通过 `is_mongo_server_app_err` 区分业务错误与弱网闪断，在双池全方法上实现陈旧空闲连接单次重拨。

## `v1.53.0` 累计单调墙钟截止时间、游标步数硬上限与双池写后防重放隔离

- 在保持 `Client{fd, addr, next_req_id}` 三字段 ABI 兼容的基础上新增 `DEFAULT_MONGO_TIMEOUT_NS = 10s`、`MAX_MONGO_CURSOR_STEPS = 10000`、`client_from_fd`、`connect_timeout`、`run_command_timeout` 及 `TlsClient`/`Pool`/`TlsPool` 的 `set_timeout_ns`/`timeout_ns`，为明文（Darwin `SO_NOSIGPIPE`）与 mTLS 全帧 `OP_MSG`/`OP_COMPRESSED` 读写施加累计单调墙钟截止时间，并在游标超出步数上限后自动执行 `killCursors` 并显式报错。
- 新增 `validate_mongo_ns`、`is_mongo_retriable_prewrite_err` 与 `is_mongo_retriable_stale_read_err`：`Pool` 与 `TlsPool` 在借出连接前完成库名/集合名/BSON 校验，畸形 `OP_COMPRESSED` 或 `response_to` 错配立即 `abort` 驱逐且不重拨，只读查询支持半开闪断单次重拨，而 `insert_*`/`update_*`/`delete_*`/`drop_collection`/`run_command` 等变更命令在写后读 EOF 时绝不重放。

- **`v1.54.0`（面向 Xu `0.18.2`）SCRAM-SHA-256 零十六进制往返认证**：`auth.xu` 切换至 `hmac.sum256_bytes` 与 `sha256.sum256_bytes`，配合 Xu `0.18.2` 零分配 Midstate `pbkdf2.key_sha256` 加速明文与 mTLS 连接池认证握手。

## `v1.55.0` `OP_COMPRESSED`（`COMPRESSOR_LZ4 = 4`）有界编解码与四端压缩命令通道

- 新增 `COMPRESSOR_LZ4 = 4`、`validate_mongo_compressor_id`、`encode_op_compressed` 与 `encode_op_compressed_lz4`；`decode_wire_msg_doc` 接入 `transport.lz4_decompress_limit(&comp_data, uncomp_size)` 并强制校验 `inner_body.len == uncomp_size`，双向阻断 LZ4 解压炸弹与伪造 `uncompressedSize` 头部，失步或畸形帧立即断开并从池中驱逐。
- 为 `Client`、`TlsClient`、`Pool` 与 `TlsPool` 四端新增 `run_command_compressed`、`run_command_lz4`（及客户端 `run_command_compressed_timeout`），借连接前预校验库名与压缩器 ID，并保持写后读 EOF 绝不重放。

# Xu S3 / MinIO 兼容对象存储驱动 (S3 Compatible Object Storage Driver)

`packages/s3` 是为 Xu 语言编写的高性能 AWS S3 及兼容对象存储（MinIO、Cloudflare R2、Ceph、RustFS 等）原生客户端与双模连接池驱动。

## 特性

- **标准 AWS Signature Version 4 (SigV4)、存储桶/对象键防穿越校验与出站头防护**：纯 Xu 实现规范请求哈希、STS `session_token`、Path-Style / Virtual-Hosted-Style（`set_virtual_host`）以及离线预签名下载链接 `presign_get_url`，出站前严格校验 Bucket 名、对象键（`MAX_OBJECT_KEY_BYTES = 1024`，拦截 `.`/`..`、反斜杠、`?`/`#`、`%00`/`%2f`/`%5c` 与控制字符）、分片上传 `part_number`（`1..10000`）/ `upload_id`、批量删除键数（`MAX_DELETE_BATCH_KEYS = 1000`）以及上传单对象体积（`MAX_UPLOAD_OBJECT_BYTES = 64 MiB`）。
- **明文与 HTTPS 一致的 64 MiB 大对象读取与 `Client.is_closed()` 关闭防重拨门闩**：`Client` 与 `Pool` 统一提供 `is_closed()` 关闭门闩（`close()` 后明文 `http://` 与 `https://` 均立即拒绝拨号与 `seed_conn`）；`http://` 明文路径（`transport.read_response_fd_limit`）与 `https://` TLS 路径（`transport.read_response_limit`）统一采用 `MAX_LARGE_MESSAGE_BYTES`（`64 MiB`）载荷预算，并支持 `make_bucket`、`bucket_exists`、`remove_bucket`、`put_object`、`get_object`、`head_object`、`remove_object`、`object_exists`、分页列举 `list_objects_v2` 及分片上传。
- **双模连接池、TLS/mTLS（`set_tls_pem`）、404 Keep-Alive 复用、借出探活与退避重试**：`s3.Pool`（`open_pool` / `new_pool`）同时管理 `http://` 明文套接字池与 `https://` TLS Keep-Alive 会话池（支持 `set_tls_pem()` / `set_tls_insecure()` 配置自定义 CA 与双向 mTLS 证书），在 `bucket_exists` / `object_exists` 等同步 `404` 业务响应上完整保留健康 Keep-Alive 连接，而在帧截断、`Connection: close` 或 `5xx` 错误时立即剔除失步连接；提供 `is_closed()`、`idle_count()`、`plain_idle_count()`、`tls_idle_count()`、`set_idle_ttl_ns()`、`idle_ttl_ns()`、`evict_expired()`、`set_ping_on_borrow()`、`ping_on_borrow()`、`probe_http()`、`ping()`、`set_timeout_ns()`、`timeout_ns()`、`set_max_retries()`、`max_retries()`、`dup()`、`seed_fd()` 与 `seed_tls_conn()`。

## 快速使用示例

```xu
s3 #github.com/xulang-org/packages/s3

fn main() {
    $pool := s3.open_pool("http://127.0.0.1:9000", "minioadmin", "minioadmin", "us-east-1", 8)
    pool.set_idle_ttl_ns(30000000000)
    pool.set_ping_on_borrow(true)
    pool.set_max_retries(2)

    pool.make_bucket("xu-test-bucket") >>> (err) {
        pool.close()
        <<
    }
    pool.put_object("xu-test-bucket", "notes/hello.txt", "Hello Xu S3!", "text/plain") >>> (err) {
        pool.close()
        <<
    }
    got := pool.get_object("xu-test-bucket", "notes/hello.txt") >>> (err) {
        pool.close()
        <<
    }
    println("读取内容: " + got)
    pool.close()
}
```

- **`v1.47.0` 范围读取、列表校验与连接池容量边界**：`get_object_range` 拦截 `end < start` 反转区间与超限跨度，`list_objects_v2` 拦截负 `max_keys` 与 CRLF/NUL 注入并钳制单页上限 1000，`Pool` 钳制 `max_idle <= 4096`。

- **`v1.49.0` 端到端 MD5/ETag 校验上传、受限内存分块范围流下载与池化分片上传闪断重拨**：新增 `Client.put_object_checked` / `Pool.put_object_checked`（自动注入 Base64 `Content-MD5` 并校验返回的 32 位十六进制 MD5 `ETag`）、固定窗口范围流式下载 `Client.get_object_stream` / `Pool.get_object_stream`（解析 `Content-Range` 按 `chunk_size` 流式回调无需全量加载大对象）、`complete_multipart_upload` 严格递增 `part_number` / 非空 `ETag` 校验与 HTTP 200 内嵌 `<Error>` XML 异常识别、基于 `transport.read_response_fd_limit` 的有界 `probe_head_at`，以及 `s3.Pool` 全量 `get_object_range`/`copy_object`/`delete_objects`/分片上传方法与陈旧空闲连接弱网闪断单次重拨。

- **`v1.53.0` 单调墙钟截止时间、分片建单写后防重放与全路径 HTTP `200` `<Error>` XML 拦截**：拆分 `pool_ops.xu` 并补齐 `Pool.list_buckets` / `Pool.presign_put_url`，明文 `request_ex_on_fd` 与 `probe_head_at` 全面切换至 `transport.roundtrip_fd_limit_timeout` 单调墙钟截止时间往返；通过 `s3_is_idempotent_op` 将非幂等 `POST ?uploads`（`create_multipart_upload`）严格限制在写前陈旧断连重拨（写后读 EOF 绝不重放创建悬挂分片会话），在 `Pool` 全方法执行借用前 Bucket/Key/Range/分片参数预检并无损保留 `404`/`403` Keep-Alive 套接字，同时在 `list_buckets`、`list_objects_v2`、`copy_object` 与 `delete_objects` 全路径拦截 HTTP `200` 内嵌 `<Error><Code>` XML 与损坏根标签。

- **`v1.54.0`（面向 Xu `0.18.2`）SigV4 零十六进制往返派生与 `pdqsort` 规范化排序**：`signer.xu` 切换至 `hmac.sum256_bytes` 消除 4 级签名密钥派生的十六进制往返分配，并将查询串与签名头排序升级为标准库 `sort.strings` 与 `sort.pdq_slice_func`。

## `v1.56.0` SigV4 有界 LZ4 压缩上传与预算直通限流读取

- 新增独立 `s3/compress.xu`，导出 `ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4`、`compress_object_payload` 与 `decompress_object_limit`。
- 为 `Client` 与 `Pool` 新增 `put_object_compressed`、`put_object_lz4`（以压缩后载荷精确计算 AWS SigV4 `x-amz-content-sha256`、签名 `Content-Encoding` 与 `Content-MD5` 并校验响应 `ETag`）以及将 `max_bytes` 直通底层流式解压器的 `get_object_limit`。

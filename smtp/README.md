# packages/smtp

Xu 语言原生 SMTP / SMTPS 客户端与双模无锁连接池驱动。

## 特性

- **标准握手、多行状态码与行长上限保护**：支持 220 欢迎响应、`EHLO` 多行解析与 `STARTTLS` 升级，强制单行上限（`MAX_SMTP_LINE_BYTES = 4096`）与多行响应上限（`MAX_SMTP_RESP_LINES = 128`），严格校验 3 位数字状态码（`100..599`）、空格/连字符分隔符及多行状态码一致性；
- **多种身份认证**：支持 `AUTH LOGIN` 与 `AUTH PLAIN`，`SmtpClient` 与 `TlsClient` 均提供 `is_closed()`；
- **信封注入防护、有界 MIME 构建与事务恢复**：支持多收件人、`Cc`/`Bcc`、HTML 正文与附件封装（`MAX_SMTP_MESSAGE_BYTES = 67108864`），严格拦截 `ehlo_domain` 及 `from`/`to`/`cc`/`bcc` 信封地址中的 `<`、`>`、CR、LF、NUL 注入；在 `RCPT TO` / `DATA` 收到 `5xx` 业务拒绝后自动发送 `RSET` 清理会话事务状态，遇到 `421` 服务关闭或帧失步则立即断连；
- **双模无锁连接池**：提供明文 `SmtpPool`（`pool` / `open_pool` / `new_pool_auth`，支持 `seed_fd`）与 TLS/STARTTLS `TlsPool`（`new_tls_pool` / `new_tls_pool_auth` / `new_starttls_pool_auth`，支持 `set_tls_pem` 双向 mTLS 与 `seed_conn`），统一提供空闲 TTL 驱逐（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired`）、借出 `NOOP` 探活（`set_ping_on_borrow` / `ping_on_borrow` / `ping` / `noop`）、`is_closed()`、`idle_count()`、`dup()` 与 `close()`。

## 快速使用

```xu
smtp #github.com/xulang-org/packages/smtp

$p := smtp.pool("smtp://127.0.0.1:1025", 5)

msg := smtp.Message{
    from: "noreply@xu.lang",
    to: "developer@example.com",
    subject: "Hello from Xu SMTP Driver",
    body: "This is a native SMTP test from Xu programming language."
}
p.send_mail(msg) >>>
p.close()
```

## TLS 与双向 mTLS 连接池

支持 `tls_connect`、`tls_connect_config`、`tls_connect_pem`、`STARTTLS` 以及无锁 SMTPS（端口 465）会话池 `new_tls_pool` / `new_tls_pool_auth`（搭配 `set_tls_pem` 配置自定义根证书与客户端双向 mTLS 证书），证书或认证失败均直接报错，绝不回退到明文。

- **`v1.51.0` MIME 零收件人/引号转义防护、全流程墙钟截止时间、脏 `RSET` 驱逐与 `DATA` 前安全闪断重拨**：`build_mime_payload` 禁止零收件人 `RichMessage` 并对附件文件名中的 `"` 与 `\` 执行安全转义，新增 `validate_plain_message` 在借用连接前预检信封与大小上限；补齐默认超时 `DEFAULT_SMTP_TIMEOUT_NS = 10000000000`、多行响应墙钟总截止时间 `read_response_deadline` 以及 `QUIT` 1s 有界关闭超时；在 `RCPT TO`/`DATA` 收到 `5xx` 拒绝后若 `RSET` 失败立即驱逐脏连接（收紧 `is_smtp_reusable_rejection`），并在 `SmtpPool`（`checkout_fd_ex`）与 `TlsPool`（`get_ex`）中实现 `DATA` 载荷前的半开闪断单次重拨（`is_smtp_retriable_pre_data_err`）与 `post-DATA` 绝不重放隔离。

- **`v1.60.0` 四端 MIME 附件有界 LZ4 压缩投递与 `DATA` 前后防重放一致性**：新增 `smtp/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`MIME_TYPE_LZ4 = "application/x-lz4"`、`compress_attachment_lz4`、`decompress_attachment_lz4_limit`、`decode_base64_attachment_lz4_limit`、`new_lz4_attachment`、`RichMessage.add_attachment_lz4`，以及 `SmtpClient`、`TlsClient`、`SmtpPool` 与 `TlsPool` 四端 `send_attachment_lz4`（借用连接前完成文件名控制字符净化与 MIME 总体积预检，严格保留 `pre-DATA` 闪断重拨与 `post-DATA` 绝不重放）。

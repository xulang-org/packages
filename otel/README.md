# OpenTelemetry (`otel`)

Pure Xu OpenTelemetry SDK, offline embedded/mobile local telemetry sink, and OTLP/HTTP JSON exporter for distributed tracing, metrics, logs, and W3C Trace Context propagation.

## Features
- **W3C Trace Context**: `new_trace_id()`, `new_span_id()`, bounded `parse_traceparent`, `format_traceparent`, `inject_headers`, and `extract_headers` (case-insensitive `traceparent`/`tracestate` with `MAX_TRACE_STATE_BYTES = 512` and CR/LF/NUL header-injection filtering).
- **Bounded Tracing (`Tracer`)**: `new_tracer`, `dup`, `is_closed`, `close`, `set_max_queue_size`, `dropped_count`, `start_span`, `start_child_span`, `start_span_from_headers`, `finish_span`, `drain_spans`, and `O(N)` `encode_traces_json`, with per-span caps (`MAX_SPAN_ATTRS = 256`, `MAX_SPAN_EVENTS = 256`) and UTF-8-safe attribute truncation (`MAX_ATTR_VALUE_BYTES = 65536`).
- **Bounded Metrics & Logs (`Meter`, `Logger`)**: `Meter` (`dup`, `is_closed`, `close`, `set_max_queue_size`, `dropped_count`, `record_counter`, `record_gauge`, `record_histogram` with `NaN`/`Inf` filtering and `MAX_HISTOGRAM_BOUNDS = 256` sorted finite `explicitBounds`, `O(N)` `encode_metrics_json`) and `Logger` (`dup`, `is_closed`, `close`, `set_max_queue_size`, `dropped_count`, `info`, `warn`, `error`, UTF-8-safe `MAX_LOG_BODY_BYTES = 262144` truncation, `O(N)` `encode_logs_json`), bounded by `DEFAULT_MAX_QUEUE = 8192` FIFO eviction.
- **Offline Embedded/Mobile Sink & OTLP/HTTP Exporter (`OtlpExporter`)**: Supports zero-socket in-memory/UART/Flash/SQLite telemetry routing via `new_local_exporter(sink)` alongside HTTP/mTLS `new_exporter(endpoint)` (`export_traces`, `export_metrics`, `export_logs`, `export_raw_traces_json`), checking `is_closed()` before draining queued telemetry, enforcing `MAX_EXPORT_PAYLOAD_BYTES = 10485760` (`10 MiB`), and providing mTLS (`set_tls_pem`, `set_tls_server_name`), idle TTL & `HEAD` borrow liveness (`set_idle_ttl_ns`, `evict_expired`, `set_ping_on_borrow`, `probe_http`, `ping`, `seed_conn`), `429`/`5xx` retries (`set_max_retries`), and post-`close()` anti-redial latching.

- **`v1.48.0` 信号缓冲队列硬上限钳制与导出器头部注入过滤**：新增 `MAX_OTEL_QUEUE_CAP = 65536` 与 `MAX_OTEL_HEADERS = 64`，在 `Tracer`/`Meter`/`Logger` 的 `set_max_queue_size` 中统一钳制受限设备队列容量，并在 `OtlpExporter.add_header` 中过滤控制字符与 CRLF/NUL 头部注入。

- **`v1.51.0` OTLP 导出瞬态失败按序无损回队、永久错误防毒丸隔离、帧头防走私与 `SpanContext` 校验**：为 `Tracer`（`requeue_spans_front`）、`Meter`（`requeue_metrics_front`）与 `Logger`（`requeue_logs_front`）补齐瞬态导出故障（`otel_is_transient_export_err`：HTTP `429`/`5xx` 或瞬态传输闪断）下的时间序头部无损回队（超出 `max_queue` 预算时计入 `dropped_count()`），而对永久 `400`/超限错误直接累加 `dropped_count()` 避免毒丸死循环；在 `add_header` 与发送层同时禁止自定义头部覆写 `Host`/`Content-Length`/`Transfer-Encoding`/`Content-Type` 等 HTTP 帧头；在 `Logger.emit` 中自动过滤非 32/16 位十六进制或全零的无效 `SpanContext` `trace_id`/`span_id`。

## `v1.56.0` OTLP/HTTP 出站有界 LZ4 遥测压缩导出

- 新增独立 `otel/compress.xu`，导出 `ENCODING_NONE`、`ENCODING_GZIP`、`ENCODING_ZSTD`、`ENCODING_LZ4` 与 `compress_otlp_payload`，请求头升级支持 `Accept-Encoding: gzip, zstd, lz4` 并禁止自定义头部覆写 `Content-Encoding`。
- `OtlpExporter` 新增 `set_compression` / `compression` 以及 `export_traces_compressed` / `export_traces_lz4`、`export_metrics_compressed` / `export_metrics_lz4`、`export_logs_compressed` / `export_logs_lz4`、`export_raw_traces_lz4`，瞬态 `429`/`5xx` 或传输错误依然按序无损回队。

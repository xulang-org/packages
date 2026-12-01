# OpenTelemetry (`otel`)

Pure Xu OpenTelemetry SDK & OTLP/HTTP JSON exporter for distributed tracing, metrics, logs, and W3C Trace Context propagation.

## Features
- **W3C Trace Context**: `new_trace_id()`, `new_span_id()`, `parse_traceparent`, `format_traceparent`, `inject_headers`, `extract_headers` (case-insensitive `traceparent`/`tracestate`).
- **Tracing**: `Tracer` (`start_span`, `start_child_span`, `start_span_from_headers`, `finish_span`, `drain_spans`, `encode_traces_json`), typed `Attr` (`attr_string`/`attr_int`/`attr_float`/`attr_bool`), `Span` events & error recording (`record_error`).
- **Metrics & Logs**: `Meter` (`record_counter`, `record_gauge`, `record_histogram`, `encode_metrics_json`), `Logger` (`info`, `warn`, `error`, trace-correlated `LogRecord`, `encode_logs_json`).
- **OTLP/HTTP JSON Exporter**: `OtlpExporter` (`export_traces`, `export_metrics`, `export_logs`) with custom headers, TLS support via `transport`, and `429`/`5xx` exponential backoff retries.

# Agent-to-Agent Protocol (`a2a`)

Pure Xu A2A protocol server & client (`/.well-known/agent.json`, JSON-RPC 2.0 `tasks/send`, `tasks/get`, `tasks/cancel`, `tasks/list`, and SSE `tasks/sendSubscribe`).

## Highlights
- **Server**: Concurrent TCP/HTTP dispatch (`serve_http_server`), optional API key / custom auth hook, SQLite persistence (`set_sqlite_store`), and bounded in-memory task retention (`set_max_tasks`).
- **Client**: Custom headers (`add_header`), configurable timeout (`set_timeout_ns`), exponential-backoff retries on `429`/`5xx`/transport errors (`set_max_retries`), `clone_client()`, `list_tasks()`, and chunked-safe SSE streaming (`send_task_stream`, `send_task_stream_live`, `send_task_stream_chan`) powered by `transport.open_http_stream`.

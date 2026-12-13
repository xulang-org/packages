# Cron Parser & Scheduler (`cron`)

Pure Xu standard 5-field & 6-field cron expression parser, schedule evaluator, and cross-platform concurrency-safe scheduler for embedded RTC/SysTick, mobile background tasks, desktop apps, and server daemons.

## Features
- **Syntax & Hard Bounds**: Standard 5-field (`min hour dom month dow`) via `parse()`, optional 6-field with seconds (`sec min hour dom month dow`) via `parse_with_seconds()`, guarded by `MAX_CRON_EXPR_BYTES = 1024`, `MAX_CRON_COMMA_PARTS = 128`, and control-character rejection.
- **Expressions & Macros**: Wildcards `*`, positive steps `*/n`, ranges `a-b`, stepped ranges `a-b/n`, lists `a,b`, named months (`JAN`–`DEC`), named weekdays (`SUN`–`SAT`, plus `7` as Sunday), POSIX DOM/DOW union rules, `@yearly`, `@annually`, `@monthly`, `@weekly`, `@daily`, `@midnight`, `@hourly`, and `@every <duration>`.
- **Zero-Panic Evaluation**: `Schedule.is_valid()` prevents out-of-bounds panics on zero-initialized `Schedule{}` values across `Schedule.matches(t)`, fast leap-year-aware `Schedule.next(from)`, and bounded `Schedule.next_n(from, count)` (`MAX_NEXT_N = 4096`).
- **Cross-Platform Hardware-Tick & Daemon Scheduler**: Channel-synchronized `Scheduler` supporting `new_scheduler()`, `dup()`, `set_max_jobs`, `max_jobs`, `job_count` (`DEFAULT_MAX_JOBS = 4096`, `MAX_JOB_NAME_BYTES = 256`), `add_job`, `add_job_seconds`, `remove_job`, `list_jobs`, `next_run`, `job_runs`, deterministic thread-free embedded/mobile wake primitives `next_wake_unix()` and `tick_unix(now_unix)`, lock-outside callback execution in `run_due(now)`, per-job timeout isolation (`set_job_timeout_ns`, `job_timeout_ns`), and idempotent `is_closed()` / `close()` integrated with `run_loop(tick_ms, stop_ch)`.

- **`v1.47.0` 调度容量与超时协程信号量保护**：`set_max_jobs` 严格钳制上界 `MAX_SCHEDULER_JOBS = 16384`，并通过容量为 `MAX_CONCURRENT_TIMEOUT_JOBS = 256` 的非阻塞信号量限制挂起超时任务后台协程数量（通过 `dropped_timeout_jobs()` 观测被跳过的超时饱和任务）。

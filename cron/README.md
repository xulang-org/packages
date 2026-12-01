# Cron Parser & Scheduler (`cron`)

Pure Xu standard 5-field & 6-field cron expression parser, schedule evaluator, and lightweight scheduler.

## Features
- **Syntax**: Standard 5-field (`min hour dom month dow`) via `parse()`, optional 6-field with seconds (`sec min hour dom month dow`) via `parse_with_seconds()`.
- **Expressions**: Wildcards `*`, steps `*/n`, ranges `a-b`, stepped ranges `a-b/n`, lists `a,b`, named months (`JAN`–`DEC`), named weekdays (`SUN`–`SAT`, plus `7` as Sunday), and POSIX DOM/DOW union rules.
- **Macros**: `@yearly`, `@annually`, `@monthly`, `@weekly`, `@daily`, `@midnight`, `@hourly`, and `@every <duration>`.
- **Evaluation**: `Schedule.matches(t)`, fast field-skipping `Schedule.next(from)` (handles leap years and rejects impossible dates such as Feb 30), and `Schedule.next_n(from, count)`.
- **Scheduler**: `new_scheduler()`, `add_job`, `add_job_seconds`, `remove_job`, `list_jobs`, `next_run`, `run_due(now)`, and channel-stoppable `run_loop(tick_ms, stop_ch)`.

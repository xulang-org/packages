# xu-agent (`agent`)

`packages/agent` 提供多模型状态流转、工具调用编排、跨提供商 `AgentSwarm` 协同、跨平台嵌入式/移动端无网络内存直调运行时、有界情景记忆与会话检查点治理、A2A 委派与 OTLP 链路追踪支持。

## 核心能力

- **跨平台无网络内存直调（嵌入式 / 手机端 / 本地推理内核）**：
  - 全量覆盖四大执行器：`new_local_agent`、`new_local_responses_agent`、`new_local_anthropic_agent`、`new_local_gemini_agent` 及 `is_local()`，零 TCP/HTTP 套接字即可运行同步/流式会话、工作流与混合提供商离线 `AgentSwarm`；
  - 提供 `run_with_local_mcp`、`delegate_to_local_a2a`、`run_handoff_local` 与 `summarize_messages_local`；
- **畸形工具参数拦截、超大上下文防护与 UTF-8 码点安全截断**：
  - 定义硬上限 `MAX_AGENT_INPUT_BYTES`（4 MiB）、`MAX_TOOL_ARGS_BYTES`（1 MiB）、`MAX_TOOL_NAME_BYTES`（256）、`MAX_TOOL_CALLS_PER_TURN`（64）、`MAX_AGENT_TURNS`（256）、`MAX_CHECKPOINT_BYTES`（16 MiB）、`MAX_CHECKPOINT_MESSAGES`（4096）与 `MAX_GRAPH_STEPS`（4096）；
- **受限内存有界情景记忆与 SQLite 会话检查点治理（`memory_store.xu`、`checkpoint_io.xu`）**：
  - `AgentMemory` 提供 `set_max_entries` / `max_entries`、`evicted_count`、`compact()`、`memory_bytes_estimate()`、`len()`、`is_closed()` 与 `close()`，在高频实时语音/端侧助手循环中保持固定内存滑窗；`save_sqlite` 对事务开启、清空、逐条写入与元数据表更新全路径执行错误检查与原子 `rollback`；
  - 新增 `prune_checkpoints_sqlite(path, keep_latest)` 按最近更新时间自动裁剪端侧 SQLite 会话历史检查点，防止长周期运行撑爆嵌入式/移动端闪存；
- **统一连接池 TTL、借出探活与超时重试透传**：四大执行器与 `AgentSwarm` 统一暴露空闲 TTL、借出探活、超时重试、mTLS 证书配置与幂等 `close()`。

## 导入路径

```xu
agent #github.com/xulang-org/packages/agent
```

- **`v1.48.0` 记忆库与会话/状态图检查点断电自愈及 SQLite 校验**：`Session.save_checkpoint_json` 与 `save_graph_checkpoint` 全面切换至 `transport.atomic_write_file`，新增 `load_memory_json_recoverable`、`load_session_checkpoint_recoverable` 与 `load_graph_checkpoint_recoverable`；SQLite 加载路径统一执行 `sqlite.quick_check_conn` 与向量维度/有限性校验。

- **`v1.54.0`（面向 Xu `0.18.2`）技能目录确定性 `sort.strings` 排序**：`workflows_checkpoint.xu` 中 `discover_skills_dir` 切换至标准库 `sort.strings` 无分支排序，移除手写 $O(N^2)$ 字符串比较循环。

- **`v1.59.0` 记忆库与会话/状态图检查点有界 LZ4 压缩持久化与掉电自愈（`compress.xu`）**：新增 `ENCODING_LZ4`、`compress_checkpoint_lz4`、`decompress_checkpoint_lz4_limit`、`AgentMemory.encode_lz4` / `save_lz4` / `decode_memory_lz4_limit` / `load_memory_lz4_limit` / `load_memory_lz4` / `load_memory_lz4_recoverable`（自动根据已存 `mem_<id>` 推进 `next_id` 防冲突）、`Session.encode_checkpoint_lz4` / `save_checkpoint_lz4` / `decode_session_checkpoint_lz4_limit` / `load_session_checkpoint_lz4_limit` / `load_session_checkpoint_lz4` / `load_session_checkpoint_lz4_recoverable` 以及 `encode_graph_checkpoint_lz4` / `save_graph_checkpoint_lz4` / `decode_graph_checkpoint_lz4_limit` / `load_graph_checkpoint_lz4_limit` / `load_graph_checkpoint_lz4` / `load_graph_checkpoint_lz4_recoverable`。

- **`v1.63.0` 多智能体 `AgentSwarm` 边界加固、本地 MCP 并发执行与工作流关闭态预检**：修复 `AgentSwarm.run` 在耗尽 `max_loop` 轮次而未收敛到最终回答时静默返回空文本的漏洞，改为显式抛出 `"agent swarm: max turns exceeded"`；在 `transfer_to_agent` 工具交接与 `HANDOFF:` 文本指令交接双路径新增 `swarm_member_guard_input` 强制执行目标专家成员的 `guard_policy`；在 `tool_exec.xu` 中将并行结果通道容量钳制为 `MAX_TOOL_CALLS_PER_TURN`（`64`）并基于 `local_srv.dup()` 打通 `run_with_local_mcp` 本地 MCP 工具并发执行（`run_mcp_local_async`）；在 `workflows_checkpoint.xu` 中导出 `MAX_WORKFLOW_AGENTS = 64`，补齐 `run_sequential_workflow` / `run_router_workflow` / `run_parallel_workflow` / `run_evaluator_optimizer` 的 `is_closed()` 预检与上下文长度截断，以及 `Agent.run_json_checked` 的空必填键拦截与自修复输入字节预算保护。

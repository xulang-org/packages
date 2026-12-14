# xu-eval

`packages/eval` 提供有界确定性文本匹配指标、RAG Triad / Ragas 检索质量评估、跨平台无网络本地裁判与跨模型 `LLM-as-a-Judge`（Local / OpenAI / Anthropic / Gemini）、消偏成对对比（Debiased Pairwise Comparison）及带生命周期管理的 `eval.Judge` 句柄。

## 核心能力

- **有界确定性指标与双行滚动 DP 防 OOM**：定义 `MAX_EVAL_TEXT_BYTES = 4194304`、`MAX_EVAL_TOKENS = 32768`、`MAX_ROUGE_L_TOKENS = 4096`、`MAX_ECE_BINS = 1024`、`MAX_SCHEMA_ERRORS = 256`、`MAX_DATASET_BYTES = 67108864` 与 `MAX_EVAL_CASES = 100000`；`rouge_l` 采用 $O(\min(M, N))$ 双行滚动动态规划消除二维矩阵分配峰值；`expected_calibration_error` 自动过滤 `NaN` 置信度并约束分箱数；提供 `exact_match`、`token_f1`、`rouge_n`、`bleu_score`、`json_valid_score` 与 Draft 2020-12 `evaluate_json_schema_raw`；
- **跨平台无网络本地直调与跨后端模型裁判**：支持零套接字的 `judge_local`、`compare_local`、`compare_local_debiased`、`evaluate_rag_judge_local`，以及 `judge_openai` / `judge_anthropic` / `judge_gemini`、`compare_*`、`compare_*_debiased` 与 `evaluate_rag_judge_*`（裁判与 Ragas 分数强制做有限性与 `[0.0, 1.0]` 钳位）；
- **本地与池化裁判句柄 `eval.Judge`**：通过 `new_local_judge`、`new_openai_judge`、`new_anthropic_judge`、`new_gemini_judge` 统一封装 `score`、`compare`、`compare_debiased` 与 `evaluate_rag`，并完整透传空闲 TTL（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired` / `idle_connections`）、无副作用 HTTP `HEAD` 借出探活（`set_ping_on_borrow` / `ping_on_borrow` / `probe_http` / `ping`）、超时与指数退避重试（`set_timeout_ns` / `timeout_ns` / `set_max_retries` / `max_retries`）、双向 mTLS（`set_tls_pem` / `set_tls_server_name`）与幂等关闭防重拨保护（`close` / `is_closed`）；
- **批量回归套件**：`EvalCase`、有界 JSONL 数据集加载与 `run_suite` 输出结构化 `EvalSummary`。

## 快速使用

```xu
eval #github.com/xulang-org/packages/eval
openai #github.com/xulang-org/packages/openai

fn main() {
    $j := eval.new_openai_judge(openai.new_client("https://api.openai.com", "sk-demo"), "gpt-4o-mini", 0.8)
    j.set_idle_ttl_ns(30000000000)
    j.set_ping_on_borrow(true)
    j.set_timeout_ns(10000000000)
    j.set_max_retries(2)
    _ := j.close()
}
```

- **`v1.60.0` 池化 `Judge` 出站有界 LZ4 请求与评测集原子 LZ4 持久化**：新增 `eval/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`compress_dataset_lz4`、`decompress_dataset_lz4_limit`、双 inode 原子落盘的 `save_cases_jsonl_lz4` / `load_cases_jsonl_lz4_limit`、`judge_*_lz4`、`compare_*_lz4`、`compare_*_debiased_lz4`、`evaluate_rag_judge_*_lz4`，以及池化 `Judge` 句柄的 `score_lz4`、`compare_lz4`、`compare_debiased_lz4` 与 `evaluate_rag_lz4`。
- **`v1.63.0` Ragas 上下文拼接前预算预检与池化高并发有界 LZ4 批量评测**：导出 `MAX_RAGAS_CONTEXTS = 256`、`MAX_EVAL_BATCH_ITEMS = 256` 与 `MAX_EVAL_BATCH_WORKERS = 32`；在构造 Ragas 提示词前通过 `validate_ragas_inputs` 强制拦截超限上下文数量与累计字节预算，并在 `eval/compress.xu` 新增基于 `j.dup()` 池化复用的确定性保序并发三元组评测器 `Judge.evaluate_rag_batch_lz4(&questions, &answers, &contexts, max_workers)`。

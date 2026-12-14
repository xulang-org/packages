# xu-guardrails (Content Validation, PII Redaction & Local/Pooled SafetyGuard for Xu)

`packages/guardrails` 为嵌入式/手机端本地推理与云端大模型流水线提供零外部依赖的输入输出合规校验、线性复杂度敏感字段脱敏、红队评测与本地/池化安全护栏 `SafetyGuard`。

## 特性

- **超大文本快速失败（Fail-Closed）与线性脱敏**：定义 `MAX_GUARDRAIL_TEXT_BYTES = 4194304`（4 MiB）与 `MAX_REDTEAM_CASES = 16384`，超限输入在 `check_input` / `check_output` / `check_tool_output` / `redact_pii` / `detect_canary_leak` 中一律安全闭锁拦截（`allowed: false`）；`redact_pii` 采用单遍字节缓冲支持邮箱、手机号、二代身份证号（`is_valid_cn_id_checksum`）、银行卡号（Luhn 校验）及 PEM/JWT/Bearer 凭证掩码；
- **文本归一化与确定性规则检查**：内置 Unicode 混淆归一化（`normalize_for_detection`）、越狱注入检测（`detect_prompt_injection`）、基于哈希集合的线性 RAG 忠实度校验（`check_groundedness`）与可配置 `Policy` 策略评估；
- **跨平台无网络本地直调与跨后端模型分类**：提供零网络依赖的 `check_safety_local`、`check_input_strict_local`、`check_output_strict_local` 以及 `check_safety_openai` / `check_safety_anthropic` / `check_safety_gemini`、`check_input_strict*`、`check_output_strict`，分类器 JSON 解析强制要求显式布尔 `"safe"` 字段防止残缺响应误放行；
- **本地与池化护栏句柄 `SafetyGuard`**：通过 `new_local_guard`、`new_openai_guard`、`new_anthropic_guard`、`new_gemini_guard` 提供统一的 `classify`、`check_input`、`check_output` 与 `run_red_team_strict`，并完整支持空闲 TTL（`set_idle_ttl_ns` / `idle_ttl_ns` / `evict_expired` / `idle_connections`）、借出探活（`set_ping_on_borrow` / `ping_on_borrow` / `probe_http` / `ping`）、超时与退避重试（`set_timeout_ns` / `timeout_ns` / `set_max_retries` / `max_retries`）、双向 mTLS（`set_tls_pem` / `set_tls_server_name`）与幂等 `close()` / `is_closed()` 关闭防重拨保护。

## 快速使用

```xu
@main

guardrails #github.com/xulang-org/packages/guardrails

fn main() int {
    txt := "Contact ops@example.com for status."
    res := guardrails.redact_pii(&txt)
    println(res.sanitized_text)
    << 0
}
```

- **`v1.60.0` 池化 `SafetyGuard` 出站有界 LZ4 请求与文本有界编解码**：新增 `guardrails/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`compress_text_lz4`、`decompress_text_lz4_limit`、`check_safety_*_lz4`、`check_input_strict*_lz4`、`check_output_strict_lz4`，以及池化 `SafetyGuard` 句柄的 `classify_lz4`、`check_input_lz4`、`check_output_lz4` 与 `run_red_team_strict_lz4`。
- **`v1.63.0` 安全分类器类别控制字符净化与池化高并发有界 LZ4 红队评测**：在 `parse_safety_classifier_json` 中新增 `sanitize_safety_category`（拒绝控制字符、过长类别并将空串回退为 `"unsafe"`），并在 `guardrails/compress.xu` 导出 `MAX_GUARD_WORKERS = 32` 与确定性保序并发红队评测执行器 `SafetyGuard.run_red_team_concurrent_lz4(&cases, max_workers)`。

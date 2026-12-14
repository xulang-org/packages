# xu-synth

`packages/synth` 提供 SFT、DPO 与 RLVR 合成数据集生成、知识蒸馏、JSONL 编解码、近似去重与池化多后端生成器 `synth.Generator`。

## 核心能力

- **有界样本结构与 O(N) JSONL 编解码**：`SftExample`、`DpoPair`、`RlvrTask`，支持 `format_sft_jsonl`、`parse_sft_jsonl`、`format_dpo_jsonl`、`parse_dpo_jsonl`、`format_rlvr_jsonl`、`parse_rlvr_jsonl`，受 `MAX_SYNTH_TEXT_BYTES = 4194304`（`4 MiB`）、`MAX_SYNTH_DATASET_BYTES = 67108864`（`64 MiB`）与 `MAX_SYNTH_EXAMPLES = 100000` 硬性配额保护；
- **线性哈希去重与质量过滤**：`jaccard_ngram_similarity`（哈希集合 `O(|A| + |B|)` 线性交集，`MAX_NGRAM_TOKENS = 8192`）、`dedup_exact`、`dedup_near_jaccard`（`NaN` 阈值自动回退精确去重）与 `filter_sft_quality`；
- **跨平台无网络内存直调与多后端合成生成**：新增面向嵌入式与移动端本地推理的 `new_local_generator`、`generate_sft_local`、`generate_dpo_pair_local`、`distill_dataset_local` 与 Evol-Instruct 指令演化 `evolve_instruction_local` / `Generator.evolve_instruction`（零套接字、零子进程），并与 OpenAI、Anthropic、Gemini 共享包裹解释文本 JSON 块自愈提取及可验证奖励拒绝采样 `generate_rlvr`（`MAX_RLVR_ATTEMPTS = 64`）；
- **池化与离线统一生成器 `synth.Generator`**：通过 `new_local_generator`、`new_openai_generator`、`new_anthropic_generator`、`new_gemini_generator` 与 `dup()` 封装 `generate_sft`、`generate_dpo_pair`、`distill_dataset`、`evolve_instruction` 与 `generate_rlvr`，完整支持空闲 TTL（`set_idle_ttl_ns` / `evict_expired`）、HTTP `HEAD` 借出探活（`set_ping_on_borrow` / `probe_http`）、超时与指数退避重试（`set_timeout_ns` / `set_max_retries`）、双向 mTLS（`set_tls_pem`）及幂等 `close()` / `is_closed()` 关闭后防重拨守卫。

## 导入路径

```xu
synth #github.com/xulang-org/packages/synth
```

- **`v1.60.0` 池化 `Generator` 出站有界 LZ4 请求与 SFT/DPO 数据集原子掉电自愈 LZ4 落盘**：新增 `synth/compress.xu`，提供 `ENCODING_LZ4 = "lz4"`、`compress_dataset_lz4`、`decompress_dataset_lz4_limit`、双独立 inode（`.tmp`/`fsync`/`.bak`）原子有界 LZ4 落盘与掉电自愈恢复接口（`save_sft_jsonl_lz4`、`load_sft_jsonl_lz4_limit`、`load_sft_jsonl_lz4_recoverable_limit`、`save_dpo_jsonl_lz4`、`load_dpo_jsonl_lz4_limit`）、`generate_sft_*_lz4`、`generate_dpo_pair_*_lz4`、`distill_dataset_*_lz4`，以及池化 `Generator` 句柄的 `generate_sft_lz4`、`generate_dpo_pair_lz4`、`distill_dataset_lz4`、`evolve_instruction_lz4` 与 `generate_rlvr_lz4`。

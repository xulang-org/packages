# xu-llm-metal (GGUF & SafeTensors LLM Inference, Paged KV Cache & LoRA on Metal)

`packages/llm_metal` 构建在 `packages/metal` 之上，提供端到端本地大模型与音频语言模型推理及微调能力，支持零拷贝 `mmap` 加载 GGUF / SafeTensors 权重、多协程并发共享推理、流式采样生成、Paged KV Cache 以及 GPU LoRA 微调。

## 特性

- **零拷贝权重加载与防溢出/防 OOM 前置边界校验**：导出 `MAX_GGUF_TENSORS`（`65536`）、`MAX_GGUF_KV_PAIRS`（`65536`）、`MAX_VOCAB_TOKENS`（`1048576`）、`MAX_BPE_MERGES`（`2097152`）、`MAX_SAFETENSORS_HEADER_BYTES`（`64 MiB`）、`MAX_MODEL_DIM`、`MAX_MODEL_LAYERS`、`MAX_MODEL_SEQ_LEN`（`262144`）、`MAX_TENSOR_ELEMENTS`（`536870912`）与 `MAX_LORA_RANK`（`4096`）；`load_model_mmap`、`load_gguf_mmap` 与 `load_safetensors_mmap` 在预分配宿主切片与调用 `metal.open()` 前严格校验头部张量/KV/词表计数上限、2 的幂 `general.alignment`、张量维度防溢出乘法、有限正值 `rope_theta`/`eps` 及张量偏移边界，并支持一维量化 GGUF 归一化/偏置向量自动反量化为 `F32`；中途加载错误自动回滚全部已分配的 GPU 权重并退役设备句柄；
- **多协程并发共享与父先于子关闭安全**：`MetalModel` 内置通道同步的飞行中引用计数（`inflight_count()` / `is_closed()`），并提供值拷贝安全的 `share_model(m)` -> `SharedMetalModel`（支持 `.dup()` 跨 `xu` 协程传递共享模型并搭配独立 KV 缓存并发推理）；`close()` 立即阻断新请求、等待飞行中批次完成后回收全部权重并通过 `dev.retire()` 退役父设备槽位；
- **词表 ID / 超参越界前置拦截与受限显存全路径零泄漏回滚**：全部文本与音频嵌入预填充（`prefill_tokens`、`prefill_tokens_logits`、`prefill_embeddings_logits`）统一通过分步回滚安全的 `alloc_prefill_scratch` 分配 22 个 `PrefillScratch` 临时矩阵，即使在移动端/嵌入式受限显存或超大 `seq_len * vocab_size` 触发中途分配失败时亦 100% 释放先前已分配矩阵，配合 `LoraTrainScratch` 保证 `Batch`、`Fence` 与全部临时矩阵零泄漏。

## 快速使用

```xu
@main

llm #github.com/xulang-org/packages/llm_metal

fn main() int {
    cfg := llm.default_sample_config()
    println(str(cfg.top_k))
    << 0
}
```

- **`v1.48.0` 掉电截断预检、KV 工作矩阵 OOM 回滚与并发关闭排空**：新增硬件无关的 `validate_gguf_file` 与 `validate_safetensors_file`（拦截嵌套数组深度 `MAX_GGUF_ARRAY_DEPTH = 4`、字符串体积 `MAX_GGUF_STRING_BYTES = 16 MiB`、量化块非 32/256 整数倍错位与张量偏移截断），新增 `kv_scratch.xu` 消除 20 路解码矩阵中途 OOM 句柄泄漏，限制 `encode_text` 输入上限 `MAX_TOKENIZE_INPUT_BYTES = 4 MiB` 与 `MAX_BPE_CHUNK_BYTES = 1024` BPE 分窗，并在 `MetalModel.close()` 中同步阻塞全部并发关闭调用方直至底层资源卸载完成。

- **`v1.62.0` RFC 3629 零拷贝流式 UTF-8 解码、零装箱 `to_f32` Logits 回读与 $O(N \log K)$ 防 `NaN` 采样优化**：`Utf8StreamDecoder` 新增 `is_valid_utf8_piece` 零拷贝快路径、`pending_bytes() int` 以及严格遵循 RFC 3629 最大子部分的 `U+FFFD` 替换（绝不吞噬截断多字节前导后的合法字节，且 `flush()` 自动将尾部未闭合字节输出为 `U+FFFD`）；导出 `MAX_GENERATE_TOKENS = 65536` 并在 `generate`/`generate_stream*`/`generate_text_stream` 全路径强制校验，同时将文本与音频 4 条 Logits 回读热路径由 64 位装箱 `bits()` 全面切换为零装箱 `to_f32()`；`sample_logits` 补齐 `logits` 及 `SampleConfig`（`temperature`、`top_p`、`repeat_penalty`）`NaN`/`+-Inf` 防护、对 `recent` 历史 token 去重惩罚，并用容量 `K` 的 $O(N \log K)$ 小顶堆替代全词表排序。

# xu-metal (Apple Silicon Metal Compute & Autograd Engine for Xu)

`packages/metal` 通过纯 Xu `#ffi`（底层 `metal_native`）直接驱动 macOS Apple Silicon Metal GPU，提供统一内存矩阵、命令批处理（`Batch`）、音频神经声码器算子、量化算子与自动微分训练引擎。

## 特性

- **原生 Metal 加速与严格句柄生命周期**：支持 `Device`、`Buffer`、`Snapshot`、`Fence`、`Batch`、`F32Matrix`、`F32Snapshot`、`F16Matrix` 以及 `Q4Matrix`/`Q5Matrix`/`Q8Matrix`/`Q4KMatrix`/`Q5KMatrix`/`Q6KMatrix` 共 14 类句柄的 `is_closed()` 状态查询、幂等 `close()`（含零/负句柄短路保护）、`Device.retire()`（供上层 `gpu.Device` 与 `llm_metal.MetalModel` 在子矩阵/KV 缓存尚未全部关闭时先行退役父设备句柄槽位，由底层 ARC 维持物理设备直至最末子句柄释放）、`drop()` 自动回收与 `live_handles()` 句柄泄漏诊断；`Device.name()` 与 `Buffer.ints()` 内部临时 `Snapshot` 在读取完成或报错时均立即确定性释放；
- **Transformer 与音频 DSP / 声码器算子覆盖（含前置安全准入）**：包含 GEMM、RMSNorm、LayerNorm、RoPE（含 Interleaved、YaRN 与显式逆频率 `rope_freqs_f32`）、SwiGLU、GEGLU、GELU、SiLU、Softmax、LogSoftmax、FlashAttention / PagedAttention / `bidirectional_attention_f16`、GGUF 量化 GEMV / MoE GEMV，以及 `conv1d_f32` / `conv1d_f32_asym`、`conv_transpose1d_f32` / `conv_transpose1d_f32_crop`、`snake_f32` / `snake_classic_f32`、`leaky_relu_f32`、`tanh_f32`、`adaln_f32`（单发与 `Batch` 版本在进入 FFI 前均强制校验句柄未关闭、卷积步幅/核尺寸/填充/分组边界与 `slope`/`eps`/`scale` 有限标量）；
- **GPU 自动求导与优化器**：内置交叉熵梯度、RMSNorm / SwiGLU 反向传播与 AdamW 原地参数更新。

## 快速使用

```xu
@main

metal #github.com/xulang-org/packages/metal

fn main() int {
    if metal.available() {
        println("Metal GPU available, live=" + str(metal.live_handles()))
    }
    << 0
}
```

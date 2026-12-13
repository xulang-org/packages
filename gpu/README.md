# xu-gpu

`packages/gpu` 跨平台异构计算统一抽象层，封装 Metal（Apple Silicon）、CUDA、Vulkan SPIR-V 与纯 Xu CPU 参考算子，对外提供统一的设备、稠密/量化矩阵、跨 4 后端音频 DSP / 神经声码器算子、跨后端 LoRA 训练与推理生命周期及边界安全算子。

## 核心能力

- **跨后端父子生命周期令牌与同后端跨设备隔离**：`open_auto` / `open_backend("metal"|"cuda"|"vulkan"|"cpu")` 为每个 `Device` 分配单调唯一的 `device_id()` 与通道状态锁；`Device`、`F32Matrix`、`Q4Matrix`、`Q5Matrix`、`Q8Matrix`、`Q4KMatrix`、`Q5KMatrix`、`Q6KMatrix` 与 `LoRA` 全部统一提供幂等 `close()`、`is_closed() bool` 及 `is_device_alive() bool`。父 `Device.close()` 先于子矩阵或 `LoRA` 关闭时，全部 4 类后端统一拦截孤儿子句柄的 `write_*` / `copy_*` 与算子调用（`parent device closed`），并严格拦截同后端不同 `Device` 实例间的跨设备矩阵混用（`matrix belongs to a different device`）；
- **稠密、归一化、采样与激活算子（含防溢出维度上限与有限标量一致性）**：统一强制 `MAX_MATRIX_DIM = 262144`、`MAX_MATRIX_ELEMENTS = 536870912`、`MAX_GPU_BUFFER_BYTES = 2147483648`、`MAX_LORA_RANK = 4096`（导出 `check_f32_matrix_dims` / `check_quant_matrix_dims` 防 64 位乘法溢出）；提供 `gemm_f32`、`gemm_f32_nt`、`gemm_f32_tn`、`add_f32`、`mul_f32`、`scale_f32`（跨 4 后端一致拦截非有限 `alpha`）、`rmsnorm_f32`（拦截非正/非有限 `eps`）、`softmax_f32`（含 0 列安全短路）、`swiglu_f32`、`rope_f32`（拦截负 `pos_offset` 与非正/非有限 `theta`）、`embedding_f32`（词表 ID 越界校验）与 `argmax_f32`；
- **跨 4 后端音频 DSP 与神经声码器算子套件（`audio_ops.xu`、`cpu_audio_ref.xu`）**：跨 `BACKEND_METAL`、`BACKEND_CUDA`、`BACKEND_VULKAN` 与 `BACKEND_CPU` 100% 统一提供 `conv1d_f32`、`conv1d_f32_nobias`、`conv1d_f32_asym`、`conv1d_f32_asym_nobias`、`conv_transpose1d_f32`、`conv_transpose1d_f32_nobias`、`conv_transpose1d_f32_crop`、`conv_transpose1d_f32_crop_nobias`、`snake_f32`、`snake_classic_f32`、`leaky_relu_f32`、`tanh_f32`、`adaln_f32` 与 `rope_freqs_f32`，严格执行输出序列长度防溢出、分组通道匹配、有限标量校验与 Metal/CPU 数值等价性；
- **全量 GGUF 量化矩阵与 GEMV 算子**：完整覆盖 `matrix_q4_0` / `gemv_q4_0_f32`、`matrix_q5_0` / `gemv_q5_0_f32`、`matrix_q8_0` / `gemv_q8_0_f32`、`matrix_q4_k` / `gemv_q4_k_f32`、`matrix_q5_k` / `gemv_q5_k_f32`、`matrix_q6_k` / `gemv_q6_k_f32`；
- **跨后端 LoRA 推理与 AdamW 微调回滚**：提供 `lora_add_f32`、`cross_entropy_grad_f32`、`adamw_step_f32` 与跨后端 `LoRA` 适配器，在任意异常路径下完整回滚全部临时矩阵且不污染优化器步数 `step`。

## 导入路径

```xu
gpu #github.com/xulang-org/packages/gpu
```

- **`v1.48.0` 设备飞行中引用计数并发关闭屏障、跨协程共享句柄与有限值矩阵校验**：为 `Device` 增加 `pin`/`unpin`/`inflight_count`/`lease` 引用计数与并发 `close()` 排空等待机制，并新增无拷贝跨协程安全句柄 `DeviceLease` 与 `SharedDevice`（`share_device`），确保多协程并发分配、算子执行与多协程并发 `close()` 排空后再销毁底层原生句柄；新增 `check_finite_f32_values`、`check_finite_f32_bits`、`F32Matrix.write_f32_checked` 与 `F32Matrix.validate_finite`。

- **`v1.62.0` 进程槽位无锁原子设备 ID、无上限并发 `close()` 唤醒队列与零装箱矩阵行回读**：将 `next_gpu_dev_id()` 由 `time.now()` 忙等自旋升级为独立 FFI 进程槽位（`github.com/xulang-org/packages/gpu`）上的无锁 CAS 递增；将 `Device.close()` 固定 `cap: 256` 排空通知通道替换为逐等待者 `close_waiters` 唤醒列表，彻底消除超 `256` 个并发 `close()` 调用方的潜在死锁；将 `F32Matrix.validate_finite()` 由 64 位装箱 `bits()` 切换为零装箱 `to_f32()`，并新增零分配单行回读方法 `F32Matrix.copy_row_f32(row int, out $&[]f32) int`。

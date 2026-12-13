# xu-cuda-native (Zero-C-Wrapper NVIDIA CUDA Driver, NVRTC & cuBLAS for Xu)

`packages/cuda_native` 基于 Xu 标准库 `#ffi` 与 `#ffi/dl`（独立进程槽位 `SLOT = 7`）直接绑定 NVIDIA Driver API（`libcuda`）、运行时编译（`libnvrtc`）与 `libcublas`。

## 特性与 FFI 生命周期契约

- **动态探测、存活句柄计数与优雅降级**：运行时通过 `is_loaded()`、`available()`、`has_nvrtc()`、`has_cublas()` 自动探测环境，`cuInit` 或符号加载失败自动 `dlclose` 回滚；通过 `live_handles()` 实时观测未关闭的 `CudaDevice`、`CudaBuffer` 与用户 `CudaModule` 数量；
- **父子上下文生命周期令牌与任意顺序安全关闭**：`CudaDevice`、`CudaBuffer`、`CudaModule` 统一提供 `is_closed()` 与幂等 `close()`（另提供 `CudaBuffer.is_device_alive()` 与 `CudaFunction.is_valid()`）；通过原子引用计数上下文令牌避免 `CudaDevice.close()` 先销毁 `CUcontext` 后子缓冲区或模块读写/关闭访问悬垂上下文指针；
- **全原子内核加载回滚、防溢出显存分配上限与有限标量拦截**：导出 `MAX_CUDA_ALLOC_BYTES = 2147483648`、`MAX_CUDA_F32_ELEMENTS = 536870912`、`MAX_CUDA_MATRIX_DIM = 262144` 及 `check_f32_elements` / `check_matrix_bytes`，在 `alloc_bytes`、`alloc_f32` 与全部 15 个算子中阻断 64 位乘法溢出并拦截非有限 `scale_f32` `alpha`、非正/非有限 `rmsnorm_f32` `eps` 与 `rope_f32` `theta`；`ensure_llm_kernels()` 在全部 15 个内核符号解析成功后才提交 `llm_mod`，任一符号失败立即 `cuModuleUnload` 回滚。

## 快速使用

```xu
@main

cuda #github.com/xulang-org/packages/cuda_native

fn main() int {
    println("CUDA available: " + str(cuda.available()) + ", live=" + str(cuda.live_handles()))
    << 0
}
```

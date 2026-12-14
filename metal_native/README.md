# metal_native (Xu FFI Bridge for Apple Metal & MPS)

`packages/metal_native` 是 `packages/metal` 的纯 Xu `#ffi` / `#ffi/dl` 原生符号绑定层（独立占用进程槽位 `SLOT = 6`）。Objective-C / Metal / MPS 内核实现位于 `metal/native/bridge.m`，通过 `python3 metal/native/build.py` 构建为 `libxu_metal.dylib` 后由本包按需原子加载（可通过环境变量 `XU_METAL_LIBRARY` 覆盖动态库路径）。

## 生命周期与 FFI 安全契约

- **无副作用加载探测与句柄诊断**：提供 `is_loaded() bool`（不触发 `dlopen`）、`available() int`、`abi_version() int` 与 `live_handles() int`；符号解析中途缺失任一导出符号时自动执行 `ffi.dlclose` 回滚；
- **Span 边界与零句柄释放短路**：宿主机 `i64` / `u8` / `f32` 跨 FFI Span 辅助函数严格拦截负数长度并对零长切片写入空数据指针；`device_release`、`buffer_release`、`fence_dispose`、`batch_release` 及全部稠密/量化矩阵 `*_release` 对 `handle <= 0` 立即零开销短路返回 `0`，避免析构阶段触发多余动态库加载。

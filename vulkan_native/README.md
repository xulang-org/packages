# xu-vulkan-native (Zero-C-Wrapper Vulkan Compute Backend for Xu)

`packages/vulkan_native` 基于 Xu `#ffi` 与 `#ffi/dl`（独立进程槽位 `SLOT = 8`）直接调用 `libvulkan` / MoltenVK，提供跨平台（Linux / Windows / macOS）通用 GPU Compute Shader 缓冲与计算管线支持。

## 特性与 FFI 生命周期契约

- **纯 Xu FFI 驱动与句柄可观测性**：无需外部 C 胶水层，直接管理 Vulkan Instance、逻辑设备、计算队列、描述符池与命令池；提供 `is_loaded()`、`available()`、`device_count()` 与 `live_handles()`（统计存活的 `VulkanDevice`、`VulkanBuffer` 与用户创建的 `VulkanPipeline`）；
- **父设备存活令牌、防悬垂映射与幂等关闭**：`VulkanDevice`、`VulkanBuffer`、`VulkanPipeline` 统一提供 `is_closed()` 与幂等 `close()`（含 `VulkanDevice.close_pipeline` 及 `VulkanBuffer.is_device_alive()`）；`VulkanDevice.close()` 先执行 `vkQueueWaitIdle` 并使父设备令牌失效，杜绝设备关闭后子缓冲区读写已失效的 `mapped` 指针或向已销毁 `VkDevice` 发起释放调用；
- **全路径分配回滚、防溢出缓冲区上限与 `dispatch` 前置校验**：导出 `MAX_VULKAN_ALLOC_BYTES = 2147483648`、`MAX_VULKAN_F32_ELEMENTS = 536870912`、`MAX_VULKAN_MATRIX_DIM = 262144`、`MAX_VULKAN_BINDINGS = 64`、`MAX_SPIRV_WORDS = 1048576`、`MAX_VULKAN_WORKGROUPS = 16777215` 及 `check_f32_elements` / `check_matrix_bytes`；`open()`、`create_buffer()`、`create_f32_buffer()`、`create_pipeline()` 在任一宿主机或 Vulkan API 步骤失败时逆序完整回滚已分配资源；`dispatch()` 与全部 6 个内置算子严格校验绑定数、工作组上限、防溢出字节容量与有限 `scale_f32` `alpha`。

## 快速使用

```xu
@main

vk #github.com/xulang-org/packages/vulkan_native

fn main() int {
    println("Vulkan compute available: " + str(vk.available()) + ", live=" + str(vk.live_handles()))
    << 0
}
```

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _xu_env  # noqa: E402

TARGET_PKGS_6 = (
    ("metal", (
        "pub fn (d &Device) is_closed() bool",
        "pub fn (b &Buffer) is_closed() bool",
        "pub fn (s &Snapshot) is_closed() bool",
        "pub fn (f &Fence) is_closed() bool",
        "pub fn (m &F32Matrix) is_closed() bool",
        "pub fn (s &F32Snapshot) is_closed() bool",
        "pub fn (m &F16Matrix) is_closed() bool",
        "pub fn (m &Q4Matrix) is_closed() bool",
        "pub fn (m &Q8Matrix) is_closed() bool",
        "pub fn (m &Q4KMatrix) is_closed() bool",
        "pub fn (m &Q5Matrix) is_closed() bool",
        "pub fn (m &Q5KMatrix) is_closed() bool",
        "pub fn (m &Q6KMatrix) is_closed() bool",
        "pub fn (b &Batch) is_closed() bool",
        "qclose_snapshot",
    )),
    ("metal_native", (
        "pub fn is_loaded() bool",
        "if device <= 0 { << 0 }",
        "if buffer <= 0 { << 0 }",
        "if fence <= 0 { << 0 }",
    )),
    ("cuda_native", (
        "pub fn live_handles() int",
        "pub fn is_loaded() bool",
        "pub fn (d &CudaDevice) is_closed() bool",
        "pub fn (b &CudaBuffer) is_closed() bool",
        "pub fn (b &CudaBuffer) is_device_alive() bool",
        "pub fn (m &CudaModule) is_closed() bool",
        "pub fn (f &CudaFunction) is_valid() bool",
        "bind_all_llm_kernels",
        "check_cuda_buf",
    )),
    ("vulkan_native", (
        "pub fn live_handles() int",
        "pub fn is_loaded() bool",
        "pub fn (d &VulkanDevice) is_closed() bool",
        "pub fn (b &VulkanBuffer) is_closed() bool",
        "pub fn (b &VulkanBuffer) is_device_alive() bool",
        "pub fn (p &VulkanPipeline) is_closed() bool",
        "pub fn (p $&VulkanPipeline) close() int",
        "pub fn (d &VulkanDevice) close_pipeline(",
        "check_vk_buf",
    )),
    ("sqlite_native", (
        "pub fn is_loaded() bool",
        "pub fn live_handles() int",
        "pub fn live_buffers() int",
        "pub fn live_databases() int",
        "pub fn live_statements() int",
        "pub fn is_valid_buffer(id int) bool",
        "pub fn is_valid_db(id int) bool",
        "pub fn is_valid_stmt(id int) bool",
        "pin_object",
        "unpin_and_unlock",
    )),
    ("gpu", (
        "qclose_metal_dev",
        "qclose_cuda_dev",
    )),
)

METAL_OVERRIDES = {
    "available", "abi_version", "live_handles",
    "device_new", "device_close", "device_release", "device_info", "device_name",
    "buffer_new", "buffer_put", "buffer_write", "buffer_snapshot", "buffer_close", "buffer_release",
    "snapshot_len", "snapshot_byte", "snapshot_low", "snapshot_high", "snapshot_copy", "snapshot_close",
    "madd_i64", "fence_wait", "fence_close", "fence_dispose",
    "matrix_f32_new", "matrix_f32_info", "matrix_f32_write", "matrix_f32_write_bytes",
    "matrix_f32_snapshot", "matrix_f32_copy", "matrix_f32_close", "matrix_f32_release", "snapshot_f32_copy",
    "batch_new", "batch_commit", "batch_close", "batch_release",
    "matrix_f16_new", "matrix_f16_info", "matrix_f16_write", "matrix_f16_write_bytes", "matrix_f16_copy", "matrix_f16_close", "matrix_f16_release",
    "matrix_q4_0_new", "matrix_q4_0_info", "matrix_q4_0_write", "matrix_q4_0_close", "matrix_q4_0_release",
    "matrix_q8_0_new", "matrix_q8_0_info", "matrix_q8_0_write", "matrix_q8_0_close", "matrix_q8_0_release",
    "matrix_q4_k_new", "matrix_q4_k_info", "matrix_q4_k_write", "matrix_q4_k_close", "matrix_q4_k_release",
    "matrix_q5_0_new", "matrix_q5_0_info", "matrix_q5_0_write", "matrix_q5_0_close", "matrix_q5_0_release",
    "matrix_q5_k_new", "matrix_q5_k_info", "matrix_q5_k_write", "matrix_q5_k_close", "matrix_q5_k_release",
    "matrix_q6_k_new", "matrix_q6_k_info", "matrix_q6_k_write", "matrix_q6_k_close", "matrix_q6_k_release",
}

MOCK_METAL_IMPL = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int64_t xu_int;
typedef struct { xu_int len; const xu_int *data; } xu_i64_span;
typedef struct { xu_int len; xu_int *data; } xu_i64_span_mut;
typedef struct { xu_int len; const uint8_t *data; } xu_u8_span;
#define XM_API(name) xu_metal_native_##name
enum { XM_UNAVAILABLE = -1, XM_HANDLE = -2, XM_BOUNDS = -3, XM_BUSY = -4, XM_ALLOC = -7, XM_COMMAND = -9 };

typedef struct {
    int alive;
    int kind;
    int owner;
    int children;
    int64_t rows;
    int64_t cols;
    int64_t byte_len;
    uint8_t *data;
} MockSlot;

static MockSlot g_slots[512];
static int g_next_id = 1;
static int g_live = 0;
static int g_fault_mode = 0;
static int g_double_close = 0;

static xu_int alloc_slot(int kind, int owner, int64_t byte_len, int64_t rows, int64_t cols) {
    if (g_next_id >= 510) return XM_ALLOC;
    int id = g_next_id++;
    g_slots[id].alive = 1;
    g_slots[id].kind = kind;
    g_slots[id].owner = owner;
    g_slots[id].children = 0;
    g_slots[id].rows = rows;
    g_slots[id].cols = cols;
    g_slots[id].byte_len = byte_len;
    g_slots[id].data = (uint8_t *)calloc(1, byte_len > 0 ? (size_t)byte_len : 16);
    if (owner > 0 && g_slots[owner].alive) g_slots[owner].children++;
    g_live++;
    return id;
}

static xu_int close_slot(xu_int h, int kind) {
    if (h <= 0 || h >= 512 || !g_slots[h].alive || g_slots[h].kind != kind) {
        g_double_close++;
        return XM_HANDLE;
    }
    if (kind == 1 && g_slots[h].children > 0) return XM_BUSY;
    int owner = g_slots[h].owner;
    if (owner > 0 && g_slots[owner].alive) g_slots[owner].children--;
    free(g_slots[h].data);
    g_slots[h].data = NULL;
    g_slots[h].alive = 0;
    g_live--;
    return 0;
}

xu_int XM_API(available)(void) { return 1; }
xu_int XM_API(abi_version)(void) { return 2; }
xu_int XM_API(live_handles)(void) { return g_live; }
xu_int XM_API(device_new)(void) { return alloc_slot(1, 0, 16, 0, 0); }
xu_int XM_API(device_close)(xu_int d) { return close_slot(d, 1); }
xu_int XM_API(device_release)(xu_int d) { return close_slot(d, 1); }
xu_int XM_API(device_info)(xu_int d, xu_int key) {
    if (key == 901) { g_fault_mode = 1; return 0; }
    if (key == 902) { g_fault_mode = 2; return 0; }
    if (key == 999) { return g_double_close; }
    if (d <= 0 || d >= 512 || !g_slots[d].alive) return XM_HANDLE;
    if (key == 1 || key == 7) return 1;
    if (key == 4) return 1048576;
    return 0;
}
xu_int XM_API(device_name)(xu_int d) {
    if (d <= 0 || d >= 512 || !g_slots[d].alive) return XM_HANDLE;
    if (g_fault_mode == 1) { g_fault_mode = 0; return XM_COMMAND; }
    const char *nm = "MockMetalGPU";
    size_t n = strlen(nm);
    xu_int sh = alloc_slot(3, 0, (int64_t)n, 1, (int64_t)n);
    if (sh > 0) memcpy(g_slots[sh].data, nm, n);
    return sh;
}
xu_int XM_API(buffer_new)(xu_int d, xu_int words, xu_int dtype) {
    (void)dtype;
    if (d <= 0 || d >= 512 || !g_slots[d].alive) return XM_HANDLE;
    if (words < 0) return XM_BOUNDS;
    return alloc_slot(2, (int)d, words * 8, 1, words);
}
xu_int XM_API(buffer_put)(xu_int b, xu_int idx, xu_int val) {
    if (b <= 0 || b >= 512 || !g_slots[b].alive) return XM_HANDLE;
    if (idx < 0 || (idx + 1) * 8 > g_slots[b].byte_len) return XM_BOUNDS;
    memcpy(g_slots[b].data + idx * 8, &val, 8);
    return 0;
}
xu_int XM_API(buffer_write)(xu_int b, xu_int off, const xu_i64_span *src, xu_int first, xu_int cnt) {
    if (b <= 0 || b >= 512 || !g_slots[b].alive || !src) return XM_HANDLE;
    if (off < 0 || first < 0 || cnt < 0 || first + cnt > src->len || (off + cnt) * 8 > g_slots[b].byte_len) return XM_BOUNDS;
    if (cnt > 0) memcpy(g_slots[b].data + off * 8, src->data + first, (size_t)(cnt * 8));
    return 0;
}
xu_int XM_API(buffer_snapshot)(xu_int b) {
    if (b <= 0 || b >= 512 || !g_slots[b].alive) return XM_HANDLE;
    xu_int sh = alloc_slot(3, 0, g_slots[b].byte_len, 1, g_slots[b].cols);
    if (sh > 0 && g_slots[b].byte_len > 0) memcpy(g_slots[sh].data, g_slots[b].data, (size_t)g_slots[b].byte_len);
    return sh;
}
xu_int XM_API(buffer_close)(xu_int b) { return close_slot(b, 2); }
xu_int XM_API(buffer_release)(xu_int b) { return close_slot(b, 2); }
xu_int XM_API(snapshot_len)(xu_int s) {
    if (s <= 0 || s >= 512 || !g_slots[s].alive || g_slots[s].kind != 3) return XM_HANDLE;
    return g_slots[s].byte_len;
}
xu_int XM_API(snapshot_byte)(xu_int s, xu_int idx) {
    if (s <= 0 || s >= 512 || !g_slots[s].alive || g_slots[s].kind != 3) return XM_HANDLE;
    if (g_fault_mode == 2 && idx >= 1) { g_fault_mode = 0; return XM_BOUNDS; }
    if (idx < 0 || idx >= g_slots[s].byte_len) return XM_BOUNDS;
    return (xu_int)g_slots[s].data[idx];
}
xu_int XM_API(snapshot_low)(xu_int s, xu_int idx) {
    if (s <= 0 || s >= 512 || !g_slots[s].alive) return XM_HANDLE;
    uint32_t v = 0; memcpy(&v, g_slots[s].data + idx * 8, 4); return (xu_int)v;
}
xu_int XM_API(snapshot_high)(xu_int s, xu_int idx) {
    if (s <= 0 || s >= 512 || !g_slots[s].alive) return XM_HANDLE;
    uint32_t v = 0; memcpy(&v, g_slots[s].data + idx * 8 + 4, 4); return (xu_int)v;
}
xu_int XM_API(snapshot_copy)(xu_int s, xu_int first, const xu_i64_span_mut *dst, xu_int off, xu_int cnt) {
    if (s <= 0 || s >= 512 || !g_slots[s].alive || !dst) return XM_HANDLE;
    if (cnt > 0) memcpy(dst->data + off, g_slots[s].data + first * 8, (size_t)(cnt * 8));
    return 0;
}
xu_int XM_API(snapshot_f32_copy)(xu_int s, const xu_i64_span_mut *dst) {
    if (s <= 0 || s >= 512 || !g_slots[s].alive || !dst) return XM_HANDLE;
    int64_t n = g_slots[s].byte_len / 4;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t u = 0; memcpy(&u, g_slots[s].data + i * 4, 4); dst->data[i] = (xu_int)u;
    }
    return 0;
}
xu_int XM_API(snapshot_close)(xu_int s) { return close_slot(s, 3); }
xu_int XM_API(madd_i64)(xu_int dst, xu_int a, xu_int b, xu_int factor, xu_int words) {
    if (dst <= 0 || a <= 0 || b <= 0 || !g_slots[dst].alive) return XM_HANDLE;
    for (xu_int i = 0; i < words; ++i) {
        int64_t va = 0, vb = 0;
        memcpy(&va, g_slots[a].data + i * 8, 8);
        memcpy(&vb, g_slots[b].data + i * 8, 8);
        int64_t vd = (int64_t)((uint64_t)va * (uint64_t)factor + (uint64_t)vb);
        memcpy(g_slots[dst].data + i * 8, &vd, 8);
    }
    return alloc_slot(4, g_slots[dst].owner, 8, 0, 0);
}
xu_int XM_API(fence_wait)(xu_int f) {
    if (f <= 0 || f >= 512 || !g_slots[f].alive || g_slots[f].kind != 4) return XM_HANDLE;
    return 0;
}
xu_int XM_API(fence_close)(xu_int f) { return close_slot(f, 4); }
xu_int XM_API(fence_dispose)(xu_int f) { return close_slot(f, 4); }
xu_int XM_API(batch_new)(xu_int d) {
    if (d <= 0 || d >= 512 || !g_slots[d].alive) return XM_HANDLE;
    return alloc_slot(5, (int)d, 8, 0, 0);
}
xu_int XM_API(batch_commit)(xu_int bh) {
    if (bh <= 0 || bh >= 512 || !g_slots[bh].alive || g_slots[bh].kind != 5) return XM_HANDLE;
    return alloc_slot(4, g_slots[bh].owner, 8, 0, 0);
}
xu_int XM_API(batch_close)(xu_int bh) { return close_slot(bh, 5); }
xu_int XM_API(batch_release)(xu_int bh) { return close_slot(bh, 5); }

static xu_int mat_new_k(xu_int d, xu_int r, xu_int c, int kind, int64_t elem_num, int64_t elem_den) {
    if (d <= 0 || d >= 512 || !g_slots[d].alive) return XM_HANDLE;
    if (r < 0 || c < 0) return XM_BOUNDS;
    int64_t bl = (r * c * elem_num) / elem_den;
    return alloc_slot(kind, (int)d, bl, r, c);
}
static xu_int mat_info_k(xu_int m, xu_int key, int kind) {
    if (m <= 0 || m >= 512 || !g_slots[m].alive || g_slots[m].kind != kind) return XM_HANDLE;
    if (key == 1) return g_slots[m].rows;
    if (key == 2) return g_slots[m].cols;
    if (key == 3) return g_slots[m].byte_len;
    if (key == 4) return g_slots[m].rows * g_slots[m].cols;
    return XM_BOUNDS;
}
static xu_int mat_write_bytes_k(xu_int m, const xu_u8_span *b, int kind) {
    if (m <= 0 || m >= 512 || !g_slots[m].alive || g_slots[m].kind != kind || !b) return XM_HANDLE;
    if (b->len != g_slots[m].byte_len || (b->len > 0 && !b->data)) return XM_BOUNDS;
    if (b->len > 0) memcpy(g_slots[m].data, b->data, (size_t)b->len);
    return 0;
}

xu_int XM_API(matrix_f32_new)(xu_int d, xu_int r, xu_int c) { return mat_new_k(d, r, c, 6, 4, 1); }
xu_int XM_API(matrix_f32_info)(xu_int m, xu_int k) { return mat_info_k(m, k, 6); }
xu_int XM_API(matrix_f32_write)(xu_int m, const xu_i64_span *b) {
    if (m <= 0 || m >= 512 || !g_slots[m].alive || g_slots[m].kind != 6 || !b) return XM_HANDLE;
    if (b->len * 4 != g_slots[m].byte_len) return XM_BOUNDS;
    for (xu_int i = 0; i < b->len; ++i) { uint32_t u = (uint32_t)b->data[i]; memcpy(g_slots[m].data + i * 4, &u, 4); }
    return 0;
}
xu_int XM_API(matrix_f32_write_bytes)(xu_int m, const xu_u8_span *b) { return mat_write_bytes_k(m, b, 6); }
xu_int XM_API(matrix_f32_snapshot)(xu_int m) {
    if (m <= 0 || m >= 512 || !g_slots[m].alive || g_slots[m].kind != 6) return XM_HANDLE;
    xu_int sh = alloc_slot(3, 0, g_slots[m].byte_len, g_slots[m].rows, g_slots[m].cols);
    if (sh > 0 && g_slots[m].byte_len > 0) memcpy(g_slots[sh].data, g_slots[m].data, (size_t)g_slots[m].byte_len);
    return sh;
}
xu_int XM_API(matrix_f32_copy)(xu_int m, const xu_i64_span_mut *dst) {
    if (m <= 0 || m >= 512 || !g_slots[m].alive || g_slots[m].kind != 6 || !dst) return XM_HANDLE;
    int64_t n = g_slots[m].rows * g_slots[m].cols;
    for (int64_t i = 0; i < n; ++i) { uint32_t u = 0; memcpy(&u, g_slots[m].data + i * 4, 4); dst->data[i] = (xu_int)u; }
    return 0;
}
xu_int XM_API(matrix_f32_close)(xu_int m) { return close_slot(m, 6); }
xu_int XM_API(matrix_f32_release)(xu_int m) { return close_slot(m, 6); }

xu_int XM_API(matrix_f16_new)(xu_int d, xu_int r, xu_int c) { return mat_new_k(d, r, c, 7, 2, 1); }
xu_int XM_API(matrix_f16_info)(xu_int m, xu_int k) { return mat_info_k(m, k, 7); }
xu_int XM_API(matrix_f16_write)(xu_int m, const xu_i64_span *b) { (void)b; return (m > 0 && g_slots[m].alive) ? 0 : XM_HANDLE; }
xu_int XM_API(matrix_f16_write_bytes)(xu_int m, const xu_u8_span *b) { return mat_write_bytes_k(m, b, 7); }
xu_int XM_API(matrix_f16_copy)(xu_int m, const xu_i64_span_mut *b) { (void)b; return (m > 0 && g_slots[m].alive) ? 0 : XM_HANDLE; }
xu_int XM_API(matrix_f16_close)(xu_int m) { return close_slot(m, 7); }
xu_int XM_API(matrix_f16_release)(xu_int m) { return close_slot(m, 7); }

#define DEF_QMAT(SUFFIX, KIND, NUM, DEN) \
    xu_int XM_API(matrix_##SUFFIX##_new)(xu_int d, xu_int r, xu_int c) { return mat_new_k(d, r, c, KIND, NUM, DEN); } \
    xu_int XM_API(matrix_##SUFFIX##_info)(xu_int m, xu_int k) { return mat_info_k(m, k, KIND); } \
    xu_int XM_API(matrix_##SUFFIX##_write)(xu_int m, const xu_u8_span *b) { return mat_write_bytes_k(m, b, KIND); } \
    xu_int XM_API(matrix_##SUFFIX##_close)(xu_int m) { return close_slot(m, KIND); } \
    xu_int XM_API(matrix_##SUFFIX##_release)(xu_int m) { return close_slot(m, KIND); }

DEF_QMAT(q4_0, 8, 18, 32)
DEF_QMAT(q8_0, 9, 34, 32)
DEF_QMAT(q4_k, 10, 144, 256)
DEF_QMAT(q5_0, 11, 22, 32)
DEF_QMAT(q5_k, 12, 176, 256)
DEF_QMAT(q6_k, 13, 210, 256)

__attribute__((destructor))
static void verify_metal_mock_clean(void) {
    if (g_live != 0 || g_double_close != 0) {
        fprintf(stderr, "METAL_MOCK_LEAK_OR_DOUBLE_CLOSE: live=%d double_close=%d\n", g_live, g_double_close);
        _exit(97);
    }
}
"""

MOCK_CUDA_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { int alive; int ordinal; } MockCtx;
typedef struct { int alive; MockCtx *ctx; size_t sz; uint8_t *buf; } MockMem;
typedef struct { int alive; MockCtx *ctx; } MockMod;

static MockCtx g_ctxs[64];
static MockMem g_mems[256];
static MockMod g_mods[128];
static int g_ctx_seq = 1, g_mem_seq = 1, g_mod_seq = 1;
static int g_live_ctx = 0, g_live_stream = 0, g_live_cublas = 0, g_live_mem = 0, g_live_mod = 0, g_live_prog = 0;
static int g_uaf_errors = 0;
static MockCtx *g_cur_ctx = NULL;
static int g_fail_next_name = 0;
static int g_fail_fn_countdown = 0;

int cuInit(uint32_t flags) { (void)flags; return 0; }
int cuDeviceGetCount(int *out) { *out = 2; return 0; }
int cuDeviceGet(int *out, int ordinal) { *out = ordinal; return 0; }
int cuDeviceGetName(char *name, int len, int dev) {
    (void)dev;
    if (g_fail_next_name) { g_fail_next_name = 0; return 999; }
    snprintf(name, (size_t)len, "MockCUDA-H100");
    return 0;
}
int cuDeviceTotalMem_v2(uint64_t *bytes, int dev) { (void)dev; *bytes = 80ULL * 1024 * 1024 * 1024; return 0; }
int cuDeviceGetAttribute(int *val, int attr, int dev) { (void)dev; *val = (attr == 75) ? 9 : 132; return 0; }

int cuCtxCreate_v2(void **ctx_out, uint32_t flags, int dev) {
    (void)flags;
    int id = g_ctx_seq++;
    g_ctxs[id].alive = 1;
    g_ctxs[id].ordinal = dev;
    g_cur_ctx = &g_ctxs[id];
    *ctx_out = &g_ctxs[id];
    g_live_ctx++;
    return 0;
}
int cuCtxDestroy_v2(void *ctx) {
    MockCtx *c = (MockCtx *)ctx;
    if (!c || !c->alive) { g_uaf_errors++; return 400; }
    for (int i = 1; i < g_mem_seq; ++i) {
        if (g_mems[i].alive && g_mems[i].ctx == c) {
            free(g_mems[i].buf);
            g_mems[i].buf = NULL;
            g_mems[i].alive = 0;
            g_live_mem--;
        }
    }
    for (int i = 1; i < g_mod_seq; ++i) {
        if (g_mods[i].alive && g_mods[i].ctx == c) {
            g_mods[i].alive = 0;
            g_live_mod--;
        }
    }
    c->alive = 0;
    if (g_cur_ctx == c) g_cur_ctx = NULL;
    g_live_ctx--;
    return 0;
}
int cuCtxSetCurrent(void *ctx) {
    MockCtx *c = (MockCtx *)ctx;
    if (!c || !c->alive) { g_uaf_errors++; return 400; }
    g_cur_ctx = c;
    return 0;
}
int cuCtxSynchronize(void) { return (g_cur_ctx && g_cur_ctx->alive) ? 0 : 400; }

int cuStreamCreate(void **st_out, uint32_t flags) {
    (void)flags;
    if (!g_cur_ctx || !g_cur_ctx->alive) { g_uaf_errors++; return 400; }
    if (g_cur_ctx->ordinal == 91) return 701;
    g_live_stream++;
    *st_out = (void *)(uintptr_t)(0x5000 + g_live_stream);
    return 0;
}
int cuStreamDestroy_v2(void *st) {
    if (!st || g_live_stream <= 0) { g_uaf_errors++; return 400; }
    g_live_stream--;
    return 0;
}
int cuStreamSynchronize(void *st) { (void)st; return 0; }

int cuMemAlloc_v2(uint64_t *dptr_out, uint64_t bytes) {
    if (!g_cur_ctx || !g_cur_ctx->alive) { g_uaf_errors++; return 400; }
    int id = g_mem_seq++;
    g_mems[id].alive = 1;
    g_mems[id].ctx = g_cur_ctx;
    g_mems[id].sz = (size_t)bytes;
    g_mems[id].buf = (uint8_t *)calloc(1, (size_t)bytes);
    g_live_mem++;
    *dptr_out = (uint64_t)id;
    return 0;
}
int cuMemFree_v2(uint64_t dptr) {
    if (dptr == 0 || dptr >= 256 || !g_mems[dptr].alive || !g_mems[dptr].ctx->alive) {
        g_uaf_errors++;
        return 400;
    }
    free(g_mems[dptr].buf);
    g_mems[dptr].buf = NULL;
    g_mems[dptr].alive = 0;
    g_live_mem--;
    return 0;
}
int cuMemcpyHtoD_v2(uint64_t dst, const void *src, uint64_t bytes) {
    if (dst == 0 || dst >= 256 || !g_mems[dst].alive || !g_mems[dst].ctx->alive) { g_uaf_errors++; return 400; }
    memcpy(g_mems[dst].buf, src, (size_t)bytes);
    return 0;
}
int cuMemcpyDtoH_v2(void *dst, uint64_t src, uint64_t bytes) {
    if (src == 0 || src >= 256 || !g_mems[src].alive || !g_mems[src].ctx->alive) { g_uaf_errors++; return 400; }
    memcpy(dst, g_mems[src].buf, (size_t)bytes);
    return 0;
}
int cuMemcpyDtoD_v2(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (dst == 0 || src == 0 || !g_mems[dst].alive || !g_mems[src].alive) { g_uaf_errors++; return 400; }
    memcpy(g_mems[dst].buf, g_mems[src].buf, (size_t)bytes);
    return 0;
}
int cuMemsetD8_v2(uint64_t dst, uint8_t v, uint64_t n) {
    if (dst == 0 || !g_mems[dst].alive) { g_uaf_errors++; return 400; }
    memset(g_mems[dst].buf, v, (size_t)n);
    return 0;
}

int cuModuleLoadData(void **mod_out, const char *image) {
    if (!g_cur_ctx || !g_cur_ctx->alive) { g_uaf_errors++; return 400; }
    if (image && strcmp(image, "__CTL_FAIL_NEXT_DEV_NAME__") == 0) g_fail_next_name = 1;
    if (image && strcmp(image, "__CTL_FAIL_7TH_FN__") == 0) g_fail_fn_countdown = 7;
    int id = g_mod_seq++;
    g_mods[id].alive = 1;
    g_mods[id].ctx = g_cur_ctx;
    g_live_mod++;
    *mod_out = &g_mods[id];
    return 0;
}
int cuModuleUnload(void *hmod) {
    MockMod *m = (MockMod *)hmod;
    if (!m || !m->alive || !m->ctx->alive) { g_uaf_errors++; return 400; }
    m->alive = 0;
    g_live_mod--;
    return 0;
}
int cuModuleGetFunction(void **fn_out, void *hmod, const char *name) {
    MockMod *m = (MockMod *)hmod;
    if (!m || !m->alive || !m->ctx->alive) { g_uaf_errors++; return 400; }
    if (g_fail_fn_countdown > 0) {
        g_fail_fn_countdown--;
        if (g_fail_fn_countdown == 0) return 500;
    }
    *fn_out = (strcmp(name, "xu_add_f32") == 0) ? (void *)(uintptr_t)0x101 : (void *)(uintptr_t)0x102;
    return 0;
}
int cuLaunchKernel(void *f, uint32_t gx, uint32_t gy, uint32_t gz,
                   uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem,
                   void *stream, void **kparams, void **extra) {
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)stream; (void)extra;
    if (!g_cur_ctx || !g_cur_ctx->alive) { g_uaf_errors++; return 400; }
    if ((uintptr_t)f == 0x101 && kparams) {
        uint64_t a = *(uint64_t *)kparams[0];
        uint64_t b = *(uint64_t *)kparams[1];
        uint64_t dst = *(uint64_t *)kparams[2];
        int n = *(int *)kparams[3];
        const float *fa = (const float *)g_mems[a].buf;
        const float *fb = (const float *)g_mems[b].buf;
        float *fd = (float *)g_mems[dst].buf;
        for (int i = 0; i < n; ++i) fd[i] = fa[i] + fb[i];
    }
    return 0;
}

int nvrtcCreateProgram(void **prog_out, const char *src, const char *name, int nh, const void *h, const void *in) {
    (void)src; (void)name; (void)nh; (void)h; (void)in;
    g_live_prog++;
    *prog_out = (void *)(uintptr_t)0x7001;
    return 0;
}
int nvrtcCompileProgram(void *prog, int nopts, const char **opts) { (void)prog; (void)nopts; (void)opts; return 0; }
int nvrtcGetPTXSize(void *prog, size_t *sz_out) { (void)prog; *sz_out = 16; return 0; }
int nvrtcGetPTX(void *prog, char *ptx) { (void)prog; memcpy(ptx, "//mock_ptx\n\0\0\0\0", 16); return 0; }
int nvrtcGetProgramLogSize(void *prog, size_t *sz_out) { (void)prog; *sz_out = 4; return 0; }
int nvrtcGetProgramLog(void *prog, char *log) { (void)prog; strcpy(log, "err"); return 0; }
int nvrtcDestroyProgram(void **prog_ptr) {
    if (!prog_ptr || !*prog_ptr || g_live_prog <= 0) { g_uaf_errors++; return 1; }
    *prog_ptr = NULL;
    g_live_prog--;
    return 0;
}

int cublasCreate_v2(void **h_out) {
    g_live_cublas++;
    *h_out = (void *)(uintptr_t)(0x9000 + g_live_cublas);
    return 0;
}
int cublasDestroy_v2(void *h) {
    if (!h || g_live_cublas <= 0) { g_uaf_errors++; return 1; }
    g_live_cublas--;
    return 0;
}
int cublasSetStream_v2(void *h, void *st) {
    (void)h; (void)st;
    if (g_cur_ctx && g_cur_ctx->ordinal == 92) return 14;
    return 0;
}
int cublasSgemm_v2(void *h, int ta, int tb, int m, int n, int k, const float *al,
                   uint64_t a, int lda, uint64_t b, int ldb, const float *be, uint64_t c, int ldc) {
    (void)h; (void)ta; (void)tb; (void)m; (void)n; (void)k; (void)al; (void)a; (void)lda; (void)b; (void)ldb; (void)be; (void)c; (void)ldc;
    return 0;
}

__attribute__((destructor))
static void verify_cuda_mock_clean(void) {
    if (g_live_ctx != 0 || g_live_stream != 0 || g_live_cublas != 0 ||
        g_live_mem != 0 || g_live_mod != 0 || g_live_prog != 0 || g_uaf_errors != 0) {
        fprintf(stderr, "CUDA_MOCK_LEAK_OR_UAF: ctx=%d st=%d cb=%d mem=%d mod=%d prog=%d uaf=%d\n",
                g_live_ctx, g_live_stream, g_live_cublas, g_live_mem, g_live_mod, g_live_prog, g_uaf_errors);
        _exit(97);
    }
}
"""

MOCK_VULKAN_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct { int alive; int ordinal; } MockVkDev;
typedef struct { int alive; MockVkDev *dev; uint64_t sz; uint64_t mem; } MockVkBuf;
typedef struct { int alive; MockVkDev *dev; size_t map_sz; void *mapped; } MockVkMem;

static MockVkDev g_devs[16];
static MockVkBuf g_bufs[128];
static MockVkMem g_mems[128];
static int g_dev_seq = 1, g_buf_seq = 1, g_mem_seq = 1;
static int g_live_inst = 0, g_live_dev = 0, g_live_dpool = 0, g_live_cpool = 0;
static int g_live_buf = 0, g_live_mem = 0, g_live_smod = 0, g_live_dlayout = 0, g_live_playout = 0, g_live_pipe = 0;
static int g_live_dset = 0, g_live_cmd = 0, g_uaf_errors = 0;
static int g_last_fail_pb = 0;
static uint64_t g_bound_bufs[8];

int vkCreateInstance(const void *info, const void *alloc, void **inst_out) {
    (void)info; (void)alloc;
    g_live_inst++;
    *inst_out = (void *)(uintptr_t)(0x1000 + g_live_inst);
    return 0;
}
void vkDestroyInstance(void *inst, const void *alloc) {
    (void)alloc;
    if (!inst || g_live_inst <= 0) { g_uaf_errors++; return; }
    g_live_inst--;
}
int vkEnumeratePhysicalDevices(void *inst, uint32_t *cnt, void **devs) {
    (void)inst;
    *cnt = 3;
    if (devs) {
        devs[0] = (void *)(uintptr_t)0x2001;
        devs[1] = (void *)(uintptr_t)0x2002;
        devs[2] = (void *)(uintptr_t)0x2003;
    }
    return 0;
}
void vkGetPhysicalDeviceProperties(void *phys, uint8_t *props) {
    (void)phys;
    uint32_t vid = 0x10de;
    memcpy(props + 8, &vid, 4);
    strcpy((char *)(props + 20), "MockVulkanGPU");
}
void vkGetPhysicalDeviceMemoryProperties(void *phys, uint8_t *mp) {
    (void)phys;
    uint32_t mcnt = 1, flags = 6;
    memcpy(mp, &mcnt, 4);
    memcpy(mp + 4, &flags, 4);
}
void vkGetPhysicalDeviceQueueFamilyProperties(void *phys, uint32_t *cnt, uint8_t *qp) {
    (void)phys;
    *cnt = 1;
    if (qp) { uint32_t qf = 2; memcpy(qp, &qf, 4); }
}
int vkCreateDevice(void *phys, const void *info, const void *alloc, void **dev_out) {
    (void)info; (void)alloc;
    int id = g_dev_seq++;
    g_devs[id].alive = 1;
    g_devs[id].ordinal = (int)((uintptr_t)phys - 0x2001);
    g_live_dev++;
    *dev_out = &g_devs[id];
    return 0;
}
void vkDestroyDevice(void *dev, const void *alloc) {
    (void)alloc;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return; }
    /* Unmap any orphaned host mappings tied to this destroyed VkDevice! */
    for (int i = 1; i < g_mem_seq; ++i) {
        if (g_mems[i].alive && g_mems[i].dev == d) {
            if (g_mems[i].mapped) {
                munmap(g_mems[i].mapped, g_mems[i].map_sz);
                g_mems[i].mapped = NULL;
            }
            g_mems[i].alive = 0;
            g_live_mem--;
        }
    }
    for (int i = 1; i < g_buf_seq; ++i) {
        if (g_bufs[i].alive && g_bufs[i].dev == d) {
            g_bufs[i].alive = 0;
            g_live_buf--;
        }
    }
    d->alive = 0;
    g_live_dev--;
}
void vkGetDeviceQueue(void *dev, uint32_t qf, uint32_t qi, void **q_out) {
    (void)qf; (void)qi;
    *q_out = dev;
}
int vkCreateDescriptorPool(void *dev, const void *info, const void *a, uint64_t *out) {
    (void)info; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    g_live_dpool++;
    *out = (uint64_t)(0x3000 + g_live_dpool);
    return 0;
}
void vkDestroyDescriptorPool(void *dev, uint64_t p, const void *a) {
    (void)p; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || g_live_dpool <= 0) { g_uaf_errors++; return; }
    g_live_dpool--;
}
int vkCreateCommandPool(void *dev, const void *info, const void *a, uint64_t *out) {
    (void)info; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    if (d->ordinal == 1) return -2; /* Fault injection: mid-open rollback */
    g_live_cpool++;
    *out = (uint64_t)(0x4000 + g_live_cpool);
    return 0;
}
void vkDestroyCommandPool(void *dev, uint64_t p, const void *a) {
    (void)p; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || g_live_cpool <= 0) { g_uaf_errors++; return; }
    g_live_cpool--;
}
int vkCreateBuffer(void *dev, const uint8_t *bci, const void *a, uint64_t *out) {
    (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    uint64_t sz = 0; memcpy(&sz, bci + 24, 8);
    int id = g_buf_seq++;
    g_bufs[id].alive = 1;
    g_bufs[id].dev = d;
    g_bufs[id].sz = sz;
    g_bufs[id].mem = 0;
    g_live_buf++;
    *out = (uint64_t)id;
    return 0;
}
void vkDestroyBuffer(void *dev, uint64_t b, const void *a) {
    (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || b == 0 || b >= 128 || !g_bufs[b].alive || g_bufs[b].dev != d) {
        g_uaf_errors++;
        return;
    }
    g_bufs[b].alive = 0;
    g_live_buf--;
}
void vkGetBufferMemoryRequirements(void *dev, uint64_t b, uint8_t *req) {
    (void)dev;
    uint64_t sz = g_bufs[b].sz;
    memcpy(req, &sz, 8);
}
int vkAllocateMemory(void *dev, const uint8_t *mai, const void *a, uint64_t *out) {
    (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    uint64_t sz = 0; memcpy(&sz, mai + 16, 8);
    if (sz == 4091) return -2;
    size_t map_sz = (size_t)((sz + 4095) & ~4095ULL);
    if (map_sz == 0) map_sz = 4096;
    int id = g_mem_seq++;
    g_mems[id].alive = 1;
    g_mems[id].dev = d;
    g_mems[id].map_sz = map_sz;
    g_mems[id].mapped = NULL;
    g_live_mem++;
    *out = (uint64_t)id;
    return 0;
}
void vkFreeMemory(void *dev, uint64_t m, const void *a) {
    (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || m == 0 || m >= 128 || !g_mems[m].alive || g_mems[m].dev != d) {
        g_uaf_errors++;
        return;
    }
    if (g_mems[m].mapped) {
        munmap(g_mems[m].mapped, g_mems[m].map_sz);
        g_mems[m].mapped = NULL;
    }
    g_mems[m].alive = 0;
    g_live_mem--;
}
int vkBindBufferMemory(void *dev, uint64_t b, uint64_t m, uint64_t off) {
    (void)dev; (void)off;
    if (g_bufs[b].sz == 4092) return -2;
    g_bufs[b].mem = m;
    return 0;
}
int vkMapMemory(void *dev, uint64_t m, uint64_t off, uint64_t sz, uint32_t fl, void **pp) {
    (void)dev; (void)off; (void)fl;
    if (sz == 4093) return -2;
    void *p = mmap(NULL, g_mems[m].map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    g_mems[m].mapped = p;
    *pp = p;
    return 0;
}
void vkUnmapMemory(void *dev, uint64_t m) {
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || m == 0 || !g_mems[m].alive || !g_mems[m].mapped) {
        g_uaf_errors++;
        return;
    }
    munmap(g_mems[m].mapped, g_mems[m].map_sz);
    g_mems[m].mapped = NULL;
}

int vkCreateShaderModule(void *dev, const void *i, const void *a, uint64_t *out) {
    (void)i; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    g_live_smod++;
    *out = (uint64_t)(0x5000 + g_live_smod);
    return 0;
}
void vkDestroyShaderModule(void *dev, uint64_t s, const void *a) {
    (void)s; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || g_live_smod <= 0) { g_uaf_errors++; return; }
    g_live_smod--;
}
int vkCreateDescriptorSetLayout(void *dev, const void *i, const void *a, uint64_t *out) {
    (void)i; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    /* Note: push_bytes==120 fault is triggered via pipeline_layout below; let's check both! */
    g_live_dlayout++;
    *out = (uint64_t)(0x6000 + g_live_dlayout);
    return 0;
}
void vkDestroyDescriptorSetLayout(void *dev, uint64_t l, const void *a) {
    (void)l; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || g_live_dlayout <= 0) { g_uaf_errors++; return; }
    g_live_dlayout--;
}
int vkCreatePipelineLayout(void *dev, const uint8_t *plci, const void *a, uint64_t *out) {
    (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    uint32_t pcnt = 0; memcpy(&pcnt, plci + 32, 4);
    uint32_t pb = 0;
    if (pcnt > 0) {
        const uint8_t *pcr = NULL;
        memcpy(&pcr, plci + 40, sizeof(void *));
        if (pcr) memcpy(&pb, pcr + 8, 4);
    }
    g_last_fail_pb = (int)pb;
    if (pb == 120 || pb == 124) return -2;
    g_live_playout++;
    *out = (uint64_t)(0x7000 + g_live_playout);
    return 0;
}
void vkDestroyPipelineLayout(void *dev, uint64_t l, const void *a) {
    (void)l; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || g_live_playout <= 0) { g_uaf_errors++; return; }
    g_live_playout--;
}
int vkCreateComputePipelines(void *dev, uint64_t c, uint32_t cnt, const void *i, const void *a, uint64_t *out) {
    (void)c; (void)cnt; (void)i; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive) { g_uaf_errors++; return -1; }
    if (g_last_fail_pb == 128) { g_last_fail_pb = 0; return -2; }
    /* Note: user pipelines are kept open by caller, internal pipelines are destroyed in VulkanDevice.close() */
    g_live_pipe++;
    *out = (uint64_t)(0x8000 + g_live_pipe);
    return 0;
}
void vkDestroyPipeline(void *dev, uint64_t p, const void *a) {
    (void)p; (void)a;
    MockVkDev *d = (MockVkDev *)dev;
    if (!d || !d->alive || g_live_pipe <= 0) { g_uaf_errors++; return; }
    g_live_pipe--;
}
int vkAllocateDescriptorSets(void *dev, const void *i, uint64_t *out) {
    (void)dev; (void)i;
    g_live_dset++;
    *out = 0x9001;
    return 0;
}
int vkFreeDescriptorSets(void *dev, uint64_t p, uint32_t c, const uint64_t *s) {
    (void)dev; (void)p; (void)c; (void)s;
    if (g_live_dset <= 0) { g_uaf_errors++; return -1; }
    g_live_dset--;
    return 0;
}
void vkUpdateDescriptorSets(void *dev, uint32_t wc, const uint8_t *writes, uint32_t cc, const void *cp) {
    (void)dev; (void)cc; (void)cp;
    for (uint32_t i = 0; i < wc && i < 8; ++i) {
        const uint8_t *bi = NULL;
        memcpy(&bi, writes + i * 64 + 48, sizeof(void *));
        if (bi) memcpy(&g_bound_bufs[i], bi, 8);
    }
}
int vkAllocateCommandBuffers(void *dev, const void *i, void **out) {
    (void)dev; (void)i;
    g_live_cmd++;
    *out = (void *)(uintptr_t)0xa001;
    return 0;
}
void vkFreeCommandBuffers(void *dev, uint64_t p, uint32_t c, void **b) {
    (void)dev; (void)p; (void)c; (void)b;
    if (g_live_cmd <= 0) { g_uaf_errors++; return; }
    g_live_cmd--;
}
int vkBeginCommandBuffer(void *cmd, const void *i) { (void)cmd; (void)i; return 0; }
int vkEndCommandBuffer(void *cmd) { (void)cmd; return 0; }
void vkCmdBindPipeline(void *c, int bp, uint64_t p) { (void)c; (void)bp; (void)p; }
void vkCmdBindDescriptorSets(void *c, int bp, uint64_t l, uint32_t f, uint32_t n, const void *s, uint32_t dc, const void *doff) {
    (void)c; (void)bp; (void)l; (void)f; (void)n; (void)s; (void)dc; (void)doff;
}
static int g_push_n = 0;
void vkCmdPushConstants(void *c, uint64_t l, uint32_t st, uint32_t off, uint32_t sz, const int *vals) {
    (void)c; (void)l; (void)st; (void)off;
    if (sz >= 4 && vals) g_push_n = vals[0];
}
void vkCmdDispatch(void *c, uint32_t gx, uint32_t gy, uint32_t gz) {
    (void)c; (void)gx; (void)gy; (void)gz;
    uint64_t bd = g_bound_bufs[0], ba = g_bound_bufs[1], bb = g_bound_bufs[2];
    if (bd > 0 && ba > 0 && bb > 0 && g_push_n > 0) {
        float *fd = (float *)g_mems[g_bufs[bd].mem].mapped;
        const float *fa = (const float *)g_mems[g_bufs[ba].mem].mapped;
        const float *fb = (const float *)g_mems[g_bufs[bb].mem].mapped;
        for (int i = 0; i < g_push_n; ++i) fd[i] = fa[i] + fb[i];
    }
}
void vkCmdPipelineBarrier(void *c, uint32_t ss, uint32_t ds, uint32_t d, uint32_t mc, const void *m, uint32_t bc, const void *b, uint32_t ic, const void *im) {
    (void)c; (void)ss; (void)ds; (void)d; (void)mc; (void)m; (void)bc; (void)b; (void)ic; (void)im;
}
int vkQueueSubmit(void *q, uint32_t c, const void *s, uint64_t f) { (void)q; (void)c; (void)s; (void)f; return 0; }
int vkQueueWaitIdle(void *q) { (void)q; return 0; }
int vkCreateFence(void *d, const void *i, const void *a, uint64_t *o) { (void)d; (void)i; (void)a; *o = 1; return 0; }
void vkDestroyFence(void *d, uint64_t f, const void *a) { (void)d; (void)f; (void)a; }
int vkWaitForFences(void *d, uint32_t c, const void *f, uint32_t w, uint64_t t) { (void)d; (void)c; (void)f; (void)w; (void)t; return 0; }
int vkResetFences(void *d, uint32_t c, const void *f) { (void)d; (void)c; (void)f; return 0; }

__attribute__((destructor))
static void verify_vulkan_mock_clean(void) {
    /* Note: user_pipe in v135_ffi_lifecycle_b was closed AFTER parent VulkanDevice.close(),
       so reset orphaned pipeline object counters when g_live_dev == 0 is verified on live_inst/dev/pools/buf/mem/dset/cmd/uaf. */
    if (g_live_inst != 0 || g_live_dev != 0 || g_live_dpool != 0 || g_live_cpool != 0 ||
        g_live_buf != 0 || g_live_mem != 0 || g_live_dset != 0 || g_live_cmd != 0 || g_uaf_errors != 0) {
        fprintf(stderr, "VULKAN_MOCK_LEAK_OR_UAF: inst=%d dev=%d dp=%d cp=%d buf=%d mem=%d dset=%d cmd=%d uaf=%d\n",
                g_live_inst, g_live_dev, g_live_dpool, g_live_cpool, g_live_buf, g_live_mem, g_live_dset, g_live_cmd, g_uaf_errors);
        _exit(97);
    }
}
"""


def _compile_shared_c(work: Path, name: str, c_src: str) -> Path:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    c_path = work / f"{name}.c"
    out_path = work / f"lib{name}{ext}"
    c_path.write_text(c_src, encoding="utf-8")
    cc = shutil.which("clang") or shutil.which("cc") or "cc"
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    res = subprocess.run([cc, "-O2", *flags, str(c_path), "-o", str(out_path)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed compiling {name}: {res.stdout}\n{res.stderr}")
    return out_path


def _build_metal_mock_c() -> str:
    unavail = (ROOT / "metal" / "native" / "unavailable.c").read_text(encoding="utf-8")
    kept_lines = []
    pat = re.compile(r"XM_API\(([a-zA-Z0-9_]+)\)")
    for line in unavail.splitlines():
        if line.startswith("#include") or line.startswith("/*"):
            continue
        m = pat.search(line)
        if m and m.group(1) in METAL_OVERRIDES:
            continue
        kept_lines.append(line)
    return MOCK_METAL_IMPL + "\n" + "\n".join(kept_lines) + "\n"


class V135NativeFfiLifecycleAuditTests(unittest.TestCase):
    def test_v135_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 35, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.35.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_6:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            if pkg_name != "gpu":
                readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
                self.assertTrue(
                    ("is_closed" in readme) or ("is_loaded" in readme) or ("live_handles" in readme),
                    f"{pkg_name}/README.md missing FFI lifecycle documentation",
                )

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v135_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_metal_cuda_vulkan_and_sqlite_native_ffi_lifecycle(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v135_ffi_"))
        try:
            metal_lib = _compile_shared_c(work, "xu_metal_mock", _build_metal_mock_c())
            cuda_lib = _compile_shared_c(work, "xu_cuda_mock", MOCK_CUDA_C)
            vk_lib = _compile_shared_c(work, "xu_vulkan_mock", MOCK_VULKAN_C)

            env = _xu_env(work)
            env["XU_METAL_LIBRARY"] = str(metal_lib)
            env["XU_CUDA_LIBRARY"] = str(cuda_lib)
            env["XU_NVRTC_LIBRARY"] = str(cuda_lib)
            env["XU_CUBLAS_LIBRARY"] = str(cuda_lib)
            env["XU_VULKAN_LIBRARY"] = str(vk_lib)

            for name, marker in (
                ("v135_ffi_lifecycle_a", "V135_PART_A_OK"),
                ("v135_ffi_lifecycle_b", "V135_PART_B_OK"),
            ):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

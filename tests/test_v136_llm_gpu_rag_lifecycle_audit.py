import json
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v118_gpu_backends import CUDA_MOCK_C, VULKAN_MOCK_C  # noqa: E402
from test_v121_middleware_tls_pools import _build_xu, _xu_env  # noqa: E402
from test_v135_native_ffi_lifecycle_audit import METAL_OVERRIDES  # noqa: E402


def _compile_shared_c(work: Path, name: str, c_src: str) -> Path:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    c_path = work / f"{name}.c"
    out_path = work / f"lib{name}{ext}"
    c_path.write_text(c_src, encoding="utf-8")
    cc = shutil.which("clang") or shutil.which("cc") or "cc"
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    res = subprocess.run([cc, "-O2", *flags, str(c_path), "-o", str(out_path), "-lm"], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed compiling {name}: {res.stdout}\n{res.stderr}")
    return out_path


TARGET_PKGS_4 = (
    ("metal", (
        "pub fn (d $&Device) retire() int",
        "metal_native.device_release(d.handle)",
    )),
    ("gpu", (
        "pub fn (d &Device) device_id() int",
        "pub fn (m &F32Matrix) is_device_alive() bool",
        "pub struct Q5Matrix",
        "pub fn (d &Device) matrix_q5_0(",
        "pub fn gemv_q5_0_f32(",
        "pub fn embedding_f32(",
        "pub fn argmax_f32(",
        "pub fn lora_add_f32(",
        "pub fn cross_entropy_grad_f32(",
        "pub fn adamw_step_f32(",
        "pub struct LoRA",
        "pub fn new_lora(",
        "pub fn (l $&LoRA) train_step(",
        "matrix belongs to a different device",
        "parent device closed",
    )),
    ("llm_metal", (
        "pub struct SharedMetalModel",
        "pub fn share_model(",
        "pub fn (s &SharedMetalModel) dup()",
        "pub fn (m &MetalModel) inflight_count() int",
        "pin_model",
        "unpin_model",
        "check_token_id",
        "check_token_ids",
        "d.retire()",
        "mu_ch chan int",
    )),
    ("rag", (
        "pub fn (s &MemoryStore) is_compacted() bool",
        "store_append_vec_at",
        "copy_store_chunk",
        "pub fn (s &SqliteVectorStore) dup() SqliteVectorStore",
        "pub fn (s &SqliteVectorStore) is_closed() bool",
        "pub fn (s $&SqliteVectorStore) upsert_batch(",
        "BEGIN IMMEDIATE",
        "ROLLBACK",
    )),
)

MOCK_METAL_V136_IMPL = r"""
#include <pthread.h>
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
enum { XM_UNAVAILABLE = -1, XM_HANDLE = -2, XM_BOUNDS = -3, XM_BUSY = -4, XM_DIFF_DEV = -5, XM_ALLOC = -7, XM_COMMAND = -9 };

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

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static MockSlot g_slots[2048];
static int g_next_id = 1;
static int g_live = 0;
static int g_double_close = 0;
static int g_fail_next_commit = 0;

static xu_int alloc_slot_locked(int kind, int owner, int64_t byte_len, int64_t rows, int64_t cols) {
    if (g_next_id >= 2040) return XM_ALLOC;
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

static xu_int alloc_slot(int kind, int owner, int64_t byte_len, int64_t rows, int64_t cols) {
    pthread_mutex_lock(&g_mu);
    xu_int rc = alloc_slot_locked(kind, owner, byte_len, rows, cols);
    pthread_mutex_unlock(&g_mu);
    return rc;
}

static xu_int close_slot_ex(xu_int h, int kind, int force) {
    pthread_mutex_lock(&g_mu);
    if (h <= 0 || h >= 2048 || !g_slots[h].alive || g_slots[h].kind != kind) {
        g_double_close++;
        pthread_mutex_unlock(&g_mu);
        return XM_HANDLE;
    }
    if (kind == 1 && !force && g_slots[h].children > 0) {
        pthread_mutex_unlock(&g_mu);
        return XM_BUSY;
    }
    int owner = g_slots[h].owner;
    if (owner > 0 && g_slots[owner].alive) g_slots[owner].children--;
    free(g_slots[h].data);
    g_slots[h].data = NULL;
    g_slots[h].alive = 0;
    g_live--;
    pthread_mutex_unlock(&g_mu);
    return 0;
}

static xu_int close_slot(xu_int h, int kind) { return close_slot_ex(h, kind, 0); }

static xu_int mock_batch_op(xu_int bh) {
    pthread_mutex_lock(&g_mu);
    int ok = (bh > 0 && bh < 2048 && g_slots[bh].alive && g_slots[bh].kind == 5);
    pthread_mutex_unlock(&g_mu);
    return ok ? 0 : XM_HANDLE;
}

static xu_int mock_fence_op(xu_int dst) {
    pthread_mutex_lock(&g_mu);
    if (dst <= 0 || dst >= 2048 || !g_slots[dst].alive) {
        pthread_mutex_unlock(&g_mu);
        return XM_HANDLE;
    }
    xu_int fh = alloc_slot_locked(4, g_slots[dst].owner, 8, 0, 0);
    pthread_mutex_unlock(&g_mu);
    return fh;
}

xu_int XM_API(available)(void) { return 1; }
xu_int XM_API(abi_version)(void) { return 2; }
xu_int XM_API(live_handles)(void) {
    pthread_mutex_lock(&g_mu);
    int v = g_live;
    pthread_mutex_unlock(&g_mu);
    return v;
}
xu_int XM_API(device_new)(void) { return alloc_slot(1, 0, 16, 0, 0); }
xu_int XM_API(device_close)(xu_int d) { return close_slot_ex(d, 1, 0); }
xu_int XM_API(device_release)(xu_int d) { return close_slot_ex(d, 1, 1); }
xu_int XM_API(device_info)(xu_int d, xu_int key) {
    pthread_mutex_lock(&g_mu);
    if (key == 910) {
        g_fail_next_commit = 1;
        pthread_mutex_unlock(&g_mu);
        return 777;
    }
    int ok = (d > 0 && d < 2048 && g_slots[d].alive);
    pthread_mutex_unlock(&g_mu);
    if (!ok) return XM_HANDLE;
    if (key == 1 || key == 7) return 1;
    if (key == 4) return 1048576;
    return 0;
}
xu_int XM_API(device_name)(xu_int d) {
    pthread_mutex_lock(&g_mu);
    if (d <= 0 || d >= 2048 || !g_slots[d].alive) {
        pthread_mutex_unlock(&g_mu);
        return XM_HANDLE;
    }
    const char *nm = "MockMetalV136";
    size_t n = strlen(nm);
    xu_int sh = alloc_slot_locked(3, 0, (int64_t)n, 1, (int64_t)n);
    if (sh > 0) memcpy(g_slots[sh].data, nm, n);
    pthread_mutex_unlock(&g_mu);
    return sh;
}
xu_int XM_API(buffer_new)(xu_int d, xu_int words, xu_int dtype) {
    (void)dtype;
    if (words < 0) return XM_BOUNDS;
    pthread_mutex_lock(&g_mu);
    if (d <= 0 || d >= 2048 || !g_slots[d].alive) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    xu_int h = alloc_slot_locked(2, (int)d, words * 8, 1, words);
    pthread_mutex_unlock(&g_mu);
    return h;
}
xu_int XM_API(buffer_put)(xu_int b, xu_int idx, xu_int val) {
    pthread_mutex_lock(&g_mu);
    if (b <= 0 || b >= 2048 || !g_slots[b].alive) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    if (idx < 0 || (idx + 1) * 8 > g_slots[b].byte_len) { pthread_mutex_unlock(&g_mu); return XM_BOUNDS; }
    memcpy(g_slots[b].data + idx * 8, &val, 8);
    pthread_mutex_unlock(&g_mu);
    return 0;
}
xu_int XM_API(buffer_write)(xu_int b, xu_int off, const xu_i64_span *src, xu_int first, xu_int cnt) {
    pthread_mutex_lock(&g_mu);
    if (b <= 0 || b >= 2048 || !g_slots[b].alive || !src) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    if (off < 0 || first < 0 || cnt < 0 || first + cnt > src->len || (off + cnt) * 8 > g_slots[b].byte_len) {
        pthread_mutex_unlock(&g_mu);
        return XM_BOUNDS;
    }
    if (cnt > 0) memcpy(g_slots[b].data + off * 8, src->data + first, (size_t)(cnt * 8));
    pthread_mutex_unlock(&g_mu);
    return 0;
}
xu_int XM_API(buffer_snapshot)(xu_int b) {
    pthread_mutex_lock(&g_mu);
    if (b <= 0 || b >= 2048 || !g_slots[b].alive) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    xu_int sh = alloc_slot_locked(3, 0, g_slots[b].byte_len, 1, g_slots[b].cols);
    if (sh > 0 && g_slots[b].byte_len > 0) memcpy(g_slots[sh].data, g_slots[b].data, (size_t)g_slots[b].byte_len);
    pthread_mutex_unlock(&g_mu);
    return sh;
}
xu_int XM_API(buffer_close)(xu_int b) { return close_slot(b, 2); }
xu_int XM_API(buffer_release)(xu_int b) { return close_slot(b, 2); }
xu_int XM_API(snapshot_len)(xu_int s) {
    pthread_mutex_lock(&g_mu);
    xu_int rc = (s > 0 && s < 2048 && g_slots[s].alive && g_slots[s].kind == 3) ? g_slots[s].byte_len : XM_HANDLE;
    pthread_mutex_unlock(&g_mu);
    return rc;
}
xu_int XM_API(snapshot_byte)(xu_int s, xu_int idx) {
    pthread_mutex_lock(&g_mu);
    if (s <= 0 || s >= 2048 || !g_slots[s].alive || g_slots[s].kind != 3) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    if (idx < 0 || idx >= g_slots[s].byte_len) { pthread_mutex_unlock(&g_mu); return XM_BOUNDS; }
    xu_int rc = (xu_int)g_slots[s].data[idx];
    pthread_mutex_unlock(&g_mu);
    return rc;
}
xu_int XM_API(snapshot_low)(xu_int s, xu_int idx) {
    pthread_mutex_lock(&g_mu);
    uint32_t v = 0; memcpy(&v, g_slots[s].data + idx * 8, 4);
    pthread_mutex_unlock(&g_mu);
    return (xu_int)v;
}
xu_int XM_API(snapshot_high)(xu_int s, xu_int idx) {
    pthread_mutex_lock(&g_mu);
    uint32_t v = 0; memcpy(&v, g_slots[s].data + idx * 8 + 4, 4);
    pthread_mutex_unlock(&g_mu);
    return (xu_int)v;
}
xu_int XM_API(snapshot_copy)(xu_int s, xu_int first, const xu_i64_span_mut *dst, xu_int off, xu_int cnt) {
    pthread_mutex_lock(&g_mu);
    if (s <= 0 || s >= 2048 || !g_slots[s].alive || !dst) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    if (cnt > 0) memcpy(dst->data + off, g_slots[s].data + first * 8, (size_t)(cnt * 8));
    pthread_mutex_unlock(&g_mu);
    return 0;
}
xu_int XM_API(snapshot_f32_copy)(xu_int s, const xu_i64_span_mut *dst) {
    pthread_mutex_lock(&g_mu);
    if (s <= 0 || s >= 2048 || !g_slots[s].alive || !dst) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    int64_t n = g_slots[s].byte_len / 4;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t u = 0; memcpy(&u, g_slots[s].data + i * 4, 4); dst->data[i] = (xu_int)u;
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}
xu_int XM_API(snapshot_close)(xu_int s) { return close_slot(s, 3); }
xu_int XM_API(madd_i64)(xu_int dst, xu_int a, xu_int b, xu_int factor, xu_int words) {
    (void)a; (void)b; (void)factor; (void)words;
    return mock_fence_op(dst);
}
xu_int XM_API(fence_wait)(xu_int f) {
    pthread_mutex_lock(&g_mu);
    int ok = (f > 0 && f < 2048 && g_slots[f].alive && g_slots[f].kind == 4);
    pthread_mutex_unlock(&g_mu);
    return ok ? 0 : XM_HANDLE;
}
xu_int XM_API(fence_close)(xu_int f) { return close_slot(f, 4); }
xu_int XM_API(fence_dispose)(xu_int f) { return close_slot(f, 4); }
xu_int XM_API(batch_new)(xu_int d) {
    pthread_mutex_lock(&g_mu);
    if (d <= 0 || d >= 2048 || !g_slots[d].alive) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    xu_int bh = alloc_slot_locked(5, (int)d, 8, 0, 0);
    pthread_mutex_unlock(&g_mu);
    return bh;
}
xu_int XM_API(batch_commit)(xu_int bh) {
    pthread_mutex_lock(&g_mu);
    if (bh <= 0 || bh >= 2048 || !g_slots[bh].alive || g_slots[bh].kind != 5) {
        pthread_mutex_unlock(&g_mu);
        return XM_HANDLE;
    }
    if (g_fail_next_commit) {
        g_fail_next_commit = 0;
        pthread_mutex_unlock(&g_mu);
        return XM_COMMAND;
    }
    xu_int fh = alloc_slot_locked(4, g_slots[bh].owner, 8, 0, 0);
    pthread_mutex_unlock(&g_mu);
    return fh;
}
xu_int XM_API(batch_close)(xu_int bh) { return close_slot(bh, 5); }
xu_int XM_API(batch_release)(xu_int bh) { return close_slot(bh, 5); }

static xu_int mat_new_k(xu_int d, xu_int r, xu_int c, int kind, int64_t elem_num, int64_t elem_den) {
    if (r < 0 || c < 0) return XM_BOUNDS;
    pthread_mutex_lock(&g_mu);
    if (d <= 0 || d >= 2048 || !g_slots[d].alive) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    int64_t bl = (r * c * elem_num) / elem_den;
    xu_int h = alloc_slot_locked(kind, (int)d, bl, r, c);
    pthread_mutex_unlock(&g_mu);
    return h;
}
static xu_int mat_info_k(xu_int m, xu_int key, int kind) {
    pthread_mutex_lock(&g_mu);
    if (m <= 0 || m >= 2048 || !g_slots[m].alive || g_slots[m].kind != kind) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    xu_int rc = XM_BOUNDS;
    if (key == 1) rc = g_slots[m].rows;
    else if (key == 2) rc = g_slots[m].cols;
    else if (key == 3) rc = g_slots[m].byte_len;
    else if (key == 4) rc = g_slots[m].rows * g_slots[m].cols;
    pthread_mutex_unlock(&g_mu);
    return rc;
}
static xu_int mat_write_bytes_k(xu_int m, const xu_u8_span *b, int kind) {
    pthread_mutex_lock(&g_mu);
    if (m <= 0 || m >= 2048 || !g_slots[m].alive || g_slots[m].kind != kind || !b) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    if (b->len != g_slots[m].byte_len || (b->len > 0 && !b->data)) { pthread_mutex_unlock(&g_mu); return XM_BOUNDS; }
    if (b->len > 0) memcpy(g_slots[m].data, b->data, (size_t)b->len);
    pthread_mutex_unlock(&g_mu);
    return 0;
}

xu_int XM_API(matrix_f32_new)(xu_int d, xu_int r, xu_int c) { return mat_new_k(d, r, c, 6, 4, 1); }
xu_int XM_API(matrix_f32_info)(xu_int m, xu_int k) { return mat_info_k(m, k, 6); }
xu_int XM_API(matrix_f32_write)(xu_int m, const xu_i64_span *b) {
    pthread_mutex_lock(&g_mu);
    if (m <= 0 || m >= 2048 || !g_slots[m].alive || g_slots[m].kind != 6 || !b) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    if (b->len * 4 != g_slots[m].byte_len) { pthread_mutex_unlock(&g_mu); return XM_BOUNDS; }
    for (xu_int i = 0; i < b->len; ++i) { uint32_t u = (uint32_t)b->data[i]; memcpy(g_slots[m].data + i * 4, &u, 4); }
    pthread_mutex_unlock(&g_mu);
    return 0;
}
xu_int XM_API(matrix_f32_write_bytes)(xu_int m, const xu_u8_span *b) { return mat_write_bytes_k(m, b, 6); }
xu_int XM_API(matrix_f32_snapshot)(xu_int m) {
    pthread_mutex_lock(&g_mu);
    if (m <= 0 || m >= 2048 || !g_slots[m].alive || g_slots[m].kind != 6) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    xu_int sh = alloc_slot_locked(3, 0, g_slots[m].byte_len, g_slots[m].rows, g_slots[m].cols);
    if (sh > 0 && g_slots[m].byte_len > 0) memcpy(g_slots[sh].data, g_slots[m].data, (size_t)g_slots[m].byte_len);
    pthread_mutex_unlock(&g_mu);
    return sh;
}
xu_int XM_API(matrix_f32_copy)(xu_int m, const xu_i64_span_mut *dst) {
    pthread_mutex_lock(&g_mu);
    if (m <= 0 || m >= 2048 || !g_slots[m].alive || g_slots[m].kind != 6 || !dst) { pthread_mutex_unlock(&g_mu); return XM_HANDLE; }
    int64_t n = g_slots[m].rows * g_slots[m].cols;
    for (int64_t i = 0; i < n; ++i) { uint32_t u = 0; memcpy(&u, g_slots[m].data + i * 4, 4); dst->data[i] = (xu_int)u; }
    pthread_mutex_unlock(&g_mu);
    return 0;
}
xu_int XM_API(matrix_f32_close)(xu_int m) { return close_slot(m, 6); }
xu_int XM_API(matrix_f32_release)(xu_int m) { return close_slot(m, 6); }

xu_int XM_API(matrix_f16_new)(xu_int d, xu_int r, xu_int c) { return mat_new_k(d, r, c, 7, 2, 1); }
xu_int XM_API(matrix_f16_info)(xu_int m, xu_int k) { return mat_info_k(m, k, 7); }
xu_int XM_API(matrix_f16_write)(xu_int m, const xu_i64_span *b) { (void)b; return 0; }
xu_int XM_API(matrix_f16_write_bytes)(xu_int m, const xu_u8_span *b) { return mat_write_bytes_k(m, b, 7); }
xu_int XM_API(matrix_f16_copy)(xu_int m, const xu_i64_span_mut *b) { (void)m; (void)b; return 0; }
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
static void verify_metal_v136_clean(void) {
    if (g_live != 0 || g_double_close != 0) {
        fprintf(stderr, "METAL_V136_LEAK_OR_DOUBLE_CLOSE: live=%d double_close=%d\n", g_live, g_double_close);
        _exit(97);
    }
}
"""


def _build_metal_v136_mock_c() -> str:
    unavail = (ROOT / "metal" / "native" / "unavailable.c").read_text(encoding="utf-8")
    kept_lines = []
    pat = re.compile(r"XM_API\(([a-zA-Z0-9_]+)\)")
    for line in unavail.splitlines():
        if line.startswith("#include") or line.startswith("/*"):
            continue
        m = pat.search(line)
        if not m:
            kept_lines.append(line)
            continue
        fname = m.group(1)
        if fname in METAL_OVERRIDES:
            continue
        if fname.startswith("batch_"):
            line = line.replace("return XM_UNAVAILABLE;", "return mock_batch_op(a);")
        else:
            line = line.replace("return XM_UNAVAILABLE;", "return mock_fence_op(a);")
        kept_lines.append(line)
    return MOCK_METAL_V136_IMPL + "\n" + "\n".join(kept_lines) + "\n"


def _write_bf16_safetensors(path: Path, bad_embed_bytes: bool) -> None:
    spec = [
        ("embed_tokens.weight", [8, 4], 32),
        ("norm.weight", [4], 4),
        ("lm_head.weight", [8, 4], 32),
        ("layers.0.input_layernorm.weight", [4], 4),
        ("layers.0.self_attn.q_proj.weight", [4, 4], 16),
        ("layers.0.self_attn.k_proj.weight", [4, 4], 16),
        ("layers.0.self_attn.v_proj.weight", [4, 4], 16),
        ("layers.0.self_attn.o_proj.weight", [4, 4], 16),
        ("layers.0.post_attention_layernorm.weight", [4], 4),
        ("layers.0.mlp.gate_proj.weight", [8, 4], 32),
        ("layers.0.mlp.up_proj.weight", [8, 4], 32),
        ("layers.0.mlp.down_proj.weight", [4, 8], 32),
    ]
    hdr = {
        "__metadata__": {
            "dim": "4",
            "hidden_dim": "8",
            "n_layers": "1",
            "n_heads": "1",
            "n_kv_heads": "1",
            "vocab_size": "8",
            "max_seq_len": "16",
        }
    }
    off = 0
    for idx, (name, shape, cnt) in enumerate(spec):
        blen = cnt * 2 - (2 if (idx == 0 and bad_embed_bytes) else 0)
        hdr[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + blen]}
        off += cnt * 2
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    payload = bytearray()
    total_elems = off // 2
    for i in range(total_elems):
        fval = 0.05 * ((i % 5) + 1)
        f32_bits = struct.unpack("<I", struct.pack("<f", fval))[0]
        payload.extend(struct.pack("<H", (f32_bits >> 16) & 0xFFFF))
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def _write_gguf_q5_with_q8_norms(path: Path, zero_dim_fault: bool) -> None:
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pstr("llama")),
        ("llama.embedding_length", 4, struct.pack("<I", 32)),
        ("llama.feed_forward_length", 4, struct.pack("<I", 32)),
        ("llama.block_count", 4, struct.pack("<I", 1)),
        ("llama.attention.head_count", 4, struct.pack("<I", 4)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ("llama.context_length", 4, struct.pack("<I", 16)),
    ]
    tspecs = [
        ("token_embd.weight", [32, 4], 6),
        ("output_norm.weight", [0 if zero_dim_fault else 32], 8),
        ("blk.0.attn_norm.weight", [32], 8),
        ("blk.0.attn_q.weight", [32, 32], 6),
        ("blk.0.attn_k.weight", [32, 32], 6),
        ("blk.0.attn_v.weight", [32, 32], 6),
        ("blk.0.attn_output.weight", [32, 32], 6),
        ("blk.0.ffn_norm.weight", [32], 8),
        ("blk.0.ffn_gate.weight", [32, 32], 6),
        ("blk.0.ffn_up.weight", [32, 32], 6),
        ("blk.0.ffn_down.weight", [32, 32], 6),
    ]
    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tspecs), len(kvs)))
    for k, vt, vb in kvs:
        hdr.extend(pstr(k))
        hdr.extend(struct.pack("<I", vt))
        hdr.extend(vb)

    payload = bytearray()
    for name, dims, gt in tspecs:
        pad = (32 - (len(payload) % 32)) % 32
        payload.extend(b"\x00" * pad)
        off = len(payload)
        hdr.extend(pstr(name))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", gt, off))
        if gt == 8:
            payload.extend(struct.pack("<H", 0x3C00) + bytes([1] * 32))
        else:
            rows = dims[1]
            payload.extend((struct.pack("<H", 0x3000) + b"\x00" * 20) * rows)

    hpad = (32 - (len(hdr) % 32)) % 32
    hdr.extend(b"\x00" * hpad)
    path.write_bytes(bytes(hdr) + bytes(payload))


class V136LlmGpuRagLifecycleAuditTests(unittest.TestCase):
    def test_v136_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 36, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.36.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_4:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 120, f"{pkg_name}/README.md too short")

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v136_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_llm_metal_gpu_multi_backend_and_rag_lifecycle(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v136_audit_"))
        try:
            metal_lib = _compile_shared_c(work, "xu_metal_v136_mock", _build_metal_v136_mock_c())
            cuda_lib = _compile_shared_c(work, "xu_cuda_v136_mock", CUDA_MOCK_C)
            vk_lib = _compile_shared_c(work, "xu_vulkan_v136_mock", VULKAN_MOCK_C)

            _write_bf16_safetensors(work / "v136_bad_bf16.safetensors", bad_embed_bytes=True)
            _write_bf16_safetensors(work / "v136_ok_bf16.safetensors", bad_embed_bytes=False)
            _write_gguf_q5_with_q8_norms(work / "v136_bad_dim.gguf", zero_dim_fault=True)
            _write_gguf_q5_with_q8_norms(work / "v136_ok_q5_q8vec.gguf", zero_dim_fault=False)
            (work / "v136_bad1.json").write_text('{"dim":-3,"chunks":[]}', encoding="utf-8")
            (work / "v136_bad2.json").write_text('{"dim":2,"chunks":[{"id":"a","embedding":[1.0,"nan"]}]}', encoding="utf-8")

            def _reset_sqlite_seed() -> None:
                for suffix in ("", "-wal", "-shm"):
                    p = work / f"v136_rag_vec.db{suffix}"
                    if p.exists():
                        p.unlink()
                sconn = sqlite3.connect(str(work / "v136_rag_vec.db"))
                sconn.execute(
                    "CREATE TABLE vec_tx ("
                    "id TEXT PRIMARY KEY CHECK(length(id) < 10), "
                    "doc_id TEXT NOT NULL, text TEXT NOT NULL, source TEXT NOT NULL, "
                    "metadata TEXT NOT NULL, embedding TEXT NOT NULL)"
                )
                sconn.commit()
                sconn.close()

            _reset_sqlite_seed()

            env = _xu_env(work)
            env["XU_METAL_LIBRARY"] = str(metal_lib)
            env["XU_CUDA_LIBRARY"] = str(cuda_lib)
            env["XU_NVRTC_LIBRARY"] = str(cuda_lib)
            env["XU_CUBLAS_LIBRARY"] = str(cuda_lib)
            env["XU_VULKAN_LIBRARY"] = str(vk_lib)

            exes = {}
            for name, marker in (
                ("v136_llm_gpu_rag_a", "V136_PART_A_OK"),
                ("v136_llm_gpu_rag_b", "V136_PART_B_OK"),
                ("v136_llm_gpu_rag_c", "V136_PART_C_OK"),
            ):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                exes[name] = (exe, marker)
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

            # Verify rolled-back row "b3" was never persisted on disk while 5 committed rows were!
            vconn = sqlite3.connect(str(work / "v136_rag_vec.db"))
            ids = sorted(r[0] for r in vconn.execute("SELECT id FROM vec_tx").fetchall())
            vconn.close()
            self.assertEqual(ids, ["b1", "b2", "cw_0", "cw_1", "cw_2"])

            # Also verify against native Apple Silicon libxu_metal.dylib if built locally!
            real_metal = ROOT / "metal" / "native" / "libxu_metal.dylib"
            if real_metal.is_file():
                _reset_sqlite_seed()
                hw_env = _xu_env(work)
                hw_env["XU_METAL_LIBRARY"] = str(real_metal)
                for name in ("v136_llm_gpu_rag_a", "v136_llm_gpu_rag_b"):
                    exe, marker = exes[name]
                    res = subprocess.run(
                        [str(exe)],
                        cwd=work,
                        capture_output=True,
                        text=True,
                        env=hw_env,
                        timeout=60,
                    )
                    if res.returncode != 0 and "device or platform unavailable" in (res.stdout + res.stderr):
                        continue
                    self.assertEqual(res.returncode, 0, f"Hardware Metal {name} failed:\n{res.stdout}\n{res.stderr}")
                    self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_v116_batch1_hardening import REPO, build_xu_no_codesign
from tests.test_v117_llm_metal import metal_env, run_metal_bin

import os
_xllm_env = os.environ.get("XU_XLLM_ROOT")
_pkg_root = Path(__file__).resolve().parents[1]
for _cand in (
    Path(_xllm_env).expanduser().resolve() / "scripts" if _xllm_env else None,
    _pkg_root.parent / "xllm/scripts",
    REPO.parent / "xllm/scripts",
    REPO / "scripts",
    _pkg_root.parent / "xu/scripts",
):
    if _cand is not None and _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
try:
    from test_xllm import f32, gen_weights, pack_gguf_str  # noqa: E402
except ModuleNotFoundError:
    from test_llm_engine import f32, gen_weights, pack_gguf_str  # noqa: E402


def gpt2_byte_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def write_qwen_streaming_test_gguf(path: Path) -> tuple[list[str], str]:
    dim = 16
    hidden = 32
    n_layers = 2
    n_heads = 4
    n_kv = 2
    head_dim = dim // n_heads
    kv_dim = n_kv * head_dim

    b2u = gpt2_byte_to_unicode()
    # Base tokens: 0=<unk>, 1=<|im_start|>, 2=<|im_end|>, 3=<|endoftext|>, 4..259 = all 256 GPT-2 byte tokens
    vocab: list[str] = ["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    for b in range(256):
        vocab.append(b2u[b])

    # Add multi-byte merged tokens for some chars while leaving others as single bytes to test Utf8StreamDecoder
    zh_sample = "欢迎来到直播间，今天全场五折！"
    merges: list[str] = []
    # Merge "欢" (3 UTF-8 bytes -> 2+1, then 3) and "来" (full 3-byte)
    for ch in ("欢", "来", "今"):
        bs = ch.encode("utf-8")
        p0, p1, p2 = b2u[bs[0]], b2u[bs[1]], b2u[bs[2]]
        merges.append(f"{p0} {p1}")
        vocab.append(p0 + p1)
        merges.append(f"{p0 + p1} {p2}")
        vocab.append(p0 + p1 + p2)

    # Audio codec token range [300..319]
    while len(vocab) < 300:
        vocab.append(f"<pad_{len(vocab)}>")
    for a in range(20):
        vocab.append(f"<|audio_{a}|>")
    vocab_size = len(vocab)

    rng = random.Random(20261209)

    def make_f32(n: int, scale: float = 0.08) -> bytes:
        vals = gen_weights(rng, n, scale)
        return struct.pack(f"<{n}f", *vals)

    def make_norm(n: int) -> bytes:
        vals = [f32(0.9 + 0.2 * rng.random()) for _ in range(n)]
        return struct.pack(f"<{n}f", *vals)

    kv_entries = [
        ("general.architecture", 8, pack_gguf_str("qwen2")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("qwen2.embedding_length", 4, struct.pack("<I", dim)),
        ("qwen2.feed_forward_length", 4, struct.pack("<I", hidden)),
        ("qwen2.block_count", 4, struct.pack("<I", n_layers)),
        ("qwen2.attention.head_count", 4, struct.pack("<I", n_heads)),
        ("qwen2.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        ("qwen2.attention.key_length", 4, struct.pack("<I", head_dim)),
        ("qwen2.context_length", 4, struct.pack("<I", 128)),
        ("qwen2.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        ("qwen2.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        ("tokenizer.ggml.model", 8, pack_gguf_str("gpt2")),
        ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
        ("tokenizer.chat_template", 8, pack_gguf_str("<|im_start|>user\n<|im_end|>")),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, vocab_size) + b"".join(pack_gguf_str(p) for p in vocab)),
        ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(pack_gguf_str(m) for m in merges)),
    ]

    tensor_specs = [
        ("token_embd.weight", [dim, vocab_size], 0, make_f32(vocab_size * dim)),
        ("output_norm.weight", [dim], 0, make_norm(dim)),
        ("output.weight", [dim, vocab_size], 0, make_f32(vocab_size * dim)),
    ]
    for l in range(n_layers):
        gp = f"blk.{l}."
        tensor_specs.extend([
            (gp + "attn_norm.weight", [dim], 0, make_norm(dim)),
            (gp + "attn_q.weight", [dim, dim], 0, make_f32(dim * dim)),
            (gp + "attn_k.weight", [dim, kv_dim], 0, make_f32(kv_dim * dim)),
            (gp + "attn_v.weight", [dim, kv_dim], 0, make_f32(kv_dim * dim)),
            (gp + "attn_output.weight", [dim, dim], 0, make_f32(dim * dim)),
            (gp + "attn_q.bias", [dim], 0, make_f32(dim, 0.05)),
            (gp + "attn_k.bias", [kv_dim], 0, make_f32(kv_dim, 0.05)),
            (gp + "attn_v.bias", [kv_dim], 0, make_f32(kv_dim, 0.05)),
            (gp + "attn_q_norm.weight", [head_dim], 0, make_norm(head_dim)),
            (gp + "attn_k_norm.weight", [head_dim], 0, make_norm(head_dim)),
            (gp + "ffn_norm.weight", [dim], 0, make_norm(dim)),
            (gp + "ffn_gate.weight", [dim, hidden], 0, make_f32(hidden * dim)),
            (gp + "ffn_up.weight", [dim, hidden], 0, make_f32(hidden * dim)),
            (gp + "ffn_down.weight", [hidden, dim], 0, make_f32(dim * hidden)),
        ])

    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensor_specs), len(kv_entries)))
    for k, vtype, vbytes in kv_entries:
        buf.extend(pack_gguf_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(vbytes)

    payload = bytearray()
    for tname, dims, gtype, raw in tensor_specs:
        tpad = (32 - (len(payload) % 32)) % 32
        payload.extend(b"\x00" * tpad)
        off = len(payload)
        payload.extend(raw)
        buf.extend(pack_gguf_str(tname))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, off))

    hpad = (32 - (len(buf) % 32)) % 32
    buf.extend(b"\x00" * hpad)
    buf.extend(payload)
    path.write_bytes(bytes(buf))
    return vocab, zh_sample


class V140LlmMetalStreamingAudioTests(unittest.TestCase):
    def test_v140_qwen_batched_prefill_utf8_prefix_and_audio_lm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            gguf_path = work / "qwen_tiny.gguf"
            _, zh_sample = write_qwen_streaming_test_gguf(gguf_path)

            src = f"""@main

#math
metal #"github.com/xulang-org/packages/metal"
llm #"github.com/xulang-org/packages/llm_metal"

fn max_abs_diff(a &[]f32, b &[]f32) f64 {{
    if a.len != b.len {{ << 999.0 }}
    $mx := 0.0
    for i in 0:a.len {{
        $d := f64(a[i]) - f64(b[i])
        if d < 0.0 {{ d = -d }}
        if d > mx {{ mx = d }}
    }}
    << mx
}}

fn run_all() int {{
    if !metal.available() {{
        println("SKIP:NO_METAL")
        << 0
    }}
    $m := llm.load_gguf_mmap("{gguf_path}", 128) >>>

    // 1. Batched Qwen2 prefill (QKV bias + QK norm) vs serial token-by-token
    prompt := [1, 12, 34, 56, 78]
    $kv_batch := llm.new_kv_cache(&m, 128) >>>
    $kv_serial := llm.new_kv_cache(&m, 128) >>>
    log_batch := llm.prefill_tokens_logits(&m, $&kv_batch, &prompt) >>>
    $log_serial := []f32{{}}
    for i in 0:prompt.len {{
        log_serial = llm.forward_token_logits(&m, $&kv_serial, prompt[i]) >>>
    }}
    d_prefill := max_abs_diff(&log_batch, &log_serial)
    if d_prefill > 0.0002 {{
        eprintln("prefill mismatch")
        << 2
    }}

    // 2. Tokenizer + ChatML + UTF-8 incremental streaming decoder
    sys_p := "你是专业主播"
    usr_p := "{zh_sample}"
    full_chat := llm.format_chat_prompt(&m, &sys_p, &usr_p)
    pre_chat := llm.format_chat_prefix(&m, &sys_p)
    delta_chat := llm.format_chat_turn_delta(&m, &usr_p, true)
    if full_chat != pre_chat + delta_chat {{
        eprintln("chat template prefix+delta mismatch")
        << 3
    }}
    zh_ids := llm.encode_text(&m, &usr_p)
    if zh_ids.len < 10 {{
        eprintln("encode_text produced too few tokens")
        << 4
    }}
    $udec := llm.new_utf8_stream_decoder()
    $reassembled := ""
    for i in 0:zh_ids.len {{
        piece := llm.decode_token_piece(&m, zh_ids[i])
        reassembled = reassembled + udec.push(&piece)
    }}
    reassembled = reassembled + udec.flush()
    if reassembled != usr_p {{
        eprintln("utf8 stream reassembly mismatch: " + reassembled)
        << 5
    }}

    // 3. KV prefix cache reuse (truncate + generate_stream_with_kv) vs fresh generate_stream
    pre_ids := llm.encode_text(&m, &pre_chat)
    delta_ids := llm.encode_text(&m, &delta_chat)
    $all_ids := []int{{}}
    for i in 0:pre_ids.len {{ all_ids.push(pre_ids[i]) }}
    for i in 0:delta_ids.len {{ all_ids.push(delta_ids[i]) }}
    $gcfg := llm.default_sample_config()
    gcfg.temperature = 0.0
    gcfg.repeat_penalty = 1.0
    fresh_out := llm.generate_stream(&m, &all_ids, 6, &gcfg, fn(t int) bool {{ << true }}) >>>

    $kv_pref := llm.new_kv_cache(&m, 128) >>>
    _ := llm.prefill_tokens_logits(&m, $&kv_pref, &pre_ids) >>>
    kv_pref.truncate(pre_ids.len)
    reuse_out := llm.generate_stream_with_kv(&m, $&kv_pref, &delta_ids, 6, &gcfg, fn(t int) bool {{ << true }}) >>>
    if fresh_out.len != reuse_out.len {{
        eprintln("prefix reuse len mismatch")
        << 6
    }}
    for i in 0:fresh_out.len {{
        if fresh_out[i] != reuse_out[i] {{
            eprintln("prefix reuse token mismatch")
            << 7
        }}
    }}

    // 4. Continuous embedding injection parity vs token prefill
    embs := llm.lookup_token_embeddings(&m, &prompt) >>>
    $kv_emb := llm.new_kv_cache(&m, 128) >>>
    log_emb := llm.prefill_embeddings_logits(&m, $&kv_emb, &embs, prompt.len) >>>
    d_emb := max_abs_diff(&log_emb, &log_batch)
    if d_emb > 0.0002 {{
        eprintln("embed prefill mismatch")
        << 8
    }}

    // 5. Audio-token range masking in SampleConfig
    $acfg := llm.default_sample_config()
    acfg.temperature = 0.7
    acfg.top_k = 8
    acfg.repeat_penalty = 1.0
    acfg.allowed_min_id = 300
    acfg.allowed_max_id = 319
    acfg.allowed_eos_id = 2
    aud_out := llm.generate_stream(&m, &prompt, 8, &acfg, fn(t int) bool {{ << true }}) >>>
    if aud_out.len == 0 {{
        eprintln("empty audio token output")
        << 9
    }}
    for i in 0:aud_out.len {{
        t := aud_out[i]
        ok := (t >= 300 && t <= 319) || t == 2
        if !ok {{
            eprintln("audio mask leak token=" + str(t))
            << 10
        }}
    }}

    _ := kv_batch.close()
    _ := kv_serial.close()
    _ := kv_pref.close()
    _ := kv_emb.close()
    _ := m.close()
    println("LIVE:" + str(metal.live_handles()))
    println("OK")
    << 0
}}

fn main() int {{
    rc := run_all() >>> (err) {{
        eprintln(err.msg())
        << 1
    }}
    << rc
}}
"""
            exe = build_xu_no_codesign(work, "llm_stream_audio_test", src)
            out = run_metal_bin(exe, work, [])
            if "SKIP:NO_METAL" in out:
                self.skipTest("Metal unavailable")
            self.assertIn("LIVE:0", out)
            self.assertIn("OK", out)

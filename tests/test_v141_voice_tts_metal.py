from __future__ import annotations

import json
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path

from tests.test_v116_batch1_hardening import build_xu_no_codesign
from tests.test_v117_llm_metal import metal_env, run_metal_bin
from tests.test_v140_llm_metal_streaming_audio import write_qwen_streaming_test_gguf


def write_safetensors_f32(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, (shape, vals) in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        start = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, end]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes_padded = hbytes + b" " * pad
    out = bytearray(struct.pack("<Q", len(hbytes_padded)))
    out.extend(hbytes_padded)
    out.extend(payload)
    path.write_bytes(bytes(out))


def make_rand_list(rng: random.Random, n: int, scale: float = 0.25) -> list[float]:
    return [struct.unpack("<f", struct.pack("<f", rng.uniform(-scale, scale)))[0] for _ in range(n)]


def build_synthetic_voice_tts_dir(model_dir: Path, arch: str, seed: int) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    write_qwen_streaming_test_gguf(model_dir / "lm.gguf")
    rng = random.Random(seed)

    # Speaker encoder: in_mels=16, channels=8, emb_dim=8, n_blocks=2, k=3
    spk_tensors = {
        "conv_in.weight": ([8, 16 * 3], make_rand_list(rng, 8 * 16 * 3)),
        "conv_in.bias": ([8], make_rand_list(rng, 8, 0.1)),
        "proj.weight": ([8, 16], make_rand_list(rng, 8 * 16)),
        "proj.bias": ([8], make_rand_list(rng, 8, 0.1)),
    }
    for bi in range(2):
        spk_tensors[f"blocks.{bi}.conv1.weight"] = ([8, 8 * 3], make_rand_list(rng, 8 * 8 * 3))
        spk_tensors[f"blocks.{bi}.conv1.bias"] = ([8], make_rand_list(rng, 8, 0.05))
        spk_tensors[f"blocks.{bi}.conv2.weight"] = ([8, 8], make_rand_list(rng, 8 * 8))
        spk_tensors[f"blocks.{bi}.conv2.bias"] = ([8], make_rand_list(rng, 8, 0.05))
    write_safetensors_f32(model_dir / "speaker_encoder.safetensors", spk_tensors)

    # Speaker projection: emb_dim=8 -> lm.dim=16 (large scale so speaker difference strongly shifts LM)
    write_safetensors_f32(
        model_dir / "spk_proj.safetensors",
        {
            "spk_proj.weight": ([16, 8], make_rand_list(rng, 16 * 8, 1.5)),
            "spk_proj.bias": ([16], make_rand_list(rng, 16, 0.1)),
        },
    )

    if arch == "vocos":
        voc_tensors = {
            "embed.weight": ([20, 8], make_rand_list(rng, 20 * 8, 0.4)),
            "conv_in.weight": ([8, 8 * 7], make_rand_list(rng, 8 * 8 * 7)),
            "conv_in.bias": ([8], make_rand_list(rng, 8, 0.05)),
            "final_norm.weight": ([8], [1.0] * 8),
            "final_norm.bias": ([8], [0.0] * 8),
            "head.weight": ([32 + 2, 8], make_rand_list(rng, 34 * 8, 0.3)),
            "head.bias": ([32 + 2], make_rand_list(rng, 34, 0.1)),
        }
        for bi in range(2):
            voc_tensors[f"blocks.{bi}.dwconv.weight"] = ([8, 3], make_rand_list(rng, 8 * 3))
            voc_tensors[f"blocks.{bi}.dwconv.bias"] = ([8], make_rand_list(rng, 8, 0.05))
            voc_tensors[f"blocks.{bi}.norm.weight"] = ([8], [1.0] * 8)
            voc_tensors[f"blocks.{bi}.norm.bias"] = ([8], [0.0] * 8)
            voc_tensors[f"blocks.{bi}.pwconv1.weight"] = ([16, 8], make_rand_list(rng, 16 * 8))
            voc_tensors[f"blocks.{bi}.pwconv1.bias"] = ([16], make_rand_list(rng, 16, 0.05))
            voc_tensors[f"blocks.{bi}.pwconv2.weight"] = ([8, 16], make_rand_list(rng, 8 * 16))
            voc_tensors[f"blocks.{bi}.pwconv2.bias"] = ([8], make_rand_list(rng, 8, 0.05))
        write_safetensors_f32(model_dir / "vocoder.safetensors", voc_tensors)
        voc_cfg = {
            "arch": "vocos", "sample_rate": 16000, "codebook_size": 20, "channels": 8,
            "n_fft": 32, "hop": 8, "n_blocks": 2, "kernel_size": 3, "ffn_mult": 2,
        }
    else:
        voc_tensors = {
            "embed.weight": ([20, 8], make_rand_list(rng, 20 * 8, 0.4)),
            "conv_in.weight": ([8, 8 * 7], make_rand_list(rng, 8 * 8 * 7)),
            "conv_in.bias": ([8], make_rand_list(rng, 8, 0.05)),
        }
        cur_c = 8
        for ui, (rate, uk) in enumerate(zip([2, 2], [4, 4])):
            nc = cur_c // 2
            voc_tensors[f"ups.{ui}.alpha"] = ([cur_c], [1.0] * cur_c)
            voc_tensors[f"ups.{ui}.beta"] = ([cur_c], [1.0] * cur_c)
            voc_tensors[f"ups.{ui}.weight"] = ([cur_c, nc * uk], make_rand_list(rng, cur_c * nc * uk))
            voc_tensors[f"ups.{ui}.bias"] = ([nc], make_rand_list(rng, nc, 0.05))
            for ri, rk in enumerate([3]):
                for li in range(2):
                    px = f"res.{ui}.{ri}.{li}."
                    voc_tensors[px + "a1"] = ([nc], [1.0] * nc)
                    voc_tensors[px + "b1"] = ([nc], [1.0] * nc)
                    voc_tensors[px + "c1.weight"] = ([nc, nc * rk], make_rand_list(rng, nc * nc * rk))
                    voc_tensors[px + "c1.bias"] = ([nc], make_rand_list(rng, nc, 0.05))
                    voc_tensors[px + "a2"] = ([nc], [1.0] * nc)
                    voc_tensors[px + "b2"] = ([nc], [1.0] * nc)
                    voc_tensors[px + "c2.weight"] = ([nc, nc * rk], make_rand_list(rng, nc * nc * rk))
                    voc_tensors[px + "c2.bias"] = ([nc], make_rand_list(rng, nc, 0.05))
            cur_c = nc
        voc_tensors["post.alpha"] = ([cur_c], [1.0] * cur_c)
        voc_tensors["post.beta"] = ([cur_c], [1.0] * cur_c)
        voc_tensors["post.weight"] = ([1, cur_c * 7], make_rand_list(rng, cur_c * 7))
        voc_tensors["post.bias"] = ([1], [0.0])
        write_safetensors_f32(model_dir / "vocoder.safetensors", voc_tensors)
        voc_cfg = {
            "arch": "hifigan", "sample_rate": 16000, "codebook_size": 20, "channels": 8,
            "upsample_rates": [2, 2], "upsample_kernels": [4, 4], "res_kernels": [3],
        }

    cfg = {
        "sample_rate": 16000,
        "audio_token_start": 300,
        "audio_token_end": 319,
        "audio_eos_id": 299,
        "max_audio_tokens": 8,
        "has_speaker_encoder": True,
        "speaker_encoder": {
            "in_mels": 16, "channels": 8, "emb_dim": 8, "n_blocks": 2,
            "kernel_size": 3, "sample_rate": 16000, "n_fft": 256, "hop": 64,
        },
        "vocoder": voc_cfg,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2))


class V141VoiceTtsMetalTests(unittest.TestCase):
    def test_v141_vocos_and_hifigan_voice_cloning_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            vocos_dir = work / "tts_vocos"
            hifi_dir = work / "tts_hifi"
            build_synthetic_voice_tts_dir(vocos_dir, "vocos", 20261210)
            build_synthetic_voice_tts_dir(hifi_dir, "hifigan", 20261211)

            src = f"""@main

#math
metal #"github.com/xulang-org/packages/metal"
llm #"github.com/xulang-org/packages/llm_metal"
vtts #"github.com/xulang-org/packages/voice_tts"

fn make_tone(freq f64, sr int, n int) []f32 {{
    $out := []f32{{}}
    out.reserve(n)
    for i in 0:n {{
        t := f64(i) / f64(sr)
        out.push(f32(0.4 * math.sin(2.0 * 3.141592653589793 * freq * t)))
    }}
    << out
}}

fn check_finite_nonzero(xs &[]f32) f64 {{
    $mx := 0.0
    for i in 0:xs.len {{
        v := f64(xs[i])
        if !(v >= -1.0e12 && v <= 1.0e12) {{ << -1.0 }}
        $av := v
        if av < 0.0 {{ av = -av }}
        if av > mx {{ mx = av }}
    }}
    << mx
}}

fn max_diff_f32(a &[]f32, b &[]f32) f64 {{
    $n := a.len
    if b.len < n {{ n = b.len }}
    $mx := 0.0
    for i in 0:n {{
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
    $ev := vtts.open_dir("{vocos_dir}") >>>
    $eh := vtts.open_dir("{hifi_dir}") >>>

    wav_a := make_tone(175.0, 16000, 3200)
    wav_b := make_tone(320.0, 16000, 3200)
    emb_a := ev.enroll_pcm(&wav_a, 16000) >>>
    emb_b := ev.enroll_pcm(&wav_b, 16000) >>>
    if emb_a.len != 8 || emb_b.len != 8 {{
        eprintln("bad spk emb len")
        << 2
    }}
    if max_diff_f32(&emb_a, &emb_b) < 0.01 {{
        eprintln("speaker embeddings did not differentiate voices")
        << 3
    }}

    $scfg := llm.default_sample_config()
    scfg.temperature = 0.8
    scfg.top_k = 10
    scfg.seed = 123
    txt := "欢迎来到直播间"
    ref_toks := [301, 305]

    pcm_va := ev.synthesize_clause(&txt, &emb_a, &ref_toks, 8, &scfg) >>>
    if pcm_va.len <= 0 || check_finite_nonzero(&pcm_va) <= 0.00001 {{
        eprintln("silent or empty vocos pcm")
        << 4
    }}

    short_txt := "欢"
    empty_ref := []int{{}}
    $greedy := llm.default_sample_config()
    greedy.temperature = 0.7
    greedy.top_k = 10
    greedy.seed = 123
    pcm_s1 := ev.synthesize_clause(&short_txt, &emb_a, &empty_ref, 8, &greedy) >>>
    pcm_s2 := ev.synthesize_clause(&short_txt, &emb_b, &empty_ref, 8, &greedy) >>>
    if pcm_s1.len <= 0 || pcm_s2.len <= 0 {{
        eprintln("empty short vocos pcm")
        << 5
    }}
    md := max_diff_f32(&pcm_s1, &pcm_s2)
    if md < 0.00001 {{
        eprintln("vocos output identical across distinct speaker embeddings diff_u=" + str(int(md * 1000000.0)))
        << 6
    }}

    pcm_hf := eh.synthesize_clause(&txt, &emb_a, &ref_toks, 8, &scfg) >>>
    if pcm_hf.len != 32 {{
        eprintln("unexpected hifigan output len: " + str(pcm_hf.len))
        << 7
    }}
    if check_finite_nonzero(&pcm_hf) <= 0.00001 {{
        eprintln("silent or nan hifigan pcm")
        << 8
    }}

    pv := vtts.synthesize_preview_voiceprint(&txt, 190.0, -0.3, 24000)
    if pv.len <= 0 || check_finite_nonzero(&pv) <= 0.001 {{
        eprintln("preview voiceprint failed")
        << 9
    }}

    _ := ev.close()
    _ := eh.close()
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
            exe = build_xu_no_codesign(work, "voice_tts_test", src)
            out = run_metal_bin(exe, work, [])
            if "SKIP:NO_METAL" in out:
                self.skipTest("Metal unavailable")
            self.assertIn("LIVE:0", out)
            self.assertIn("OK", out)

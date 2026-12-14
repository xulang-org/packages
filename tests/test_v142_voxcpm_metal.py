from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from tests.test_v116_batch1_hardening import build_xu_no_codesign
from tests.test_v117_llm_metal import run_metal_bin


VOXCPM_DIR = Path.home() / "Library" / "Application Support" / "ZBStudio" / "ai" / "tts" / "voxcpm1.5"
VOXCPM_AUDIOVAE_PY = Path("/opt/anaconda3/lib/python3.12/site-packages/voxcpm/modules/audiovae/audio_vae.py")
VOXCPM_UTILS_PY = Path("/opt/anaconda3/lib/python3.12/site-packages/voxcpm/model/utils.py")


class V142VoxCpmMetalTests(unittest.TestCase):
    def test_v142_voxcpm_tokenizer_vae_and_speech(self) -> None:
        required = ["config.json", "model.safetensors", "audiovae.safetensors", "tokenizer.json"]
        if not all((VOXCPM_DIR / name).exists() for name in required):
            self.skipTest(f"VoxCPM1.5 directory incomplete: {VOXCPM_DIR}")

        # 1. PyTorch & HF references
        from transformers import LlamaTokenizerFast
        import torch

        tok = LlamaTokenizerFast.from_pretrained(str(VOXCPM_DIR))
        uspec = importlib.util.spec_from_file_location("vx_utils", str(VOXCPM_UTILS_PY))
        umod = importlib.util.module_from_spec(uspec)
        uspec.loader.exec_module(umod)
        mtok = umod.mask_multichar_chinese_tokens(tok)
        prompts = [
            "欢迎来到直播间，今天全场五折！",
            "Hello world! 123, 你好。",
            "99.9元秒杀，100%正品！",
        ]
        ref_toks = [mtok(p) for p in prompts]

        aspec = importlib.util.spec_from_file_location("vx_audiovae", str(VOXCPM_AUDIOVAE_PY))
        amod = importlib.util.module_from_spec(aspec)
        sys.modules["vx_audiovae"] = amod
        aspec.loader.exec_module(amod)
        cfg = json.loads((VOXCPM_DIR / "config.json").read_text(encoding="utf-8"))["audio_vae_config"]
        vae = amod.AudioVAE(amod.AudioVAEConfig(**cfg))
        hf_src = VOXCPM_DIR / "audiovae.pth"
        if not hf_src.exists() and (VOXCPM_DIR / "config.json").is_symlink():
            hf_src = Path(os.readlink(VOXCPM_DIR / "config.json")).parent / "audiovae.pth"
        ckpt = torch.load(hf_src, map_location="cpu", weights_only=True)
        vae.load_state_dict(ckpt["state_dict"], strict=True)
        vae.eval()

        # Deterministic 4-patch = 16 latent frames = 28224 samples signal
        n_samp = 1764 * 16
        wav_in = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0) + 0.1 * math.cos(2.0 * math.pi * 1200.0 * i / 44100.0) for i in range(n_samp)]
        with torch.no_grad():
            wt = torch.tensor(wav_in, dtype=torch.float32).view(1, 1, n_samp)
            enc_t = vae.encode(wt, cfg["sample_rate"])  # [1, 64, 16]
            dec_t = vae.decode(enc_t)  # [1, 1, 28224]
            ref_enc = enc_t.squeeze(0).reshape(-1).tolist()
            ref_dec = dec_t.squeeze(0).squeeze(0).tolist()

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            bin_in = work / "wav_in.f32"
            bin_in.write_bytes(struct.pack(f"<{len(wav_in)}f", *wav_in))
            vae_out = work / "vae_out.f32"
            speech_wav = Path("/tmp/voxcpm_xu_test.wav")

            xu_src = f"""@main

#math
#os
#time
metal #"github.com/xulang-org/packages/metal"
mmap #os/mmap
vtts #"github.com/xulang-org/packages/voice_tts"

fn join_ints(a &[]int) string {{
    $s := ""
    for i in 0:a.len {{
        if i > 0 {{ s = s + "," }}
        s = s + str(a[i])
    }}
    << s
}}

fn push_u32_le(dst $&string, u int) {{
    dst.push_byte(u & 255)
    dst.push_byte((u >> 8) & 255)
    dst.push_byte((u >> 16) & 255)
    dst.push_byte((u >> 24) & 255)
}}

fn run_all() int {{
    if !metal.available() {{
        println("SKIP:NO_METAL")
        << 0
    }}
    dir := "{str(VOXCPM_DIR)}"
    t_load0 := time.now() / 1000000
    $eng := vtts.open_voxcpm_dir(dir) >>>
    t_load1 := time.now() / 1000000
    println("LOAD_MS:" + str(t_load1 - t_load0))

    p0 := eng.tok.encode("{prompts[0]}")
    p1 := eng.tok.encode("{prompts[1]}")
    p2 := eng.tok.encode("{prompts[2]}")
    println("T0:" + join_ints(&p0))
    println("T1:" + join_ints(&p1))
    println("T2:" + join_ints(&p2))

    $mp := mmap.open("{str(bin_in)}") >>>
    $wav_in := []f32{{}}
    wav_in.resize_zero({n_samp})
    _ := mp.read_f32_slice_le(0, $&wav_in, 0, {n_samp}) >>>
    _ := mp.close() >>>

    enc := eng.vae.encode(&eng.dev, &wav_in) >>>
    dec := eng.vae.decode(&eng.dev, &enc, 16) >>>
    $vbuf := ""
    for i in 0:enc.len {{ push_u32_le($&vbuf, math.float32_bits(f64(enc[i]))) }}
    for i in 0:dec.len {{ push_u32_le($&vbuf, math.float32_bits(f64(dec[i]))) }}
    _ := os.write("{str(vae_out)}", vbuf) >>>

    t_s0 := time.now() / 1000000
    prompt := vtts.empty_voxcpm_prompt()
    $st := eng.begin_synth("{prompts[0]}", &prompt, 10, 2.0, 20261208) >>>
    $speech := []f32{{}}
    $ttfa := -1
    $chunks := 0
    while !st.done {{
        ch := st.next_chunk($&eng) >>>
        if ch.len > 0 {{
            if ttfa < 0 {{ ttfa = (time.now() / 1000000) - t_s0 }}
            chunks += 1
            for j in 0:ch.len {{ speech.push(ch[j]) }}
        }}
    }}
    t_s1 := time.now() / 1000000
    println("SYNTH_MS:" + str(t_s1 - t_s0) + " TTFA_MS:" + str(ttfa) + " CHUNKS:" + str(chunks) + " SAMPLES:" + str(speech.len) + " CFM_MS:" + str(st.cfm_ms) + " VAE_MS:" + str(st.vae_ms) + " LM_MS:" + str(st.lm_ms))
    st.close()

    $sbuf := ""
    for i in 0:speech.len {{ push_u32_le($&sbuf, math.float32_bits(f64(speech[i]))) }}
    _ := os.write("{str(speech_wav)}.f32", sbuf) >>>

    eng.close()
    println("LIVE:" + str(metal.live_handles()))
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
            exe_p = build_xu_no_codesign(work, "voxcpm_e2e_test", xu_src)
            out = run_metal_bin(exe_p, work, [])
            if "SKIP:NO_METAL" in out:
                self.skipTest("Metal unavailable")
            print("\n--- VoxCPM1.5 Pure-Xu Output ---\n" + out)
            parsed = {}
            for line in out.splitlines():
                if ":" in line and not line.startswith("SYNTH_MS:"):
                    k, v = line.split(":", 1)
                    parsed[k] = v
            self.assertEqual(parsed["LIVE"], "0")
            for idx, rtok in enumerate(ref_toks):
                got_tok = [int(x) for x in parsed[f"T{idx}"].split(",") if x]
                self.assertEqual(got_tok, rtok, f"tokenizer mismatch on prompt {idx}")

            raw = vae_out.read_bytes()
            expected_floats = len(ref_enc) + len(ref_dec)
            self.assertEqual(len(raw), expected_floats * 4)
            vals = struct.unpack(f"<{expected_floats}f", raw)
            got_enc = vals[: len(ref_enc)]
            got_dec = vals[len(ref_enc) :]
            enc_err = max(abs(a - b) for a, b in zip(got_enc, ref_enc))
            dec_err = max(abs(a - b) for a, b in zip(got_dec, ref_dec))
            print(f"AudioVAE enc_max_err={enc_err:.3e}, dec_max_err={dec_err:.3e}")
            self.assertLessEqual(enc_err, 2e-3)
            self.assertLessEqual(dec_err, 2e-3)

            sraw = Path(str(speech_wav) + ".f32").read_bytes()
            nframes = len(sraw) // 4
            floats = struct.unpack(f"<{nframes}f", sraw)
            with wave.open(str(speech_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                pcm16 = [max(-32768, min(32767, int(round(v * 32767.0)))) for v in floats]
                wf.writeframes(struct.pack(f"<{len(pcm16)}h", *pcm16))
            dur = nframes / 44100.0
            rms = math.sqrt(sum(v * v for v in floats) / len(floats))
            peak = max(abs(v) for v in floats)
            zcr = sum(1 for i in range(1, len(floats)) if (floats[i] >= 0) != (floats[i - 1] >= 0)) / len(floats)
            print(f"Speech dur={dur:.2f}s rms={rms:.4f} peak={peak:.4f} zcr={zcr:.4f}")
            self.assertTrue(all(math.isfinite(v) for v in floats))
            self.assertGreaterEqual(dur, 1.0)
            self.assertLessEqual(dur, 8.0)
            self.assertGreater(rms, 0.01)
            self.assertLessEqual(peak, 1.05)
            self.assertGreater(zcr, 0.01)

    def test_v143_whisper_asr_and_voice_cloning(self) -> None:
        asr_model = Path.home() / "Library" / "Application Support" / "ZBStudio" / "ai" / "asr" / "ggml-base.bin"
        ref_wav = Path.home() / "Library" / "Application Support" / "ZBStudio" / "ai" / "voices" / ".extracted_ref.wav"
        required = ["config.json", "model.safetensors", "audiovae.safetensors", "tokenizer.json"]
        if not asr_model.exists() or not ref_wav.exists() or not all((VOXCPM_DIR / name).exists() for name in required):
            self.skipTest("Whisper GGML / VoxCPM1.5 / reference wav not available")

        with wave.open(str(ref_wav), "rb") as wf:
            sr = wf.getframerate()
            raw_i16 = wf.readframes(wf.getnframes())
        n_samp = len(raw_i16) // 2
        floats = [v / 32768.0 for v in struct.unpack(f"<{n_samp}h", raw_i16)]

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            ref_bin = work / "ref.f32"
            ref_bin.write_bytes(struct.pack(f"<{n_samp}f", *floats))
            out_bin = work / "cloned.f32"

            xu_src = f"""@main
#math
#os
#time
metal #"github.com/xulang-org/packages/metal"
mmap #os/mmap
vtts #"github.com/xulang-org/packages/voice_tts"

fn push_u32_le(dst $&string, u int) {{
    dst.push_byte(u & 255)
    dst.push_byte((u >> 8) & 255)
    dst.push_byte((u >> 16) & 255)
    dst.push_byte((u >> 24) & 255)
}}

fn run_all() int {{
    if !metal.available() {{
        println("SKIP:NO_METAL")
        << 0
    }}
    $mp := mmap.open("{str(ref_bin)}") >>>
    $raw := []f32{{}}
    raw.resize_zero({n_samp})
    _ := mp.read_f32_slice_le(0, $&raw, 0, {n_samp}) >>>
    _ := mp.close() >>>

    trimmed := vtts.trim_reference_speech(&raw, {sr}, 8.0)
    println("TRIM_LEN:" + str(trimmed.len))

    t0 := time.now() / 1000000
    $w := vtts.open_whisper_ggml("{str(asr_model)}") >>>
    t1 := time.now() / 1000000
    txt := w.transcribe_pcm(&trimmed, {sr}, "zh")
    t2 := time.now() / 1000000
    w.close()
    println("ASR_LOAD_MS:" + str(t1 - t0) + " ASR_MS:" + str(t2 - t1))
    println("ASR_TEXT:" + txt)

    $eng := vtts.open_voxcpm_dir("{str(VOXCPM_DIR)}") >>>
    pr := eng.encode_prompt_pcm(&trimmed, {sr}, txt + "") >>>
    $st := eng.begin_synth("欢迎来到直播间，今天全场五折！", &pr, 10, 2.0, 20261208) >>>
    $pcm := []f32{{}}
    while !st.done {{
        ch := st.next_chunk($&eng) >>>
        for j in 0:ch.len {{ pcm.push(ch[j]) }}
    }}
    st.close()
    eng.close()

    $obuf := ""
    for i in 0:pcm.len {{ push_u32_le($&obuf, math.float32_bits(f64(pcm[i]))) }}
    _ := os.write("{str(out_bin)}", obuf) >>>
    println("OUT_LEN:" + str(pcm.len))
    println("LIVE:" + str(metal.live_handles()))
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
            exe_p = build_xu_no_codesign(work, "whisper_clone_test", xu_src)
            out = run_metal_bin(exe_p, work, [])
            if "SKIP:NO_METAL" in out:
                self.skipTest("Metal unavailable")
            print("\n--- Whisper + VoxCPM Cloning Pure-Xu Output ---\n" + out)
            parsed = {}
            for line in out.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    parsed[k] = v
            self.assertEqual(parsed["LIVE"], "0")
            self.assertIn("感谢", parsed["ASR_TEXT"])

            raw_out = out_bin.read_bytes()
            cln_n = len(raw_out) // 4
            cln_vals = list(struct.unpack(f"<{cln_n}f", raw_out))
            trim_n = int(parsed["TRIM_LEN"])

            import numpy as np
            def f0_and_spec(samples: list[float], rate: int):
                x = np.array(samples, dtype=np.float32)
                win, hop = int(rate * 0.04), int(rate * 0.01)
                lo_l, hi_l = int(rate / 400), int(rate / 75)
                f0s, specs = [], []
                hann = np.hanning(win)
                for i in range(0, len(x) - win, hop):
                    seg = x[i : i + win]
                    if float(np.sqrt(np.mean(seg * seg))) < 0.025:
                        continue
                    s0 = seg - np.mean(seg)
                    ac = np.correlate(s0, s0, mode="full")[win - 1 :]
                    if ac[0] <= 1e-9:
                        continue
                    ac = ac / ac[0]
                    lag = lo_l + int(np.argmax(ac[lo_l:hi_l]))
                    if ac[lag] > 0.45:
                        f0s.append(rate / lag)
                    specs.append(np.log(np.abs(np.fft.rfft(seg * hann))[:256] + 1e-5))
                return float(np.median(f0s)), np.mean(specs, axis=0)

            f0_ref, s_ref = f0_and_spec(floats[:], sr)
            f0_cln, s_cln = f0_and_spec(cln_vals, 44100)
            spec_cos = float(np.dot(s_ref, s_cln) / (np.linalg.norm(s_ref) * np.linalg.norm(s_cln) + 1e-9))
            print(f"F0 ref={f0_ref:.1f}Hz, cloned={f0_cln:.1f}Hz, spec_cos={spec_cos:.4f}, trim_samples={trim_n}")
            self.assertLessEqual(abs(f0_cln - f0_ref), 25.0)
            self.assertGreater(spec_cos, 0.86)


if __name__ == "__main__":
    unittest.main()

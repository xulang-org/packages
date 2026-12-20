from __future__ import annotations

import math
import random
import struct
import tempfile
import unittest
from pathlib import Path

from tests.test_v116_batch1_hardening import ROOT, build_xu_no_codesign
from tests.test_v117_llm_metal import metal_env, run_metal_bin


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def xu_f32_arr(name: str, vals: list[float]) -> str:
    return f"    {name} := [" + ", ".join(f"f32({v:.8g})" for v in vals) + "]\n"


def cpu_conv1d(x: list[float], c_in: int, l_in: int, w: list[float], bias: list[float] | None,
               c_out: int, k: int, stride: int, pad_left: int, pad_right: int, dil: int, groups: int) -> tuple[list[float], int]:
    l_out = (l_in + pad_left + pad_right - dil * (k - 1) - 1) // stride + 1
    ic_pg = c_in // groups
    oc_pg = c_out // groups
    out = [0.0] * (c_out * l_out)
    for co in range(c_out):
        g = co // oc_pg
        ic_base = g * ic_pg
        bval = bias[co] if bias is not None else 0.0
        for lo in range(l_out):
            acc = bval
            base_t = lo * stride - pad_left
            for ic in range(ic_pg):
                for ki in range(k):
                    ti = base_t + ki * dil
                    if 0 <= ti < l_in:
                        xv = x[(ic_base + ic) * l_in + ti]
                        wv = w[co * (ic_pg * k) + ic * k + ki]
                        acc += xv * wv
            out[co * l_out + lo] = f32(acc)
    return out, l_out


def cpu_conv_transpose1d(x: list[float], c_in: int, l_in: int, w: list[float], bias: list[float] | None,
                         c_out: int, k: int, stride: int, pad: int, out_pad: int, groups: int,
                         crop_right: int = 0) -> tuple[list[float], int]:
    l_out = (l_in - 1) * stride - 2 * pad + k + out_pad - crop_right
    ic_pg = c_in // groups
    oc_pg = c_out // groups
    out = [0.0] * (c_out * l_out)
    for co in range(c_out):
        g = co // oc_pg
        oc_local = co - g * oc_pg
        ic_base = g * ic_pg
        bval = bias[co] if bias is not None else 0.0
        for lo in range(l_out):
            acc = bval
            for ki in range(k):
                num = lo + pad - ki
                if num >= 0 and num % stride == 0:
                    li = num // stride
                    if li < l_in:
                        for ic in range(ic_pg):
                            xv = x[(ic_base + ic) * l_in + li]
                            wv = w[(ic_base + ic) * (oc_pg * k) + oc_local * k + ki]
                            acc += xv * wv
            out[co * l_out + lo] = f32(acc)
    return out, l_out


def cpu_rope_freqs(x: list[float], inv_freq: list[float], seq_len: int, n_heads: int,
                   head_dim: int, pos_off: int, scale: float) -> list[float]:
    half_d = head_dim // 2
    cols = n_heads * head_dim
    out = [0.0] * (seq_len * cols)
    for r in range(seq_len):
        for h in range(n_heads):
            base = r * cols + h * head_dim
            for j in range(half_d):
                ang = (pos_off + r) * inv_freq[j]
                c = math.cos(ang) * scale
                s = math.sin(ang) * scale
                v0 = x[base + j]
                v1 = x[base + half_d + j]
                out[base + j] = f32(v0 * c - v1 * s)
                out[base + half_d + j] = f32(v0 * s + v1 * c)
    return out


def cpu_adaln(x: list[float], rows: int, cols: int, scale: list[float], shift: list[float], eps: float) -> list[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        row = x[r * cols : (r + 1) * cols]
        mean = sum(row) / cols
        var = max(0.0, sum(v * v for v in row) / cols - mean * mean)
        inv = 1.0 / math.sqrt(var + eps)
        s_off = 0 if len(scale) == cols else r * cols
        sh_off = 0 if len(shift) == cols else r * cols
        for c in range(cols):
            nrm = (row[c] - mean) * inv
            out[r * cols + c] = f32(nrm * (1.0 + scale[s_off + c]) + shift[sh_off + c])
    return out


def cpu_bidir_attn(q: list[float], k: list[float], v: list[float], tq: int, tk: int,
                   n_heads: int, n_kv: int, hd: int, scale: float) -> list[float]:
    kv_mul = n_heads // n_kv
    out = [0.0] * (tq * n_heads * hd)
    for qr in range(tq):
        for h in range(n_heads):
            kvh = h // kv_mul
            scores = []
            for t in range(tk):
                dot = sum(q[qr * n_heads * hd + h * hd + d] * k[t * n_kv * hd + kvh * hd + d] for d in range(hd))
                scores.append(dot * scale)
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            tot = sum(exps)
            for d in range(hd):
                out[qr * n_heads * hd + h * hd + d] = f32(
                    sum((exps[t] / tot) * v[t * n_kv * hd + kvh * hd + d] for t in range(tk))
                )
    return out


class V139MetalAudioOpsTests(unittest.TestCase):
    def test_v139_audio_kernels_and_row_broadcast_parity(self) -> None:
        rng = random.Random(20261208)
        # 1. Conv1d (standard + grouped/dilated + asymmetric causal)
        x_c1 = [f32(rng.uniform(-1.0, 1.0)) for _ in range(4 * 11)]
        w_c1 = [f32(rng.uniform(-0.5, 0.5)) for _ in range(6 * 2 * 3)]
        b_c1 = [f32(rng.uniform(-0.2, 0.2)) for _ in range(6)]
        ref_c1, l_out_c1 = cpu_conv1d(x_c1, 4, 11, w_c1, b_c1, 6, 3, 2, 1, 1, 2, 2)
        x_ca = [f32(rng.uniform(-1.0, 1.0)) for _ in range(2 * 9)]
        w_ca = [f32(rng.uniform(-0.4, 0.4)) for _ in range(3 * 2 * 7)]
        b_ca = [f32(rng.uniform(-0.2, 0.2)) for _ in range(3)]
        ref_ca, l_out_ca = cpu_conv1d(x_ca, 2, 9, w_ca, b_ca, 3, 7, 1, 6, 0, 1, 1)

        # 2. ConvTranspose1d (upsample 2x, groups=2 + causal crop_right=7, stride=7)
        x_ct = [f32(rng.uniform(-1.0, 1.0)) for _ in range(4 * 5)]
        w_ct = [f32(rng.uniform(-0.5, 0.5)) for _ in range(4 * 3 * 4)]
        b_ct = [f32(rng.uniform(-0.2, 0.2)) for _ in range(6)]
        ref_ct, l_out_ct = cpu_conv_transpose1d(x_ct, 4, 5, w_ct, b_ct, 6, 4, 2, 1, 0, 2)
        x_cc = [f32(rng.uniform(-1.0, 1.0)) for _ in range(2 * 3)]
        w_cc = [f32(rng.uniform(-0.4, 0.4)) for _ in range(2 * 2 * 14)]
        b_cc = [f32(rng.uniform(-0.2, 0.2)) for _ in range(2)]
        ref_cc, l_out_cc = cpu_conv_transpose1d(x_cc, 2, 3, w_cc, b_cc, 2, 14, 7, 4, 1, 1, crop_right=7)

        # 3. SnakeBeta + Snake classic
        alpha = [f32(rng.uniform(0.5, 2.5)) for _ in range(6)]
        beta = [f32(rng.uniform(0.5, 2.5)) for _ in range(6)]
        ref_snake = [
            f32(ref_ct[c * l_out_ct + t] + (math.sin(alpha[c] * ref_ct[c * l_out_ct + t]) ** 2) / (beta[c] + 1e-9))
            for c in range(6)
            for t in range(l_out_ct)
        ]

        # 4. LeakyReLU + Tanh
        slope = 0.1
        ref_lrelu = [f32(v if v >= 0.0 else v * slope) for v in ref_snake]
        ref_tanh = [f32(math.tanh(v)) for v in ref_lrelu]

        # 5. AdaLN (4x8 with 1x8 scale/shift)
        x_ad = [f32(rng.uniform(-2.0, 2.0)) for _ in range(4 * 8)]
        sc_ad = [f32(rng.uniform(-0.4, 0.4)) for _ in range(8)]
        sh_ad = [f32(rng.uniform(-0.3, 0.3)) for _ in range(8)]
        ref_ad = cpu_adaln(x_ad, 4, 8, sc_ad, sh_ad, 1e-5)

        # 6. Row-broadcast add_f32 (4x8 + 1x8)
        ref_badd = [f32(x_ad[r * 8 + c] + sc_ad[c]) for r in range(4) for c in range(8)]

        # 7. Bidirectional GQA attention (tq=3, tk=5, n_heads=4, n_kv=2, hd=4)
        q_att = [f32(rng.uniform(-1.0, 1.0)) for _ in range(3 * 16)]
        k_att_f32 = [f32(rng.uniform(-1.0, 1.0)) for _ in range(5 * 8)]
        v_att_f32 = [f32(rng.uniform(-1.0, 1.0)) for _ in range(5 * 8)]
        k_att_f16 = [struct.unpack("<e", struct.pack("<e", x))[0] for x in k_att_f32]
        v_att_f16 = [struct.unpack("<e", struct.pack("<e", x))[0] for x in v_att_f32]
        k_att_bits = [struct.unpack("<H", struct.pack("<e", x))[0] for x in k_att_f32]
        v_att_bits = [struct.unpack("<H", struct.pack("<e", x))[0] for x in v_att_f32]
        ref_attn = cpu_bidir_attn(q_att, k_att_f16, v_att_f16, 3, 5, 4, 2, 4, 0.5)

        # 8. RoPE with explicit LongRoPE inverse frequencies
        x_rf = [f32(rng.uniform(-1.0, 1.0)) for _ in range(3 * 32)]
        freqs_rf = [f32(1.0 / ((10000.0 ** (2 * j / 8)) * (1.25 + 0.1 * j))) for j in range(4)]
        ref_rf = cpu_rope_freqs(x_rf, freqs_rf, 3, 4, 8, 5, 1.08)

        src = (
            "@main\n\n"
            "#math\n"
            'metal #"github.com/xulang-org/packages/metal"\n\n'
            'fn dump_f32(tag string, m &metal.F32Matrix) {\n'
            '    bs := m.bits() >>> (e) {\n'
            '        eprintln(e.msg())\n'
            '        <<\n'
            '    }\n'
            '    $s := tag + ":"\n'
            '    for i in 0:bs.len {\n'
            '        if i > 0 { s = s + "," }\n'
            '        s = s + str(bs[i])\n'
            '    }\n'
            '    println(s)\n'
            '}\n\n'
            'fn run_all() int {\n'
            "    if !metal.available() {\n"
            '        println("SKIP:NO_METAL")\n'
            "        << 0\n"
            "    }\n"
            "    $d := metal.open() >>>\n"
            + xu_f32_arr("x_c1", x_c1)
            + xu_f32_arr("w_c1", w_c1)
            + xu_f32_arr("b_c1", b_c1)
            + xu_f32_arr("x_ct", x_ct)
            + xu_f32_arr("w_ct", w_ct)
            + xu_f32_arr("b_ct", b_ct)
            + xu_f32_arr("alpha", alpha)
            + xu_f32_arr("beta", beta)
            + xu_f32_arr("x_ad", x_ad)
            + xu_f32_arr("sc_ad", sc_ad)
            + xu_f32_arr("sh_ad", sh_ad)
            + xu_f32_arr("q_att", q_att)
            + xu_f32_arr("x_ca", x_ca)
            + xu_f32_arr("w_ca", w_ca)
            + xu_f32_arr("b_ca", b_ca)
            + xu_f32_arr("x_cc", x_cc)
            + xu_f32_arr("w_cc", w_cc)
            + xu_f32_arr("b_cc", b_cc)
            + xu_f32_arr("x_rf", x_rf)
            + xu_f32_arr("freqs_rf", freqs_rf)
            + "    k_bits := [" + ", ".join(str(b) for b in k_att_bits) + "]\n"
            + "    v_bits := [" + ", ".join(str(b) for b in v_att_bits) + "]\n"
            + f"""
    $mx_c1 := d.matrix_f32(4, 11) >>>
    $mw_c1 := d.matrix_f32(6, 6) >>>
    $mb_c1 := d.matrix_f32(1, 6) >>>
    $md_c1 := d.matrix_f32(6, {l_out_c1}) >>>
    _ := mx_c1.write_f32(&x_c1) >>>
    _ := mw_c1.write_f32(&w_c1) >>>
    _ := mb_c1.write_f32(&b_c1) >>>
    $fc1 := metal.conv1d_f32($&md_c1, &mx_c1, &mw_c1, &mb_c1, 3, 2, 1, 2, 2) >>>
    _ := fc1.wait() >>>
    _ := fc1.close() >>>
    dump_f32("C1", &md_c1)

    $mx_ct := d.matrix_f32(4, 5) >>>
    $mw_ct := d.matrix_f32(4, 12) >>>
    $mb_ct := d.matrix_f32(1, 6) >>>
    $md_ct := d.matrix_f32(6, {l_out_ct}) >>>
    $md_sn := d.matrix_f32(6, {l_out_ct}) >>>
    $md_lr := d.matrix_f32(6, {l_out_ct}) >>>
    $md_th := d.matrix_f32(6, {l_out_ct}) >>>
    $ma := d.matrix_f32(1, 6) >>>
    $mbt := d.matrix_f32(1, 6) >>>
    _ := mx_ct.write_f32(&x_ct) >>>
    _ := mw_ct.write_f32(&w_ct) >>>
    _ := mb_ct.write_f32(&b_ct) >>>
    _ := ma.write_f32(&alpha) >>>
    _ := mbt.write_f32(&beta) >>>

    $bat := d.begin_batch() >>>
    _ := bat.conv_transpose1d_f32($&md_ct, &mx_ct, &mw_ct, &mb_ct, 4, 2, 1, 0, 2) >>>
    _ := bat.snake_f32($&md_sn, &md_ct, &ma, &mbt) >>>
    _ := bat.leaky_relu_f32($&md_lr, &md_sn, 0.1) >>>
    _ := bat.tanh_f32($&md_th, &md_lr) >>>
    $fbat := bat.commit() >>>
    _ := fbat.wait() >>>
    _ := fbat.close() >>>
    dump_f32("CT", &md_ct)
    dump_f32("SN", &md_sn)
    dump_f32("LR", &md_lr)
    dump_f32("TH", &md_th)

    $mx_ad := d.matrix_f32(4, 8) >>>
    $msc_ad := d.matrix_f32(1, 8) >>>
    $msh_ad := d.matrix_f32(1, 8) >>>
    $md_ad := d.matrix_f32(4, 8) >>>
    $md_ba := d.matrix_f32(4, 8) >>>
    _ := mx_ad.write_f32(&x_ad) >>>
    _ := msc_ad.write_f32(&sc_ad) >>>
    _ := msh_ad.write_f32(&sh_ad) >>>
    $fad := metal.adaln_f32($&md_ad, &mx_ad, &msc_ad, &msh_ad, 0.00001) >>>
    _ := fad.wait() >>>
    _ := fad.close() >>>
    $fba := metal.add_f32($&md_ba, &mx_ad, &msc_ad) >>>
    _ := fba.wait() >>>
    _ := fba.close() >>>
    dump_f32("AD", &md_ad)
    dump_f32("BA", &md_ba)

    $mq := d.matrix_f32(3, 16) >>>
    $mk := d.matrix_f16(5, 8) >>>
    $mv := d.matrix_f16(5, 8) >>>
    $md_at := d.matrix_f32(3, 16) >>>
    _ := mq.write_f32(&q_att) >>>
    _ := mk.write_bits(&k_bits) >>>
    _ := mv.write_bits(&v_bits) >>>
    $fat := metal.bidirectional_attention_f16($&md_at, &mq, &mk, &mv, 4, 2, 0.5) >>>
    _ := fat.wait() >>>
    _ := fat.close() >>>
    dump_f32("AT", &md_at)

    $mx_ca := d.matrix_f32(2, 9) >>>
    $mw_ca := d.matrix_f32(3, 14) >>>
    $mb_ca := d.matrix_f32(1, 3) >>>
    $md_ca := d.matrix_f32(3, {l_out_ca}) >>>
    _ := mx_ca.write_f32(&x_ca) >>>
    _ := mw_ca.write_f32(&w_ca) >>>
    _ := mb_ca.write_f32(&b_ca) >>>
    $fca := metal.conv1d_f32_asym($&md_ca, &mx_ca, &mw_ca, &mb_ca, 7, 1, 6, 0, 1, 1) >>>
    _ := fca.wait() >>>
    _ := fca.close() >>>
    dump_f32("CA", &md_ca)

    $mx_cc := d.matrix_f32(2, 3) >>>
    $mw_cc := d.matrix_f32(2, 28) >>>
    $mb_cc := d.matrix_f32(1, 2) >>>
    $md_cc := d.matrix_f32(2, {l_out_cc}) >>>
    _ := mx_cc.write_f32(&x_cc) >>>
    _ := mw_cc.write_f32(&w_cc) >>>
    _ := mb_cc.write_f32(&b_cc) >>>
    $fcc := metal.conv_transpose1d_f32_crop($&md_cc, &mx_cc, &mw_cc, &mb_cc, 14, 7, 4, 1, 1, 7) >>>
    _ := fcc.wait() >>>
    _ := fcc.close() >>>
    dump_f32("CC", &md_cc)

    $mx_rf := d.matrix_f32(3, 32) >>>
    $mf_rf := d.matrix_f32(1, 4) >>>
    $md_rf := d.matrix_f32(3, 32) >>>
    _ := mx_rf.write_f32(&x_rf) >>>
    _ := mf_rf.write_f32(&freqs_rf) >>>
    $frf := metal.rope_freqs_f32($&md_rf, &mx_rf, &mf_rf, 5, 8, 1.08) >>>
    _ := frf.wait() >>>
    _ := frf.close() >>>
    dump_f32("RF", &md_rf)

    _ := mx_ca.close() >>>
    _ := mw_ca.close() >>>
    _ := mb_ca.close() >>>
    _ := md_ca.close() >>>
    _ := mx_cc.close() >>>
    _ := mw_cc.close() >>>
    _ := mb_cc.close() >>>
    _ := md_cc.close() >>>
    _ := mx_rf.close() >>>
    _ := mf_rf.close() >>>
    _ := md_rf.close() >>>

    _ := mx_c1.close() >>>
    _ := mw_c1.close() >>>
    _ := mb_c1.close() >>>
    _ := md_c1.close() >>>
    _ := mx_ct.close() >>>
    _ := mw_ct.close() >>>
    _ := mb_ct.close() >>>
    _ := md_ct.close() >>>
    _ := md_sn.close() >>>
    _ := md_lr.close() >>>
    _ := md_th.close() >>>
    _ := ma.close() >>>
    _ := mbt.close() >>>
    _ := mx_ad.close() >>>
    _ := msc_ad.close() >>>
    _ := msh_ad.close() >>>
    _ := md_ad.close() >>>
    _ := md_ba.close() >>>
    _ := mq.close() >>>
    _ := mk.close() >>>
    _ := mv.close() >>>
    _ := md_at.close() >>>
    _ := d.close() >>>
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
        )

        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            exe_p = build_xu_no_codesign(work, "audio_ops_test", src)
            out = run_metal_bin(exe_p, work, [])
            if "SKIP:NO_METAL" in out:
                self.skipTest("Metal unavailable")
            parsed = {}
            for line in out.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    parsed[k] = v
            self.assertEqual(parsed["LIVE"], "0")
            expected = {
                "C1": ref_c1,
                "CT": ref_ct,
                "SN": ref_snake,
                "LR": ref_lrelu,
                "TH": ref_tanh,
                "AD": ref_ad,
                "BA": ref_badd,
                "AT": ref_attn,
                "CA": ref_ca,
                "CC": ref_cc,
                "RF": ref_rf,
            }
            for tag, ref in expected.items():
                got = [struct.unpack("<f", struct.pack("<I", int(x)))[0] for x in parsed[tag].split(",")]
                self.assertEqual(len(got), len(ref), f"{tag} len mismatch")
                max_err = max(abs(g - r) for g, r in zip(got, ref))
                self.assertLessEqual(max_err, 1e-4, f"{tag} max_err={max_err}")

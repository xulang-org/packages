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


TARGET_PKGS_V146 = (
    ("metal", (
        "fn chk_conv1d_args(",
        "fn chk_conv_t1d_args(",
        "pub fn conv1d_f32(",
        "pub fn conv_transpose1d_f32(",
        "pub fn snake_f32(",
        "pub fn leaky_relu_f32(",
        "pub fn adaln_f32(",
    )),
    ("gpu", (
        "pub fn conv1d_f32(",
        "pub fn conv1d_f32_nobias(",
        "pub fn conv1d_f32_asym(",
        "pub fn conv_transpose1d_f32(",
        "pub fn conv_transpose1d_f32_crop(",
        "pub fn snake_f32(",
        "pub fn snake_classic_f32(",
        "pub fn leaky_relu_f32(",
        "pub fn tanh_f32(",
        "pub fn adaln_f32(",
        "pub fn rope_freqs_f32(",
    )),
    ("voice_tts", (
        "pub fn pcm_s16le_to_f32(",
        "pub const MAX_RING_FRAMES = 65536",
        "pub struct AudioRingBuffer",
        "pub fn new_audio_ring_buffer(",
        "pub fn (r $&AudioRingBuffer) write_f32(",
        "pub fn (r $&AudioRingBuffer) write_s16le(",
        "pub fn (r $&AudioRingBuffer) read_frame_f32(",
        "pub fn (r $&AudioRingBuffer) read_frame_s16le(",
    )),
    ("llm_metal", (
        "fn alloc_prefill_scratch(",
        "pub fn prefill_embeddings_logits(",
    )),
    ("sqlite", (
        "pub const MAX_CACHE_SIZE_KB = 1048576",
        "pub fn embedded_low_memory_options(",
        "fn apply_constrained_pragmas(",
    )),
    ("rag", (
        "pub fn (s $&MemoryStore) set_max_chunks(",
        "pub fn (s $&MemoryStore) evict_oldest(",
        "pub fn (s &MemoryStore) memory_bytes_estimate() int",
        "pub fn (s $&SqliteVectorStore) set_max_cached_chunks(",
        "pub fn (s $&SqliteVectorStore) compact_cache() int",
    )),
    ("agent", (
        "pub fn (m $&AgentMemory) set_max_entries(",
        "pub fn (m $&AgentMemory) compact() int",
        "pub fn prune_checkpoints_sqlite(",
    )),
    ("gateway", (
        "pub const MAX_SEMANTIC_CACHE_ENTRIES = 16384",
        "pub const MAX_SEMANTIC_CACHE_ENTRY_BYTES = 1048576",
        "pub const DEFAULT_SEMANTIC_CACHE_MAX_BYTES = 33554432",
        "pub fn (g $&Gateway) set_semantic_cache_max_bytes(",
        "pub fn (g &Gateway) semantic_cache_bytes() int",
        "pub fn (g $&Gateway) clear_semantic_cache() int",
    )),
)


class V146AudioDspHalEmbeddedStorageBoundsAuditTests(unittest.TestCase):
    def test_v146_manifest_contracts_readmes_zero_warnings_and_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 46, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.46.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V146:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 200, f"{pkg_name}/README.md too short")

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 55)
        over_500 = []
        xu_total = 0
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                xu_total += 1
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v146_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 398)

        work = Path(tempfile.mkdtemp(prefix="xu_v146_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            proj = work / "v146_all55_zero_warn"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "xu.xun").write_text(
                f'module: v146_all55_zero_warn\nversion: !ver 0.1.0\nxu: !ver 0.18.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
                encoding="utf-8",
            )
            (proj / "main.xu").write_text(
                f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n",
                encoding="utf-8",
            )
            env = _xu_env(work)
            xu_bin = Path(env.get("XU", str((ROOT.parent / "xu" / "bin" / "xu").resolve())))
            cres = subprocess.run(
                [str(xu_bin), "build", str(proj / "main.xu"), "-o", str(work / "all55_zero_warn_bin")],
                cwd=proj,
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(cres.returncode, 0, f"55-pkg build failed:\n{cres.stdout}\n{cres.stderr}")
            self.assertNotIn("warning:", cres.stderr.lower(), f"Compiler warnings emitted:\n{cres.stderr}")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_v146_audio_dsp_hal_and_embedded_storage_bounds(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v146_run_"))
        try:
            env = _xu_env(work)
            metal_dylib = ROOT / "metal" / "native" / "libxu_metal.dylib"
            if metal_dylib.is_file():
                env["XU_METAL_LIBRARY"] = str(metal_dylib)
            for name, marker in (
                ("v146_audio_gpu_tts_bounds_a", "V146_PART_A_OK"),
                ("v146_embedded_storage_cache_bounds_b", "V146_PART_B_OK"),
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
                self.assertEqual(res.returncode, 0, f"{name} failed:\n{res.stdout}\n{res.stderr}")
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

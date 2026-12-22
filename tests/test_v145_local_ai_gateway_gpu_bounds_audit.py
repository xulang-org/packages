import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _xu_env  # noqa: E402


TARGET_PKGS_V145 = (
    ("transport", (
        "pub fn memory_http_response(",
        "pub fn memory_http_stream(",
    )),
    ("openai", (
        "pub fn new_local_client(",
        "pub fn new_local_chat_client(",
        "pub fn new_local_responses_client(",
        "pub fn (c &Client) is_local() bool",
    )),
    ("anthropic", (
        "pub fn new_local_client(",
        "pub fn new_local_messages_client(",
        "pub fn (c &Client) is_local() bool",
    )),
    ("gemini", (
        "pub fn new_local_client(",
        "pub fn new_local_generate_client(",
        "pub fn (c &Client) is_local() bool",
    )),
    ("cohere", (
        "pub fn new_local_client(",
        "pub fn new_local_chat_client(",
        "pub fn (c &Client) is_local() bool",
    )),
    ("gateway", (
        "pub fn (g $&Gateway) add_local_route(",
        "pub fn (g $&Gateway) add_local_raw_route(",
        "pub fn new_local_gateway(",
        "pub fn (g &Gateway) has_local_route() bool",
    )),
    ("agent", (
        "pub fn new_local_responses_agent(",
        "pub fn new_local_anthropic_agent(",
        "pub fn new_local_gemini_agent(",
        "pub fn (a &Agent) is_local() bool",
        "pub fn (a &ResponsesAgent) is_local() bool",
        "pub fn (a &AnthropicAgent) is_local() bool",
        "pub fn (a &GeminiAgent) is_local() bool",
    )),
    ("gpu", (
        "pub const MAX_MATRIX_DIM = 262144",
        "pub const MAX_MATRIX_ELEMENTS = 536870912",
        "pub const MAX_GPU_BUFFER_BYTES = 2147483648",
        "pub const MAX_LORA_RANK = 4096",
        "pub fn check_f32_matrix_dims(",
        "pub fn check_quant_matrix_dims(",
    )),
    ("cuda_native", (
        "pub const MAX_CUDA_ALLOC_BYTES = 2147483648",
        "pub const MAX_CUDA_F32_ELEMENTS = 536870912",
        "pub const MAX_CUDA_MATRIX_DIM = 262144",
        "pub fn check_f32_elements(",
        "pub fn check_matrix_bytes(",
    )),
    ("vulkan_native", (
        "pub const MAX_VULKAN_ALLOC_BYTES = 2147483648",
        "pub const MAX_VULKAN_F32_ELEMENTS = 536870912",
        "pub const MAX_VULKAN_MATRIX_DIM = 262144",
        "pub const MAX_VULKAN_BINDINGS = 64",
        "pub const MAX_SPIRV_WORDS = 1048576",
        "pub fn check_f32_elements(",
        "pub fn check_matrix_bytes(",
    )),
    ("llm_metal", (
        "pub const MAX_GGUF_TENSORS = 65536",
        "pub const MAX_GGUF_KV_PAIRS = 65536",
        "pub const MAX_VOCAB_TOKENS = 1048576",
        "pub const MAX_SAFETENSORS_HEADER_BYTES = 67108864",
        "pub const MAX_LORA_RANK = 4096",
        "pub fn check_gguf_header_counts(",
        "pub fn check_model_hyperparams(",
    )),
)


def _write_malformed_model_fixtures(work: Path) -> None:
    # 1. GGUF with huge n_tensors (999,999,999) in a tiny 24-byte header
    (work / "v145_huge_ntensors.gguf").write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 999_999_999, 0)
    )
    # 2. GGUF with non-power-of-two general.alignment = 30
    key = b"general.alignment"
    kv = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 30)
    tname = b"token_embd.weight"
    tmeta = struct.pack("<Q", len(tname)) + tname + struct.pack("<IQIQ", 1, 4, 0, 0)
    (work / "v145_bad_align.gguf").write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + kv + tmeta + (b"\x00" * 64)
    )
    # 3. Safetensors with NaN norm_eps in __metadata__
    hdr = json.dumps({
        "__metadata__": {
            "dim": "4",
            "hidden_dim": "8",
            "n_layers": "1",
            "n_heads": "2",
            "n_kv_heads": "2",
            "vocab_size": "4",
            "norm_eps": "NaN",
        },
        "embed_tokens.weight": {
            "dtype": "F32",
            "shape": [4, 4],
            "data_offsets": [0, 64],
        },
    }).encode("utf-8")
    (work / "v145_nan_eps.safetensors").write_bytes(
        struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 64)
    )


class V145LocalAiGatewayGpuBoundsAuditTests(unittest.TestCase):
    def test_v145_manifest_contracts_readmes_zero_warnings_and_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 45, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.45.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V145:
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
        for tf in sorted((ROOT / "tests").glob("v145_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 393)

        work = Path(tempfile.mkdtemp(prefix="xu_v145_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            proj = work / "v145_all55_zero_warn"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "xu.xun").write_text(
                f'module: v145_all55_zero_warn\nversion: !ver 0.1.0\nxu: !ver 0.18.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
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

    def test_inproc_v145_local_ai_gateway_swarm_and_gpu_ffi_bounds(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v145_run_"))
        try:
            _write_malformed_model_fixtures(work)
            env = _xu_env(work)
            metal_dylib = ROOT / "metal" / "native" / "libxu_metal.dylib"
            if metal_dylib.is_file():
                env["XU_METAL_LIBRARY"] = str(metal_dylib)
            for name, marker in (
                ("v145_local_ai_gw_bounds_a", "V145_PART_A_OK"),
                ("v145_gpu_ffi_bounds_b", "V145_PART_B_OK"),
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

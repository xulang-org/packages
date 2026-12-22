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


TARGET_PKGS_V141 = (
    ("transport", (
        "pub const MAX_INBOUND_HEADER_BYTES = 65536",
        "pub const DEFAULT_MAX_INBOUND_BODY_BYTES = 10485760",
        "pub struct InboundHttpConn",
        "pub fn read_inbound_http_request(",
        "pub fn inbound_header_value(",
        "pub fn write_inbound_http_response(",
        "pub fn format_sse_data_frame(",
    )),
    ("voice_tts", (
        "pub const BACKEND_AUTO = \"auto\"",
        "pub const PLATFORM_EMBEDDED = \"embedded\"",
        "pub const PLATFORM_MOBILE = \"mobile\"",
        "pub const PLATFORM_DESKTOP = \"desktop\"",
        "pub const PLATFORM_SERVER = \"server\"",
        "pub const MAX_ST_HEADER_BYTES = 67108864",
        "pub const MAX_AUDIO_SAMPLES = 52920000",
        "pub const MAX_VOCODER_TOKENS = 32768",
        "pub fn validate_audio_stream_format(",
        "pub fn pcm_f32_to_s16le(",
        "pub fn validate_speaker_encoder_config(",
        "pub fn validate_vocoder_config(",
        "pub fn open_dir_with_backend(",
        "pub fn open_voxcpm_dir_with_backend(",
        "pub fn open_whisper_ggml_with_backend(",
    )),
    ("gateway", (
        "pub const DEFAULT_MAX_HTTP_BODY_BYTES = 10485760",
        "pub fn parse_chat_completion_json(",
        "pub fn encode_chat_completion_json(",
        "pub fn encode_chat_completion_chunk_json(",
        "pub fn (g $&Gateway) handle_chat_json(",
        "pub fn (s &SharedGateway) handle_chat_json(",
        "pub fn (s &SharedGateway) serve_conn_fd(",
        "pub fn (s &SharedGateway) serve_http_server(",
        "pub fn (s &SharedGateway) serve_http(",
    )),
    ("mcp", (
        "pub const DEFAULT_MAX_HTTP_BODY_BYTES = 10485760",
        "pub const MAX_RPC_ID_BYTES = 1024",
        "pub fn (s &Server) set_max_body_bytes(",
        "pub fn (s &Server) max_body_bytes(",
        "transport.read_inbound_http_request(",
        "transport.format_sse_data_frame(",
    )),
    ("a2a", (
        "pub const DEFAULT_MAX_TASKS = 4096",
        "pub const MAX_TASK_ID_BYTES = 256",
        "pub const DEFAULT_MAX_HTTP_BODY_BYTES = 10485760",
        "pub fn (s &Server) set_max_body_bytes(",
        "pub fn (s &Server) max_body_bytes(",
        "transport.read_inbound_http_request(",
        "transport.format_sse_data_frame(",
    )),
)


class V141VoiceSrvBoundsAuditTests(unittest.TestCase):
    def test_v141_manifest_contracts_readmes_zero_warnings_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 41, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.41.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V141:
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
        for tf in sorted((ROOT / "tests").glob("v141_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 380)

        # Verify 55-package joint compilation emits ZERO warnings on stderr
        work = Path(tempfile.mkdtemp(prefix="xu_v141_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v141_all55_zero_warn", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_v141_voice_tts_hal_bounds_and_http_servers_security(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v141_run_"))
        try:
            env = _xu_env(work)
            for name, marker in (
                ("v141_voice_srv_bounds_a", "V141_PART_A_OK"),
                ("v141_voice_srv_bounds_b", "V141_PART_B_OK"),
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

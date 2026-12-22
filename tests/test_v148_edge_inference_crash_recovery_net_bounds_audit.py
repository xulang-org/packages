import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _xu_env  # noqa: E402


TARGET_PKGS_V148 = (
    ("llm_metal", (
        "pub const MAX_GGUF_STRING_BYTES = 16777216",
        "pub const MAX_GGUF_ARRAY_DEPTH = 4",
        "pub const MAX_TOKENIZE_INPUT_BYTES = 4194304",
        "pub const MAX_BPE_CHUNK_BYTES = 1024",
        "pub fn validate_gguf_file(",
        "pub fn validate_safetensors_file(",
        "fn alloc_kv_base_struct(",
        "fn alloc_paged_kv_base_struct(",
    )),
    ("voice_tts", (
        "pub fn check_finite_st_f32(",
        "voice_tts.whisper: power-cut truncated ggml tensor stream",
        "fn voxcpm_step_core(",
        "pub struct SharedAudioRingBuffer",
        "pub fn new_shared_audio_ring_buffer(",
    )),
    ("gpu", (
        "pub struct DeviceLease",
        "pub struct SharedDevice",
        "pub fn share_device(",
        "pub fn (d &Device) inflight_count() int",
        "pub fn (d &Device) pin() int",
        "pub fn (d &Device) unpin()",
        "pub fn (m $&F32Matrix) write_f32_checked(",
        "pub fn (m &F32Matrix) validate_finite() int",
    )),
    ("transport", (
        "pub const MAX_ATOMIC_PERSIST_BYTES = 134217728",
        "pub fn atomic_write_file(",
        "pub fn cleanup_stale_persist_tmp(",
        "pub const MAX_INBOUND_HEADER_COUNT = 256",
        "pub const MAX_INBOUND_KEEPALIVE_REQS = 1024",
    )),
    ("sqlite", (
        "pub struct WalCheckpointStats",
        "pub fn quick_check_conn(",
        "pub fn integrity_check_conn(",
        "pub fn wal_checkpoint_truncate(",
        "pub fn recover_and_verify_path(",
    )),
    ("rag", (
        "fn sanitize_chunk_metadata_json(",
        "pub fn load_json_recoverable(",
        "pub fn load_knowledge_graph_recoverable(",
        "pub fn (s &SqliteVectorStore) verify_integrity() int",
        "pub fn (s $&SqliteVectorStore) checkpoint_wal()",
    )),
    ("agent", (
        "pub fn load_memory_json_recoverable(",
        "pub fn load_session_checkpoint_recoverable(",
        "pub fn load_graph_checkpoint_recoverable(",
    )),
    ("a2a", (
        "pub const DEFAULT_MAX_CONCURRENT_CONNS = 256",
        "pub const MAX_CONCURRENT_CONNS_CAP = 4096",
        "pub fn (s &Server) set_max_concurrent_conns(",
        "pub fn (s &Server) active_connections() int",
        "pub fn (s &Server) checkpoint_sqlite_store()",
    )),
    ("mcp", (
        "pub const DEFAULT_MAX_CONCURRENT_CONNS = 256",
        "pub const MAX_CONCURRENT_CONNS_CAP = 4096",
        "pub fn (s &Server) set_max_concurrent_conns(",
        "pub fn (s &Server) active_connections() int",
    )),
    ("gateway", (
        "pub const DEFAULT_MAX_CONCURRENT_CONNS = 256",
        "pub const MAX_CONCURRENT_CONNS_CAP = 4096",
        "pub fn (g $&Gateway) set_max_concurrent_conns(",
        "pub fn (s &SharedGateway) set_max_concurrent_conns(",
        "pub fn (s &SharedGateway) active_connections() int",
    )),
    ("grpc", (
        "pub const MAX_H2_CONTINUATION_FRAMES = 32",
        "grpc: HTTP/2 CONTINUATION frame flood",
    )),
    ("otel", (
        "pub const MAX_OTEL_QUEUE_CAP = 65536",
        "pub const MAX_OTEL_HEADERS = 64",
    )),
)


class V148EdgeInferenceCrashRecoveryNetBoundsAuditTests(unittest.TestCase):
    def test_v148_manifest_contracts_readmes_zero_warnings_and_sub500(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 48, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.48.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V148:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.48.0", readme, f"{pkg_name}/README.md missing v1.48.0 section")

        pkg_dirs = sorted(
            d for d in ROOT.iterdir()
            if d.is_dir() and (d / "mod.xu").is_file()
        )
        self.assertGreaterEqual(len(pkg_dirs), 55)

        for pkg in pkg_dirs:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                txt = xu_file.read_text(encoding="utf-8")
                n_lines = len(txt.splitlines())
                self.assertLess(n_lines, 500, f"{pkg.name}/{xu_file.name} has {n_lines} lines (>= 500)")
                self.assertNotIn("json.parse(", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.parse(")
                self.assertNotIn("json.Doc", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.Doc")

        for tf_name in ("v148_edge_infer_crash_recovery_a.xu", "v148_vec_persist_net_stack_bounds_b.xu"):
            tf = ROOT / "tests" / tf_name
            self.assertTrue(tf.is_file(), f"missing {tf_name}")
            self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, f"{tf_name} >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        with tempfile.TemporaryDirectory(prefix="xu_v148_all55_") as td:
            work = Path(td)
            _build_xu(work, "v148_all55_zero_warn", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")

    def test_inproc_v148_edge_inference_crash_recovery_and_net_stack_bounds(self) -> None:
        fixtures = (
            ("v148_edge_infer_crash_recovery_a", "PASS v148_edge_infer_crash_recovery_a"),
            ("v148_vec_persist_net_stack_bounds_b", "PASS v148_vec_persist_net_stack_bounds_b"),
        )
        with tempfile.TemporaryDirectory(prefix="xu_v148_run_") as td:
            work = Path(td)
            for name, expected in fixtures:
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    env=_xu_env(work),
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(res.returncode, 0, f"{name} failed:\nstdout={res.stdout}\nstderr={res.stderr}")
                self.assertIn(expected, res.stdout)


if __name__ == "__main__":
    unittest.main()

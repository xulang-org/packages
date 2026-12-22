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


TARGET_PKGS_V147 = (
    ("openai", (
        "pub const MAX_STREAM_ACCUM_BYTES = 33554432",
        "pub const MAX_STREAM_TOOL_ARGS_BYTES = 4194304",
        "pub const MAX_STREAM_EVENTS = 65536",
        "pub const MAX_MULTIMODAL_PART_BYTES = 25165824",
        "pub fn audio_base64_part(",
        "fn validate_multimodal_part(",
    )),
    ("anthropic", (
        "pub const MAX_MULTIMODAL_PART_BYTES = 25165824",
        "pub const MAX_STREAM_ACCUM_BYTES = 33554432",
        "pub const MAX_STREAM_TOOL_ARGS_BYTES = 4194304",
        "pub fn document_base64_block(",
        "fn validate_anthropic_block(",
    )),
    ("gemini", (
        "pub const MAX_MULTIMODAL_PART_BYTES = 25165824",
        "pub const MAX_STREAM_ACCUM_BYTES = 33554432",
        "pub const MAX_STREAM_TOOL_ARGS_BYTES = 4194304",
        "pub fn file_uri_part(",
    )),
    ("cohere", (
        "pub const MAX_RERANK_DOCS = 2048",
        "pub const MAX_STREAM_ACCUM_BYTES = 33554432",
        "pub const MAX_STREAM_TOOL_ARGS_BYTES = 4194304",
        "pub const MAX_STREAM_EVENTS = 65536",
    )),
    ("websocket", (
        "pub const MAX_FRAGMENT_FRAMES = 4096",
        "pub const MAX_INTERLEAVED_CONTROL_FRAMES = 256",
        "pub const MAX_SKIPPED_MESSAGES = 64",
        "pub fn (c WsClient) send_fragmented_text_secure(",
    )),
    ("graphql", (
        "graphql: unexpected non-text WebSocket frame",
    )),
    ("transport", (
        "pub const MAX_POOL_IDLE_CONNS = 4096",
        "pub const MAX_POOL_OPEN_CONNS = 16384",
        "pub fn clamp_pool_max_idle(",
        "pub fn clamp_pool_max_open(",
    )),
    ("postgres", (
        "const PG_TX_IDLE = 73",
        "const PG_TX_ACTIVE = 84",
        "const PG_TX_FAILED = 69",
        "pub const MAX_POOL_OPEN_CONNS = 16384",
        "pub const MAX_POOL_IDLE_CONNS = 4096",
        "fn (p &WirePool) finish_wire_fd(",
    )),
    ("mysql", (
        "const SERVER_STATUS_IN_TRANS = 1",
        "pub const MAX_POOL_OPEN_CONNS = 16384",
        "pub const MAX_POOL_IDLE_CONNS = 4096",
        "fn (p &WirePool) finish_wire_fd(",
    )),
    ("sqlite", (
        "pub const MAX_POOL_OPEN_CONNS = 16384",
        "pub const MAX_POOL_IDLE_CONNS = 4096",
        "pub fn open_low_memory_pool(",
        "fn track_raw_sqlite_tx_kw(",
    )),
    ("prometheus", (
        "pub const MAX_REGISTRY_METRICS = 4096",
        "pub fn (r &Registry) is_closed() bool",
        "pub fn (r &Registry) close() int",
        "pub fn (r &Registry) clear()",
        "pub fn (r &Registry) metric_count() int",
        "pub fn (r &Registry) serve_metrics_conn(",
    )),
    ("cron", (
        "pub const MAX_SCHEDULER_JOBS = 16384",
        "pub const MAX_CONCURRENT_TIMEOUT_JOBS = 256",
        "pub fn (sc &Scheduler) dropped_timeout_jobs() int",
    )),
    ("oauth2", (
        "pub const MAX_ID_TOKEN_BYTES = 65536",
        "pub const MAX_JWKS_BODY_BYTES = 1048576",
    )),
    ("s3", (
        "s3: invalid byte range: end < start",
        "s3: negative max_keys in list_objects_v2",
    )),
)


class V147MultimodalDbPoolsFoundationalBoundsAuditTests(unittest.TestCase):
    def test_v147_manifest_contracts_readmes_zero_warnings_and_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 47, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.47.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V147:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.47.0", readme, f"{pkg_name}/README.md missing v1.47.0 section")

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
        for tf in sorted((ROOT / "tests").glob("v147_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 399)

        work = Path(tempfile.mkdtemp(prefix="xu_v147_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            proj = work / "v147_all55_zero_warn"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "xu.xun").write_text(
                f'module: v147_all55_zero_warn\nversion: !ver 0.1.0\nxu: !ver 0.18.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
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

    def test_inproc_v147_multimodal_streams_db_pools_and_foundational_bounds(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v147_run_"))
        try:
            env = _xu_env(work)
            for name, marker in (
                ("v147_multimodal_stream_pool_bounds_a", "V147_PART_A_OK"),
                ("v147_db_pools_foundational_bounds_b", "V147_PART_B_OK"),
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

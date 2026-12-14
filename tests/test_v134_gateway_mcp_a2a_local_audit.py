import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _gen_mtls_certs, _xu_env  # noqa: E402

TARGET_PKGS_7 = (
    ("gateway", ("is_closed() bool", "route_timeout_ns() int", "route_max_retries() int", "emit_gw_err_done_chan", "gw_snapshot_route")),
    ("mcp", ("pub fn (s &Server) dup() Server", "pub fn (s &Server) is_closed() bool", "pub fn (s &Server) set_timeout_ns(ns int)", "pub fn (s &Server) set_max_sessions(limit int)", "pub fn (s &Server) serve_conn_fd(fd int) int", "pub fn (c &StdioClient) is_closed() bool")),
    ("a2a", ("pub fn (s &Server) is_closed() bool", "pub fn (s &Server) close() int", "pub fn (s &Server) set_timeout_ns(ns int)", "pub fn (s &Server) serve_conn_fd(fd int) int", "pub fn (s $&Server) serve_http(addr string) int", "a2a_persist_task_seq")),
    ("cron", ("pub fn (sc &Scheduler) dup() Scheduler", "pub fn (sc &Scheduler) is_closed() bool", "pub fn (sc &Scheduler) close() int", "pub fn (sc &Scheduler) set_job_timeout_ns(ns int)", "pub fn (sc &Scheduler) job_runs(name string) int")),
    ("sqlite", ("pub fn parse_dsn_options(", "sqlite_deadline_watchdog", "pub fn (c SqliteConn) is_closed() bool", "pub fn (s SqliteStmt) is_closed() bool")),
    ("gpu", ("pub fn (d &Device) is_closed() bool", "pub fn (m &F32Matrix) is_closed() bool", "pub fn (m &Q4Matrix) is_closed() bool", "pub fn (m &Q8Matrix) is_closed() bool", "pub fn (m &Q4KMatrix) is_closed() bool", "check_qgemv")),
    ("llm_metal", ("pub fn (m &MetalModel) is_closed() bool", "pub fn (kv &MetalKVCache) is_closed() bool", "pub fn (kv &MetalPagedKVCache) is_closed() bool", "pub fn (kv $&MetalPagedKVCache) reset()", "pub fn (l &MetalLoRA) is_closed() bool", "close_prefill_scratch", "close_lora_scratch")),
)


class V134GatewayMcpA2aLocalAuditTests(unittest.TestCase):
    def test_v134_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 34, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        for pkg_name, required_tokens in TARGET_PKGS_7:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("is_closed", readme, f"{pkg_name}/README.md missing is_closed documentation")

        # Verify a2a store_ch critical sections never call sqlite.open directly while holding <-store_ch
        a2a_codec = (ROOT / "a2a" / "task_codec.xu").read_text(encoding="utf-8")
        pos = 0
        while True:
            idx = a2a_codec.find("<-store_ch", pos)
            if idx < 0:
                break
            end_idx = a2a_codec.find("store_ch <- st", idx)
            self.assertGreater(end_idx, idx)
            crit = a2a_codec[idx:end_idx]
            self.assertNotIn("a2a_persist_task", crit, "a2a store_ch critical section must not execute SQLite I/O")
            self.assertNotIn("sqlite.open", crit, "a2a store_ch critical section must not open SQLite")
            pos = end_idx + len("store_ch <- st")

        # Strict < 500 line ceiling across all 54 packages AND tests/v134_*.xu
        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v134_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_gateway_mcp_a2a_cron_sqlite_gpu_and_llm_metal(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v134_inproc_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)
        (work / "mtls_bundle.json").write_text(
            json.dumps({
                "ca": ca_crt.read_text(encoding="utf-8"),
                "sc": srv_crt.read_text(encoding="utf-8"),
                "sk": srv_key.read_text(encoding="utf-8"),
                "cc": cli_crt.read_text(encoding="utf-8"),
                "ck": cli_key.read_text(encoding="utf-8"),
            }),
            encoding="utf-8",
        )
        try:
            for name, marker in (
                ("v134_gw_srv_local_a", "V134_PART_A_OK"),
                ("v134_gw_srv_local_b", "V134_PART_B_OK"),
            ):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=_xu_env(work),
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

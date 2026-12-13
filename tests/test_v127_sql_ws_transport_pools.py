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


class V127SqlWsTransportPoolsTests(unittest.TestCase):
    def test_v127_manifest_sub600_all283_files_and_sql_ws_transport_contracts(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 27, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)

        over_600 = []
        stale_notes = []
        xu_count = 0
        for pkg in packages:
            readme = (pkg / "README.md").read_text(encoding="utf-8")
            if "参数数量仍受其自身实现限制" in readme:
                stale_notes.append(pkg.name)
            for xu_file in sorted(pkg.glob("*.xu")):
                xu_count += 1
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 600:
                    over_600.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")

        self.assertGreaterEqual(xu_count, 283)
        self.assertEqual(over_600, [], f"Files exceeding <600-line budget: {over_600}")
        self.assertEqual(stale_notes, [], f"Stale README notes remaining: {stale_notes}")

        # Verify postgres, mysql, websocket, and transport pool lifecycle & liveness primitives
        pg_pool = (ROOT / "postgres" / "pool.xu").read_text(encoding="utf-8")
        my_pool = (ROOT / "mysql" / "pool.xu").read_text(encoding="utf-8")
        ws_pool = (ROOT / "websocket" / "pool.xu").read_text(encoding="utf-8")
        tr_pool = (ROOT / "transport" / "pool.xu").read_text(encoding="utf-8") + "\n" + (
            ROOT / "transport" / "pool_cache.xu"
        ).read_text(encoding="utf-8")

        for label, src in (("postgres", pg_pool), ("mysql", my_pool)):
            self.assertIn("pub fn open_pool_with_ttl(", src, f"{label} missing open_pool_with_ttl")
            self.assertIn("pub struct WirePool", src, f"{label} missing WirePool")
            self.assertIn("pub fn (p &WirePool) set_ping_on_borrow(", src, f"{label} missing set_ping_on_borrow")
            self.assertIn("pub fn (p &WirePool) evict_expired() int", src, f"{label} missing evict_expired")

        self.assertIn("pub fn (p &WsPool) set_ping_on_borrow(", ws_pool)
        self.assertIn("pub fn (p &WsPool) evict_expired() int", ws_pool)
        self.assertIn("pub fn (p &WsPool) is_closed() bool", ws_pool)
        self.assertIn("pub fn (p &ConnPool) is_closed() bool", tr_pool)
        self.assertIn("pub fn (p &ConnPool) evict_expired() int", tr_pool)
        self.assertIn("pub fn (c &PoolCache) set_idle_ttl_ns(", tr_pool)

        work = Path(tempfile.mkdtemp(prefix="xu_v127_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v127_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_postgres_mysql_websocket_transport_pools_liveness_and_retry(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v127_inproc_"))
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
            for name, marker in (("v127_inproc_a", "V127_PART_A_OK"), ("v127_inproc_b", "V127_PART_B_OK")):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=_xu_env(work),
                    timeout=45,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

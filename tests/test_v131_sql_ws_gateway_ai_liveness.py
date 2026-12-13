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

AI_PROTOCOL_PKGS = (
    ("openai", "Client", "bool"),
    ("anthropic", "Client", "bool"),
    ("gemini", "Client", "bool"),
    ("cohere", "Client", "bool"),
    ("mcp", "Client", "bool"),
    ("a2a", "Client", "bool"),
    ("otel", "OtlpExporter", "bool"),
)

UPDATED_READMES = (
    "transport",
    "postgres",
    "mysql",
    "websocket",
    "gateway",
    "openai",
    "anthropic",
    "gemini",
    "cohere",
    "mcp",
    "a2a",
    "otel",
)


class V131SqlWsGatewayAiLivenessTests(unittest.TestCase):
    def test_v131_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 31, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        # 1. Verify transport ConnPool & PoolCache expose HEAD ping_on_borrow + probe_http + from_tls
        tp_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "transport").glob("*.xu")))
        for sig in (
            "pub fn from_tls(tc tls.Conn) Conn",
            "pub fn (p &ConnPool) set_ping_on_borrow(enable bool)",
            "pub fn (p &ConnPool) ping_on_borrow() bool",
            "pub fn (p &ConnPool) probe_http() bool",
            "pub fn (c &PoolCache) set_ping_on_borrow(enable bool)",
            "pub fn (c &PoolCache) ping_on_borrow() bool",
            "pub fn (c &PoolCache) probe_http(",
        ):
            self.assertIn(sig, tp_src, f"transport missing {sig}")

        # 2. Verify postgres, mysql, websocket expose ping_on_borrow() + set_timeout_ns / timeout_ns
        pg_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "postgres").glob("*.xu")))
        for sig in (
            "pub connect_timeout_ns int",
            "pub io_timeout_ns int",
            "pub fn (p &WirePool) ping_on_borrow() bool",
            "pub fn (p &WirePool) set_timeout_ns(ns int)",
            "pub fn (p &WirePool) timeout_ns() int",
        ):
            self.assertIn(sig, pg_src, f"postgres missing {sig}")

        my_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "mysql").glob("*.xu")))
        for sig in (
            "pub connect_timeout_ns int",
            "pub io_timeout_ns int",
            "pub fn (p &WirePool) ping_on_borrow() bool",
            "pub fn (p &WirePool) set_timeout_ns(ns int)",
            "pub fn (p &WirePool) timeout_ns() int",
        ):
            self.assertIn(sig, my_src, f"mysql missing {sig}")

        ws_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "websocket").glob("*.xu")))
        for sig in (
            "pub fn (c $&WsClient) set_timeout_ns(ns int)",
            "pub fn (p &WsPool) ping_on_borrow() bool",
            "pub fn (p &WsPool) set_timeout_ns(ns int)",
            "pub fn (p &WsPool) timeout_ns() int",
        ):
            self.assertIn(sig, ws_src, f"websocket missing {sig}")

        # 3. Verify all 7 AI / protocol / telemetry clients expose unified TTL, borrow-probe, timeout & SNI APIs
        for pkg, typ, _ in AI_PROTOCOL_PKGS:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg).glob("*.xu")))
            recv_var = "e" if typ == "OtlpExporter" else "c"
            for sig in (
                "pub tls_server_name string",
                f"pub fn ({recv_var} $&{typ}) set_timeout_ns(ns int)",
                f"pub fn ({recv_var} $&{typ}) set_max_retries(n int)",
                f"pub fn ({recv_var} $&{typ}) set_tls_server_name(name string)",
                f"pub fn ({recv_var} &{typ}) set_idle_ttl_ns(ttl_ns int)",
                f"pub fn ({recv_var} &{typ}) idle_ttl_ns() int",
                f"pub fn ({recv_var} &{typ}) evict_expired() int",
                f"pub fn ({recv_var} &{typ}) set_ping_on_borrow(enable bool)",
                f"pub fn ({recv_var} &{typ}) ping_on_borrow() bool",
                f"pub fn ({recv_var} &{typ}) seed_conn(conn transport.Conn) int",
                f"pub fn ({recv_var} &{typ}) probe_http() bool",
            ):
                self.assertIn(sig, src, f"{pkg} ({typ}) missing {sig}")

        # 4. Verify Gateway exposes cross-route + Redis pool controls
        gw_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "gateway").glob("*.xu")))
        for sig in (
            "pub fn (g $&Gateway) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (g &Gateway) idle_ttl_ns() int",
            "pub fn (g $&Gateway) evict_expired() int",
            "pub fn (g $&Gateway) set_ping_on_borrow(enable bool)",
            "pub fn (g &Gateway) ping_on_borrow() bool",
            "pub fn (g $&Gateway) set_route_timeout_ns(ns int)",
            "pub fn (g $&Gateway) set_route_max_retries(n int)",
            "pub fn (g &Gateway) idle_connections() int",
            "pub fn (g $&Gateway) close() int",
        ):
            self.assertIn(sig, gw_src, f"gateway missing {sig}")

        # 5. Verify all 12 sub-package READMEs document set_ping_on_borrow and idle TTL / timeout controls
        for pkg in UPDATED_READMES:
            readme = (ROOT / pkg / "README.md").read_text(encoding="utf-8")
            self.assertIn("set_ping_on_borrow", readme, f"{pkg}/README.md missing set_ping_on_borrow")
            self.assertIn("evict_expired", readme, f"{pkg}/README.md missing evict_expired")

        # 6. Verify 100% of .xu files across all 54 packages remain strictly < 500 lines
        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [])

    def test_inproc_sql_ws_gateway_and_all7_ai_clients_liveness_ttl_and_timeout_reconnect(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v131_inproc_"))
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
                ("v131_sql_ws_gw_ai_a", "V131_PART_A_OK"),
                ("v131_sql_ws_gw_ai_b", "V131_PART_B_OK"),
            ):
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

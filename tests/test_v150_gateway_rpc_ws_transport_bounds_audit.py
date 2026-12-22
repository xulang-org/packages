from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _gen_mtls_certs, _xu_env  # noqa: E402


TARGET_PKGS_V150 = (
    ("transport", (
        "pub const MAX_SSE_IDLE_LINES = 4096",
        "pub const OVERLOAD_WRITE_TIMEOUT_NS = 2000000000",
        "pub fn write_inbound_all_deadline(",
        "pub fn write_inbound_http_response_timeout(",
        "pub fn is_retriable_stale_http_err(",
    )),
    ("websocket", (
        "pub const CLOSE_INVALID_PAYLOAD = 1007",
        "pub fn is_valid_ws_close_code(",
        "pub fn is_valid_ws_utf8(",
        "pub fn is_ws_retriable_io_err(",
        "pub fn (p &WsPool) acquire_plain_ex(",
        "pub fn (p &WsPool) acquire_secure_ex(",
    )),
    ("grpc", (
        "pub const MAX_H2_EMPTY_DATA_FRAMES = 64",
        "pub const MAX_H2_DATA_FRAMES = 16384",
        "pub fn validate_h2_settings_payload(",
        "pub fn is_grpc_retriable_stale_err(",
        "pub fn (p &PlainPool) get_ex(",
        "pub fn (p &TlsPool) get_ex(",
    )),
    ("graphql", (
        "fn is_graphql_ws_stale_handshake_err(",
        "pool.acquire_plain_ex(",
        "pool.acquire_secure_ex(",
    )),
    ("mcp", (
        "fn is_rpc_error_response(",
        "fn parse_rpc_response_json_id(",
        "transport.write_inbound_http_response_timeout(",
    )),
    ("a2a", (
        "pub const MAX_A2A_STREAM_OUTPUT_BYTES = 16777216",
        "pub const MAX_A2A_STREAM_EVENTS = 65536",
        "fn verify_a2a_rpc_resp_id(",
        "transport.write_inbound_all_deadline(",
    )),
    ("gateway", (
        "timeout_ns int, dch chan openai.StreamDelta",
        "transport.write_inbound_all_deadline(",
        "transport.write_inbound_http_response_timeout(",
    )),
)


class V150GatewayRpcWsTransportBoundsAuditTests(unittest.TestCase):
    def test_v150_manifest_contracts_readmes_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 50, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.50.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V150:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.50.0", readme, f"{pkg_name}/README.md missing v1.50.0 section")

        pkg_dirs = sorted(
            d for d in ROOT.iterdir()
            if d.is_dir() and (d / "mod.xu").is_file()
        )
        self.assertGreaterEqual(len(pkg_dirs), 55)

        total_xu_files = 0
        for pkg in pkg_dirs:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                total_xu_files += 1
                txt = xu_file.read_text(encoding="utf-8")
                n_lines = len(txt.splitlines())
                self.assertLess(n_lines, 500, f"{pkg.name}/{xu_file.name} has {n_lines} lines (>= 500)")
                self.assertNotIn("json.parse(", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.parse(")
                self.assertNotIn("json.Doc", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.Doc")
        self.assertGreaterEqual(total_xu_files, 417)
        self.assertIn(str(total_xu_files), root_readme)

        for tf_name in ("v150_transport_ws_grpc_bounds_a.xu", "v150_gateway_rpc_slowloris_bounds_b.xu"):
            tf = ROOT / "tests" / tf_name
            self.assertTrue(tf.is_file(), f"missing {tf_name}")
            self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, f"{tf_name} >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_a = (ROOT / "tests" / "v150_transport_ws_grpc_bounds_a.xu").read_text(encoding="utf-8")
        src_b = (ROOT / "tests" / "v150_gateway_rpc_slowloris_bounds_b.xu").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v150_suite_") as td:
            base = Path(td)
            ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(base)
            bundle_json = json.dumps({
                "ca": ca_crt.read_text(encoding="utf-8"),
                "sc": srv_crt.read_text(encoding="utf-8"),
                "sk": srv_key.read_text(encoding="utf-8"),
                "cc": cli_crt.read_text(encoding="utf-8"),
                "ck": cli_key.read_text(encoding="utf-8"),
            })
            jobs = (
                ("v150_all55_zero_warn", all55_src, None),
                ("v150_transport_ws_grpc_bounds_a", src_a, "PASS v150_transport_ws_grpc_bounds_a"),
                ("v150_gateway_rpc_slowloris_bounds_b", src_b, "PASS v150_gateway_rpc_slowloris_bounds_b"),
            )

            def build_and_maybe_run(item):
                name, code, expected = item
                sub = base / name
                sub.mkdir(parents=True, exist_ok=True)
                (sub / "mtls_bundle.json").write_text(bundle_json, encoding="utf-8")
                exe = _build_xu(sub, name, code)
                if expected is None:
                    return
                res = subprocess.run(
                    [str(exe)],
                    cwd=sub,
                    env=_xu_env(sub),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, f"{name} failed:\nstdout={res.stdout}\nstderr={res.stderr}")
                self.assertIn(expected, res.stdout)

            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(build_and_maybe_run, jobs))


if __name__ == "__main__":
    unittest.main()

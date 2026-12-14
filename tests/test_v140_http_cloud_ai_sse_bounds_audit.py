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


TARGET_PKGS_V140 = (
    ("transport", (
        "pub const MAX_CHUNK_COUNT = 100000",
        "pub const MAX_SSE_EVENT_BYTES = 10485760",
        "pub const MAX_ERROR_DRAIN_BYTES = 1048576",
        "pub struct SseEvent",
        "pub fn validate_http_header_value(",
        "pub fn validate_header_lines(",
        "pub fn validate_outbound_http_request_head(",
        "pub fn read_response_fd_limit(",
        "pub fn (s $&HttpStream) next_sse_event() SseEvent",
    )),
    ("openai", (
        "pub const MAX_STREAM_TOOL_CALLS = 1024",
        "hs.next_sse_event()",
        "transport.validate_header_lines(",
        "malformed SSE JSON frame",
    )),
    ("anthropic", (
        "pub const MAX_CONTENT_BLOCKS = 1024",
        "hs.next_sse_event()",
        "transport.validate_header_lines(",
        "content_block index out of bounds",
    )),
    ("gemini", (
        "hs.next_sse_event()",
        "transport.validate_header_lines(",
        "malformed SSE JSON frame",
    )),
    ("cohere", (
        "hs.next_sse_event()",
        "transport.validate_header_lines(",
        "finish_reason: \"ERROR\", done: true, err: err.msg()",
    )),
    ("mcp", (
        "pub const MAX_STDIO_LINE_BYTES = 10485760",
        "select_sse_rpc_event(",
        "is_safe_origin_header(",
        "transport.validate_header_lines(",
    )),
    ("a2a", (
        "hs.next_sse_event()",
        "transport.validate_header_lines(",
        "malformed SSE JSON frame",
    )),
    ("graphql", (
        "pub const MAX_SUB_SKIP_FRAMES = 256",
        "pub fn (s &Subscription) is_closed() bool",
        "validate_gql_vars_json(",
        "validate_init_payload_json(",
    )),
    ("otel", (
        "pub const MAX_EXPORT_PAYLOAD_BYTES = 10485760",
        "transport.validate_header_lines(",
    )),
    ("s3", (
        "transport.read_response_fd_limit(",
        "validate_s3_headers(",
    )),
    ("oauth2", (
        "transport.validate_no_crlf_nul(&at, \"oauth2 access_token\")",
        "transport.is_valid_http_token(&tt)",
    )),
)


class V140HttpCloudAiSseBoundsAuditTests(unittest.TestCase):
    def test_v140_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 40, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.40.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V140:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 120, f"{pkg_name}/README.md too short")

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 55)
        over_500 = []
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v140_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_v140_http_chunked_sse_cloud_and_ai_bounds(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v140_audit_"))
        try:
            ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)
            bundle = {
                "ca": Path(ca_crt).read_text(encoding="utf-8"),
                "sc": Path(srv_crt).read_text(encoding="utf-8"),
                "sk": Path(srv_key).read_text(encoding="utf-8"),
                "cc": Path(cli_crt).read_text(encoding="utf-8"),
                "ck": Path(cli_key).read_text(encoding="utf-8"),
            }
            (work / "mtls_bundle.json").write_text(json.dumps(bundle), encoding="utf-8")

            env = _xu_env(work)
            for name, marker in (
                ("v140_http_sse_bounds_a", "V140_PART_A_OK"),
                ("v140_http_sse_bounds_b", "V140_PART_B_OK"),
                ("v140_http_sse_bounds_c", "V140_PART_C_OK"),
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

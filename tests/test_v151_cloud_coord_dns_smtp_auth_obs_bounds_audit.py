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


TARGET_PKGS_V151 = (
    ("transport", (
        "pub fn enable_fd_nosigpipe(",
        "pub fn write_fd_deadline(",
        "pub fn read_fd_exact_deadline(",
        "pub fn read_fd_crlf_line_deadline(",
        "pub fn roundtrip_fd_limit_timeout(",
        "pub fn read_response_limit_deadline(",
    )),
    ("zookeeper", (
        "pub const MAX_ZK_CONNECT_RESP_BYTES = 4096",
        "pub const DEFAULT_ZK_IO_TIMEOUT_NS = 10000000000",
        "pub fn is_zk_retriable_prewrite_err(",
        "pub fn is_zk_retriable_stale_read_err(",
        "fn (p &Pool) get_session_ex(",
        "fn (p &TlsPool) get_ex(",
    )),
    ("dns", (
        "pub const DEFAULT_DNS_TIMEOUT_NS = 5000000000",
        "pub fn is_dns_retriable_stale_err(",
        "fn decode_rr_data_checked(",
        "fn (p &DnsPool) checkout_fd_ex(",
        "fn (p &TlsPool) get_ex(",
    )),
    ("smtp", (
        "pub const DEFAULT_SMTP_TIMEOUT_NS = 10000000000",
        "pub fn validate_plain_message(",
        "pub fn is_smtp_retriable_pre_data_err(",
        "pub fn read_response_deadline(",
        "fn (p &SmtpPool) checkout_fd_ex(",
        "fn (p &TlsPool) get_ex(",
    )),
    ("etcd", (
        "fn etcd_should_retry_resp(",
        "fn etcd_json_b64_checked(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("consul", (
        "fn consul_should_retry_resp(",
        "fn parse_kv_pairs_checked(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("nacos", (
        "fn nacos_should_retry_resp(",
        "extra_headers cannot override framing headers",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("oauth2", (
        "fn oa_request_pooled_retry_ex(",
        "fn parse_id_token_claims_for_aud(",
        "negative expires_in in response",
    )),
    ("otel", (
        "fn (t &Tracer) requeue_spans_front(",
        "fn (m &Meter) requeue_metrics_front(",
        "fn (l &Logger) requeue_logs_front(",
        "fn otel_is_transient_export_err(",
    )),
    ("prometheus", (
        "pub const MAX_HISTOGRAM_BUCKETS = 256",
        "pub const MAX_SUMMARY_QUANTILES = 32",
        "fn sort_labels_filtered(",
        "transport.write_inbound_all_deadline(",
        "pub fn (p &Pool) push_replace_metrics(",
    )),
)


class V151CloudCoordDnsSmtpAuthObsBoundsAuditTests(unittest.TestCase):
    def test_v151_manifest_contracts_readmes_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 51, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.51.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V151:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.51.0", readme, f"{pkg_name}/README.md missing v1.51.0 section")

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
        self.assertGreaterEqual(total_xu_files, 421)
        self.assertIn(str(total_xu_files), root_readme)

        for tf_name in ("v151_coord_dns_smtp_bounds_a.xu", "v151_oauth2_otel_prom_bounds_b.xu"):
            tf = ROOT / "tests" / tf_name
            self.assertTrue(tf.is_file(), f"missing {tf_name}")
            self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, f"{tf_name} >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_a = (ROOT / "tests" / "v151_coord_dns_smtp_bounds_a.xu").read_text(encoding="utf-8")
        src_b = (ROOT / "tests" / "v151_oauth2_otel_prom_bounds_b.xu").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v151_suite_") as td:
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
                ("v151_all55_zero_warn", all55_src, None),
                ("v151_coord_dns_smtp_bounds_a", src_a, "PASS v151_coord_dns_smtp_bounds_a"),
                ("v151_oauth2_otel_prom_bounds_b", src_b, "PASS v151_oauth2_otel_prom_bounds_b"),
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

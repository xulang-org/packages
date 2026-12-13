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


TARGET_PKGS_V139 = (
    ("kafka", (
        "pub const MAX_KAFKA_FRAME_BYTES = 67108864",
        "pub const MAX_KAFKA_DECOMPRESSED_BYTES = 67108864",
        "pub const MAX_KAFKA_STR_BYTES = 32767",
        "pub fn validate_kafka_str(",
        "pub fn verify_record_batch_crc(",
        "pub fn is_kafka_broker_app_err(",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsClient) is_closed() bool",
        "correlation_id mismatch",
    )),
    ("cassandra", (
        "pub const MAX_CQL_FRAME_BYTES = 16777216",
        "pub const MAX_CQL_SHORT_BYTES = 65535",
        "pub fn validate_cql_resp_header(",
        "pub fn validate_cql_outbound_frame(",
        "pub fn is_cql_server_err(",
        "pub fn (c &TlsClient) is_closed() bool",
        "invalid negative cell length",
    )),
    ("grpc", (
        "pub const MAX_H2_FRAME_BYTES = 16384",
        "pub const MAX_H2_CONTROL_FRAMES = 512",
        "pub const MAX_GRPC_MESSAGE_BYTES = 16777216",
        "pub fn validate_grpc_path(",
        "pub fn validate_h2_inbound_frame(",
        "too many HTTP/2 control frames",
    )),
    ("nats", (
        "pub const MAX_NATS_LINE_BYTES = 65536",
        "pub const MAX_NATS_PAYLOAD_BYTES = 16777216",
        "pub const MAX_NATS_BUF_BYTES = 16781312",
        "pub const MAX_NATS_CTRL_LINES = 256",
        "pub fn find_crlf_from(",
        "pub fn validate_nats_token(",
        "pub fn validate_nats_headers(",
        "pub fn is_nats_server_app_err(",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsNatsClient) is_closed() bool",
    )),
    ("memcached", (
        "pub const MAX_MC_VALUE_BYTES = 16777216",
        "pub const MAX_MC_LINE_BYTES = 65536",
        "pub const MAX_MC_BUF_BYTES = 16781312",
        "pub const MAX_MC_STATS_LINES = 4096",
        "pub fn find_crlf_from(",
        "pub fn is_mc_reusable_err(",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsClient) is_closed() bool",
    )),
    ("dns", (
        "pub const MIN_DNS_PACKET_BYTES = 12",
        "pub const MAX_DNS_PACKET_BYTES = 65535",
        "pub const MAX_DNS_RR_COUNT = 4096",
        "pub fn is_dns_rcode_err(",
        "pub fn validate_domain(",
        "pub fn (c &TlsClient) is_closed() bool",
        "packet missing QR response bit",
    )),
    ("smtp", (
        "pub const MAX_SMTP_LINE_BYTES = 4096",
        "pub const MAX_SMTP_RESP_LINES = 128",
        "pub const MAX_SMTP_MESSAGE_BYTES = 67108864",
        "pub fn validate_envelope_addr(",
        "pub fn validate_ehlo_domain(",
        "pub fn parse_smtp_status_line(",
        "pub fn is_smtp_reusable_rejection(",
        "pub fn (c &TlsClient) is_closed() bool",
    )),
    ("zookeeper", (
        "pub const MAX_ZK_FRAME_BYTES = 16777216",
        "pub const MAX_ZK_4LW_BYTES = 4194304",
        "pub const MAX_ZK_WATCH_EVENTS = 4096",
        "pub const MAX_ZK_SKIP_WATCH_FRAMES = 16384",
        "pub fn validate_zk_path(",
        "pub fn validate_zk_4lw_cmd(",
        "pub fn is_zk_fatal_session_err(",
        "pub fn (s &Session) is_closed() bool",
        "pub fn (s &TlsSession) is_closed() bool",
        "unexpected reply xid ",
    )),
)


class V139RemainingBinaryRpcBoundsAuditTests(unittest.TestCase):
    def test_v139_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 39, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.39.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V139:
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
        for tf in sorted((ROOT / "tests").glob("v139_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_v139_wire_bounds_oversize_and_desync_isolation(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v139_audit_"))
        try:
            ca_crt, srv_crt, srv_key, _cli_crt, _cli_key = _gen_mtls_certs(work)
            shutil.copyfile(srv_crt, work / "v139_srv_cert.pem")
            shutil.copyfile(srv_key, work / "v139_srv_key.pem")
            shutil.copyfile(ca_crt, work / "v139_ca_cert.pem")

            env = _xu_env(work)
            for name, marker in (
                ("v139_wire_bounds_a", "V139_PART_A_OK"),
                ("v139_wire_bounds_b", "V139_PART_B_OK"),
                ("v139_wire_bounds_c", "V139_PART_C_OK"),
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

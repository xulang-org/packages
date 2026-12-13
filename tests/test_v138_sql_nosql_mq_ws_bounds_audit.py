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


TARGET_PKGS_V138 = (
    ("mysql", (
        "const MAX_PACKET_BYTES = 16777215",
        "const MAX_RESULT_BYTES = 67108864",
        "length-encoded integer overflow",
        "expected EOF packet after column definitions",
        "is_mysql_desync_err(",
    )),
    ("postgres", (
        "const MAX_PG_PACKET_BYTES = 16777216",
        "const MAX_PG_RESULT_BYTES = 67108864",
        "const MAX_PG_NOTIFICATIONS = 1024",
        "result set exceeds maximum size",
        "COPY OUT exceeds maximum size",
        "qr.desync != 0",
    )),
    ("redis", (
        "pub const MAX_RESP_BYTES = 16777216",
        "pub const MAX_LINE_BYTES = 65536",
        "pub fn find_crlf_from(",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsClient) is_closed() bool",
        "response line exceeds limit",
    )),
    ("mongodb", (
        "pub const MAX_BSON_BYTES = 16777216",
        "pub fn valid_bson(",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsClient) is_closed() bool",
        "validate_command_doc(",
    )),
    ("rabbitmq", (
        "pub const MAX_AMQP_FRAME_BYTES = 16777216",
        "pub const MAX_AMQP_BODY_BYTES = 67108864",
        "pub const MAX_AMQP_HEARTBEAT_SKIP = 256",
        "pub fn decode_i32_signed(",
        "amqp_server_close_err(",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsClient) is_closed() bool",
    )),
    ("mqtt", (
        "pub const MAX_MQTT_STR_BYTES = 65535",
        "pub const MAX_CTRL_SKIP_PACKETS = 256",
        "non-minimal remaining length",
        "malformed PUBLISH QoS 3",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &TlsMqttClient) is_closed() bool",
    )),
    ("websocket", (
        "pub const MAX_CONTROL_PAYLOAD_BYTES = 125",
        "pub fn validate_dial_options(",
        "validate_ws_frame_header(",
        "decode_ws_ext_len(",
        "non-minimal extended payload length",
    )),
)


class V138SqlNosqlMqWsBoundsAuditTests(unittest.TestCase):
    def test_v138_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 38, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.38.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V138:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 120, f"{pkg_name}/README.md too short")

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v138_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_v138_wire_bounds_oversize_and_desync_isolation(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v138_audit_"))
        try:
            ca_crt, srv_crt, srv_key, _cli_crt, _cli_key = _gen_mtls_certs(work)
            shutil.copyfile(srv_crt, work / "v138_srv_cert.pem")
            shutil.copyfile(srv_key, work / "v138_srv_key.pem")
            shutil.copyfile(ca_crt, work / "v138_ca_cert.pem")

            env = _xu_env(work)
            for name, marker in (
                ("v138_wire_bounds_a", "V138_PART_A_OK"),
                ("v138_wire_bounds_b", "V138_PART_B_OK"),
                ("v138_wire_bounds_c", "V138_PART_C_OK"),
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

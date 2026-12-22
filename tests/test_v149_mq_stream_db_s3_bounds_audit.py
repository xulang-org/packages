from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _xu_env  # noqa: E402


TARGET_PKGS_V149 = (
    ("transport", (
        "c.buf.len == 0 && response_allows_keepalive(&resp, &c)",
    )),
    ("kafka", (
        "pub const MAX_KAFKA_BATCH_RECORDS = 262144",
        "pub const MAX_KAFKA_RECORD_HEADERS = 1024",
        "pub fn decompress_records_payload_limit(",
        "pub fn parse_fetch_records_limit(",
        "pub fn parse_fetch_records_strict(",
        "pub fn (p &Pool) fetch_records_limit(",
        "pub fn (p &TlsPool) produce_compressed(",
        "pub fn (p &TlsPool) fetch_records_limit(",
    )),
    ("nats", (
        "pub const MAX_NATS_DECOMPRESSED_BYTES = 16777216",
        "pub const MAX_NATS_HEADERS = 256",
        "pub fn compress_payload(",
        "pub fn decompress_payload_limit(",
        "pub fn decompress_header_msg_limit(",
        "pub fn (p &Pool) request_headers(",
    )),
    ("rabbitmq", (
        "pub const MAX_AMQP_DECOMPRESSED_BYTES = 67108864",
        "pub const MAX_AMQP_HEADERS = 256",
        "pub fn validate_amqp_shortstr(",
        "pub fn validate_publish_properties(",
        "pub fn compress_delivery_payload(",
        "pub fn decompress_delivery_limit(",
    )),
    ("mqtt", (
        "pub const MAX_DECOMPRESSED_BYTES = 16777216",
        "pub const MAX_SUBSCRIBE_TOPICS = 256",
        "pub fn validate_publish_topic(",
        "pub fn compress_payload(",
        "pub fn decompress_payload_limit(",
    )),
    ("postgres", (
        "pub fn (c PgConn) copy_to_stream(",
        "pub fn conn_from_fd(",
    )),
    ("mysql", (
        "pub fn (p &WirePool) query_stream_sql(",
        "pub fn conn_from_fd(",
    )),
    ("clickhouse", (
        "pub fn parse_tsv_stream(",
        "pub fn (c $&Client) exec_gzip(",
        "pub fn (p &Pool) exec_gzip(",
        "pub fn (p &Pool) query_tsv_stream(",
    )),
    ("influxdb", (
        "pub fn parse_flux_csv_stream(",
        "pub fn (c $&Client) write_raw_gzip(",
        "pub fn (p &Pool) write_raw_gzip(",
        "pub fn (p &Pool) query_flux_stream(",
    )),
    ("cassandra", (
        "pub fn (p &Pool) query_paged_stream(",
        "pub fn (p &TlsPool) query_paged_stream(",
    )),
    ("mongodb", (
        "pub const OP_COMPRESSED = 2012",
        "pub const COMPRESSOR_ZSTD = 3",
        "pub const MAX_MONGO_CURSOR_STREAM_BYTES = 67108864",
        "pub fn encode_op_compressed_zstd(",
        "pub fn decode_wire_msg_doc(",
        "pub fn (c $&Client) find_stream(",
    )),
    ("s3", (
        "pub fn (c $&Client) put_object_checked(",
        "pub fn (c $&Client) get_object_stream(",
        "pub fn (p &Pool) put_object_checked(",
        "pub fn (p &Pool) get_object_stream(",
        "pub fn (p &Pool) complete_multipart_upload(",
    )),
)


class V149MqStreamDbS3BoundsAuditTests(unittest.TestCase):
    def test_v149_manifest_contracts_readmes_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 49, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.49.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V149:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.49.0", readme, f"{pkg_name}/README.md missing v1.49.0 section")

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
        self.assertGreaterEqual(total_xu_files, 413)
        self.assertIn(str(total_xu_files), root_readme)

        for tf_name in ("v149_mq_compress_reconnect_bounds_a.xu", "v149_stream_db_s3_bounds_b.xu"):
            tf = ROOT / "tests" / tf_name
            self.assertTrue(tf.is_file(), f"missing {tf_name}")
            self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, f"{tf_name} >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_a = (ROOT / "tests" / "v149_mq_compress_reconnect_bounds_a.xu").read_text(encoding="utf-8")
        src_b = (ROOT / "tests" / "v149_stream_db_s3_bounds_b.xu").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v149_suite_") as td:
            base = Path(td)
            jobs = (
                ("v149_all55_zero_warn", all55_src, None),
                ("v149_mq_compress_reconnect_bounds_a", src_a, "PASS v149_mq_compress_reconnect_bounds_a"),
                ("v149_stream_db_s3_bounds_b", src_b, "PASS v149_stream_db_s3_bounds_b"),
            )

            def build_and_maybe_run(item):
                name, code, expected = item
                sub = base / name
                sub.mkdir(parents=True, exist_ok=True)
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

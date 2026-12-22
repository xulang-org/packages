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


TARGET_PKGS_V153 = (
    ("clickhouse", (
        "fn is_ch_readonly_sql(",
        "fn ch_is_prewrite_stale_err(",
        "fn ch_should_retry_resp(",
        "fn ch_require_json_dict(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("influxdb", (
        "fn influx_is_prewrite_stale_err(",
        "fn influx_should_retry_resp(",
        "fn influx_lines_have_explicit_ts(",
        "fn is_flux_error_header(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("s3", (
        "fn s3_is_prewrite_stale_err(",
        "fn s3_is_idempotent_op(",
        "fn s3_should_retry_resp(",
        "fn check_s3_200_xml_err(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("mongodb", (
        "pub const DEFAULT_MONGO_TIMEOUT_NS = 10000000000",
        "pub const MAX_MONGO_CURSOR_STEPS = 10000",
        "pub fn validate_mongo_ns(",
        "pub fn is_mongo_retriable_prewrite_err(",
        "pub fn is_mongo_retriable_stale_read_err(",
    )),
    ("cassandra", (
        "pub const DEFAULT_CQL_TIMEOUT_NS = 10000000000",
        "pub fn is_cql_readonly_stmt(",
        "pub fn validate_cql_batch_args(",
        "pub fn is_cql_retriable_prewrite_err(",
        "pub fn is_cql_retriable_stale_read_err(",
    )),
    ("postgres", (
        "pub const DEFAULT_PG_WIRE_TIMEOUT_NS = 10000000000",
        "pub fn is_pg_prewrite_err(",
        "pub fn is_pg_stale_read_err(",
        "pub fn is_pg_readonly_sql(",
        "fn begin_pg_op_deadline(",
    )),
    ("mysql", (
        "pub const DEFAULT_MYSQL_WIRE_TIMEOUT_NS = 10000000000",
        "pub fn is_mysql_prewrite_err(",
        "pub fn is_mysql_stale_read_err(",
        "pub fn is_mysql_readonly_sql(",
        "fn begin_mysql_op_deadline(",
    )),
    ("sqlite", (
        "pub tx_query_only bool",
        "pub fn (c SqliteConn) exec_script_context(",
        "fn run_script_with_deadline(",
        "fn split_sqlite_top_stmts(",
        "fn sqlite_has_nul_byte(",
    )),
)


class V153DbStorageBoundsAuditTests(unittest.TestCase):
    def test_v153_manifest_contracts_readmes_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 53, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.53.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V153:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.53.0", readme, f"{pkg_name}/README.md missing v1.53.0 section")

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
        self.assertGreaterEqual(total_xu_files, 428)
        self.assertIn(str(total_xu_files), root_readme)

        for tf_name in ("v153_olap_nosql_s3_bounds_a.xu", "v153_relational_sql_bounds_b.xu"):
            tf = ROOT / "tests" / tf_name
            self.assertTrue(tf.is_file(), f"missing {tf_name}")
            self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, f"{tf_name} >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_a = (ROOT / "tests" / "v153_olap_nosql_s3_bounds_a.xu").read_text(encoding="utf-8")
        src_b = (ROOT / "tests" / "v153_relational_sql_bounds_b.xu").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v153_suite_") as td:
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
                ("v153_all55_zero_warn", all55_src, None),
                ("v153_olap_nosql_s3_bounds_a", src_a, "PASS v153_olap_nosql_s3_bounds_a"),
                ("v153_relational_sql_bounds_b", src_b, "PASS v153_relational_sql_bounds_b"),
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

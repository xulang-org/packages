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
from test_v120_connpool_ecosystem import XU  # noqa: E402
from test_v121_middleware_tls_pools import _gen_mtls_certs, _xu_env  # noqa: E402


TARGET_PKGS_V160 = (
    ("postgres", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_bytea_lz4(",
        "pub fn decompress_bytea_lz4_limit(",
        "pub fn encode_bytea_hex_lz4(",
        "pub fn decode_bytea_hex_lz4_limit(",
        "pub fn bytea_sql_literal_lz4(",
        "pub fn bytea_param_lz4(",
        "pub fn (c PgConn) exec_bytea_lz4(",
        "pub fn (c PgConn) query_bytea_lz4_limit(",
        "pub fn (c PgConn) copy_from_bytea_lz4(",
        "pub fn (c PgConn) copy_to_lz4_limit(",
        "pub fn (p &WirePool) exec_bytea_sql_lz4(",
        "pub fn (p &WirePool) query_bytea_lz4_limit(",
        "pub fn pool_exec_bytea_lz4(",
        "pub fn pool_query_bytea_lz4_limit(",
    )),
    ("mysql", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_blob_lz4(",
        "pub fn decompress_blob_lz4_limit(",
        "pub fn encode_blob_hex_lz4(",
        "pub fn blob_sql_literal_lz4(",
        "pub fn decode_blob_hex_lz4_limit(",
        "pub fn blob_param_lz4(",
        "pub fn conn_exec_blob_lz4(",
        "pub fn conn_query_blob_lz4_limit(",
        "pub fn (p &WirePool) exec_blob_sql_lz4(",
        "pub fn (p &WirePool) query_blob_lz4_limit(",
        "pub fn pool_exec_blob_lz4(",
        "pub fn pool_query_blob_lz4_limit(",
    )),
    ("sqlite", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_blob_lz4(",
        "pub fn decompress_blob_lz4_limit(",
        "pub fn encode_blob_hex_lz4(",
        "pub fn blob_sql_literal_lz4(",
        "pub fn decode_blob_hex_lz4_limit(",
        "pub fn blob_param_lz4(",
        "pub fn conn_init_lz4_table(",
        "pub fn conn_put_blob_lz4(",
        "pub fn conn_get_blob_lz4_limit(",
        "pub fn conn_delete_blob_lz4(",
        "pub fn pool_init_lz4_table(",
        "pub fn pool_put_blob_lz4(",
        "pub fn pool_get_blob_lz4_limit(",
        "pub fn pool_delete_blob_lz4(",
    )),
    ("zookeeper", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_znode_lz4(",
        "pub fn decompress_znode_lz4_limit(",
        "pub fn (s $&Session) create_lz4(",
        "pub fn (s $&Session) set_data_lz4(",
        "pub fn (s $&Session) get_data_lz4_limit(",
        "pub fn (s $&TlsSession) create_lz4(",
        "pub fn (s $&TlsSession) set_data_lz4(",
        "pub fn (s $&TlsSession) get_data_lz4_limit(",
        "pub fn (p &Pool) create_lz4(",
        "pub fn (p &Pool) set_data_lz4(",
        "pub fn (p &Pool) get_data_lz4_limit(",
        "pub fn (p &TlsPool) create_lz4(",
        "pub fn (p &TlsPool) set_data_lz4(",
        "pub fn (p &TlsPool) get_data_lz4_limit(",
    )),
    ("smtp", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        'pub const MIME_TYPE_LZ4 = "application/x-lz4"',
        "pub fn compress_attachment_lz4(",
        "pub fn decompress_attachment_lz4_limit(",
        "pub fn decode_base64_attachment_lz4_limit(",
        "pub fn (m $&RichMessage) add_attachment_lz4(",
        "pub fn (c SmtpClient) send_attachment_lz4(",
        "pub fn (c $&TlsClient) send_attachment_lz4(",
        "pub fn (p &SmtpPool) send_attachment_lz4(",
        "pub fn (p &TlsPool) send_attachment_lz4(",
    )),
    ("prompt", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_prompt_lz4(",
        "pub fn decompress_prompt_lz4_limit(",
        "pub fn (e &Executor) run_rendered_lz4(",
        "pub fn (e &Executor) run_template_lz4(",
        "pub fn (e &Executor) extract_json_lz4(",
        "pub fn (e &Executor) extract_template_json_lz4(",
    )),
    ("eval", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_dataset_lz4(",
        "pub fn decompress_dataset_lz4_limit(",
        "pub fn save_cases_jsonl_lz4(",
        "pub fn load_cases_jsonl_lz4_limit(",
        "pub fn (j &Judge) score_lz4(",
        "pub fn (j &Judge) compare_lz4(",
        "pub fn (j &Judge) compare_debiased_lz4(",
        "pub fn (j &Judge) evaluate_rag_lz4(",
    )),
    ("guardrails", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_text_lz4(",
        "pub fn decompress_text_lz4_limit(",
        "pub fn (g &SafetyGuard) classify_lz4(",
        "pub fn (g &SafetyGuard) check_input_lz4(",
        "pub fn (g &SafetyGuard) check_output_lz4(",
        "pub fn (g &SafetyGuard) run_red_team_strict_lz4(",
    )),
    ("synth", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_dataset_lz4(",
        "pub fn decompress_dataset_lz4_limit(",
        "pub fn save_sft_jsonl_lz4(",
        "pub fn load_sft_jsonl_lz4_limit(",
        "pub fn load_sft_jsonl_lz4_recoverable_limit(",
        "pub fn (g &Generator) generate_sft_lz4(",
        "pub fn (g &Generator) generate_dpo_pair_lz4(",
        "pub fn (g &Generator) distill_dataset_lz4(",
        "pub fn (g &Generator) evolve_instruction_lz4(",
        "pub fn (g &Generator) generate_rlvr_lz4(",
    )),
)


def _build_xu_0182(work: Path, name: str, source: str) -> Path:
    proj = work / name
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "xu.xun").write_text(
        f'module: {name}\nversion: !ver 0.1.0\nxu: !ver 0.18.2\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
        encoding="utf-8",
    )
    (proj / "main.xu").write_text(source, encoding="utf-8")
    exe = work / (name + "_bin")
    res = subprocess.run(
        [str(XU), "build", str(proj / "main.xu"), "-o", str(exe)],
        cwd=proj,
        env=_xu_env(work),
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode != 0 or "warning:" in (res.stdout + res.stderr).lower():
        raise AssertionError(f"build failed or emitted warnings:\n{res.stdout}\n{res.stderr}")
    return exe


class V160SqlBlobPoolsLz4BoundsTests(unittest.TestCase):
    def test_v160_manifest_contracts_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 60, 0))
        xm = re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(xm)
        self.assertGreaterEqual(tuple(int(x) for x in xm.groups()), (0, 18, 2))
        self.assertIn("xu: !ver 0.18.2", manifest)

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.60.0", root_readme)
        self.assertIn("xu: !ver 0.18.2", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V160:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.60.0", readme, f"{pkg_name}/README.md missing v1.60.0 section")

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
                self.assertNotIn(
                    'Accept-Encoding: gzip, zstd\\r\\n"',
                    txt,
                    f"{pkg.name}/{xu_file.name} still has legacy Accept-Encoding without lz4",
                )
        self.assertGreaterEqual(total_xu_files, 466)
        self.assertIn(str(total_xu_files), root_readme)

        tf_a = ROOT / "tests" / "v160_sql_blob_pools_lz4_bounds_a.xu"
        tf_b = ROOT / "tests" / "v160_sql_blob_pools_lz4_bounds_b.xu"
        for tf in (tf_a, tf_b):
            self.assertTrue(tf.is_file(), f"missing {tf.name}")
            self.assertLess(
                len(tf.read_text(encoding="utf-8").splitlines()),
                500,
                f"{tf.name} >= 500 lines",
            )

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_a = tf_a.read_text(encoding="utf-8")
        src_b = tf_b.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v160_suite_") as td:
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
                ("v160_all55_zero_warn", all55_src, None),
                ("v160_sql_blob_pools_lz4_bounds_a", src_a, "PASS v160_sql_blob_pools_lz4_bounds_a"),
                ("v160_sql_blob_pools_lz4_bounds_b", src_b, "PASS v160_sql_blob_pools_lz4_bounds_b"),
            )

            def build_and_maybe_run(item):
                name, code, expected = item
                sub = base / name
                sub.mkdir(parents=True, exist_ok=True)
                (sub / "mtls_bundle.json").write_text(bundle_json, encoding="utf-8")
                exe = _build_xu_0182(sub, name, code)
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

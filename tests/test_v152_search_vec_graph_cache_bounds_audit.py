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


TARGET_PKGS_V152 = (
    ("redis", (
        "pub const DEFAULT_REDIS_TIMEOUT_NS = 10000000000",
        "pub const MAX_PIPELINE_COMMANDS = 65536",
        "pub const MAX_PIPELINE_BYTES = 33554432",
        "pub fn is_redis_readonly_cmd(",
        "pub fn is_redis_retriable_prewrite_err(",
        "pub fn is_redis_retriable_stale_read_err(",
        "fn format_finite_redis_f64(",
        "fn (p &Pool) get_ex(",
        "fn (p &TlsPool) get_ex(",
    )),
    ("memcached", (
        "pub const MAX_MC_ITEMS_COUNT = 4096",
        "pub const MAX_MC_TOTAL_VALUE_BYTES = 33554432",
        "pub const DEFAULT_MC_TIMEOUT_NS = 5000000000",
        "pub fn is_mc_retriable_prewrite_err(",
        "pub fn is_mc_retriable_stale_read_err(",
        "fn validate_store_args(",
        "fn (p &Pool) get_ex(",
        "fn (p &TlsPool) get_ex(",
    )),
    ("elasticsearch", (
        "fn es_should_retry_resp(",
        "fn es_require_json_dict(",
        "fn es_is_prewrite_stale_err(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("meilisearch", (
        "fn meili_should_retry_resp(",
        "fn meili_require_json_dict(",
        "fn meili_has_task_uid(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("neo4j", (
        "fn neo4j_should_retry_resp(",
        "fn check_neo4j_body(",
        "pub fn (tx &Transaction) is_closed(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("qdrant", (
        "fn qd_should_retry_resp(",
        "fn qd_require_json_dict(",
        "fn validate_qdrant_score_threshold(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("milvus", (
        "fn milvus_should_retry_resp(",
        "fn milvus_require_json_dict(",
        "fn check_milvus_mutation_at(",
        "fn milvus_is_prewrite_stale_err(",
        "transport.roundtrip_fd_limit_timeout(",
    )),
    ("chroma", (
        "fn chroma_should_retry_resp(",
        "fn chroma_require_json_dict(",
        "missing collection id in response",
        "missing query ids array",
        "transport.roundtrip_fd_limit_timeout(",
    )),
)


class V152SearchVecGraphCacheBoundsAuditTests(unittest.TestCase):
    def test_v152_manifest_contracts_readmes_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 52, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.52.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V152:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.52.0", readme, f"{pkg_name}/README.md missing v1.52.0 section")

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
        self.assertGreaterEqual(total_xu_files, 427)
        self.assertIn(str(total_xu_files), root_readme)

        for tf_name in ("v152_search_vec_graph_bounds_a.xu", "v152_redis_memcached_cache_bounds_b.xu"):
            tf = ROOT / "tests" / tf_name
            self.assertTrue(tf.is_file(), f"missing {tf_name}")
            self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, f"{tf_name} >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_a = (ROOT / "tests" / "v152_search_vec_graph_bounds_a.xu").read_text(encoding="utf-8")
        src_b = (ROOT / "tests" / "v152_redis_memcached_cache_bounds_b.xu").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v152_suite_") as td:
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
                ("v152_all55_zero_warn", all55_src, None),
                ("v152_search_vec_graph_bounds_a", src_a, "PASS v152_search_vec_graph_bounds_a"),
                ("v152_redis_memcached_cache_bounds_b", src_b, "PASS v152_redis_memcached_cache_bounds_b"),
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

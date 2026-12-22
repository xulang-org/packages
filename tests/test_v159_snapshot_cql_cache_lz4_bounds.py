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


TARGET_PKGS_V159 = (
    ("rag", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_snapshot_lz4(",
        "pub fn decompress_snapshot_lz4_limit(",
        "pub fn (s &MemoryStore) save_lz4(",
        "pub fn load_lz4_limit(",
        "pub fn load_lz4(",
        "pub fn load_lz4_recoverable(",
        "pub fn (kg &KnowledgeGraph) save_lz4(",
        "pub fn load_knowledge_graph_lz4_limit(",
        "pub fn load_knowledge_graph_lz4_recoverable(",
    )),
    ("agent", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_checkpoint_lz4(",
        "pub fn decompress_checkpoint_lz4_limit(",
        "pub fn (m &AgentMemory) save_lz4(",
        "pub fn load_memory_lz4_limit(",
        "pub fn load_memory_lz4_recoverable(",
        "pub fn (s &Session) save_checkpoint_lz4(",
        "pub fn load_session_checkpoint_lz4_limit(",
        "pub fn load_session_checkpoint_lz4_recoverable(",
        "pub fn save_graph_checkpoint_lz4(",
        "pub fn load_graph_checkpoint_lz4_limit(",
        "pub fn load_graph_checkpoint_lz4_recoverable(",
    )),
    ("cassandra", (
        "#compress/lz4",
        "pub const FLAG_COMPRESSION = 1",
        'pub const COMPRESSION_LZ4 = "lz4"',
        "pub fn compress_cql_body_lz4(",
        "pub fn decompress_cql_body_lz4_limit(",
        "pub fn val_blob_lz4(",
        "pub fn decode_blob_lz4_limit(",
        "pub fn build_startup_frame_lz4(",
        "pub fn build_frame_lz4(",
        "pub fn validate_cql_resp_header_lz4(",
        "pub fn (c $&TlsClient) query_lz4_limit(",
        "pub fn (p &Pool) query_lz4_limit(",
        "pub fn (p &Pool) execute_lz4(",
        "pub fn (p &Pool) batch_lz4(",
        "pub fn (p &TlsPool) query_lz4_limit(",
        "pub fn (p &TlsPool) execute_lz4(",
        "pub fn (p &TlsPool) batch_lz4(",
    )),
    ("redis", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_value_lz4(",
        "pub fn decompress_value_lz4_limit(",
        "pub fn (c $&Client) set_lz4(",
        "pub fn (c $&Client) set_ex_lz4(",
        "pub fn (c $&Client) get_lz4_limit(",
        "pub fn (c $&Client) hset_lz4(",
        "pub fn (c $&Client) hget_lz4_limit(",
        "pub fn (c $&TlsClient) set_lz4(",
        "pub fn (c $&TlsClient) get_lz4_limit(",
        "pub fn (p &Pool) set_lz4(",
        "pub fn (p &Pool) get_lz4_limit(",
        "pub fn (p &Pool) hset_lz4(",
        "pub fn (p &Pool) hget_lz4_limit(",
        "pub fn (p &TlsPool) set_lz4(",
        "pub fn (p &TlsPool) get_lz4_limit(",
        "pub fn (p &TlsPool) hset_lz4(",
        "pub fn (p &TlsPool) hget_lz4_limit(",
    )),
    ("memcached", (
        "#compress/lz4",
        "pub const FLAG_LZ4 = 16",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_value_lz4(",
        "pub fn decompress_value_lz4_limit(",
        "pub fn decode_item_lz4_limit(",
        "pub fn (c $&Client) set_lz4(",
        "pub fn (c $&Client) cas_lz4(",
        "pub fn (c $&Client) get_lz4_limit(",
        "pub fn (c $&TlsClient) set_lz4(",
        "pub fn (c $&TlsClient) cas_lz4(",
        "pub fn (c $&TlsClient) get_lz4_limit(",
        "pub fn (p &Pool) set_lz4(",
        "pub fn (p &Pool) cas_lz4(",
        "pub fn (p &Pool) get_lz4_limit(",
        "pub fn (p &TlsPool) set_lz4(",
        "pub fn (p &TlsPool) cas_lz4(",
        "pub fn (p &TlsPool) get_lz4_limit(",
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


class V159SnapshotCqlCacheLz4BoundsTests(unittest.TestCase):
    def test_v159_manifest_contracts_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 59, 0))
        xm = re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(xm)
        self.assertGreaterEqual(tuple(int(x) for x in xm.groups()), (0, 18, 2))
        self.assertIn("xu: !ver 0.18.2", manifest)

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.59.0", root_readme)
        self.assertIn("xu: !ver 0.18.2", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V159:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.59.0", readme, f"{pkg_name}/README.md missing v1.59.0 section")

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
        self.assertGreaterEqual(total_xu_files, 457)
        self.assertIn(str(total_xu_files), root_readme)

        tf = ROOT / "tests" / "v159_snapshot_cql_cache_lz4_bounds.xu"
        self.assertTrue(tf.is_file(), "missing v159_snapshot_cql_cache_lz4_bounds.xu")
        self.assertLess(
            len(tf.read_text(encoding="utf-8").splitlines()),
            500,
            "v159_snapshot_cql_cache_lz4_bounds.xu >= 500 lines",
        )

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_v159 = tf.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v159_suite_") as td:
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
                ("v159_all55_zero_warn", all55_src, None),
                ("v159_snapshot_cql_cache_lz4_bounds", src_v159, "PASS v159_snapshot_cql_cache_lz4_bounds"),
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

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(build_and_maybe_run, jobs))


if __name__ == "__main__":
    unittest.main()

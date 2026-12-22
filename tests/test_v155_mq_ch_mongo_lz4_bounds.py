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


TARGET_PKGS_V155 = (
    ("nats", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "lz4.compress(",
        "pub fn (c $&Client) publish_lz4(",
        "pub fn (c $&TlsNatsClient) publish_lz4(",
        "pub fn (p &Pool) publish_lz4(",
        "pub fn (p &TlsPool) publish_lz4(",
        "transport.decompress_body(",
    )),
    ("rabbitmq", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "lz4.compress(",
        "pub fn compressed_publish_properties(",
        "pub fn (c $&Client) publish_lz4(",
        "pub fn (c $&TlsClient) publish_lz4(",
        "pub fn (p &Pool) publish_lz4(",
        "pub fn (p &TlsPool) publish_lz4(",
        "transport.decompress_body(",
    )),
    ("mqtt", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "lz4.compress(",
        "pub fn (c $&Client) publish_lz4(",
        "pub fn (c $&TlsMqttClient) publish_lz4(",
        "pub fn (p &Pool) publish_lz4(",
        "pub fn (p &TlsPool) publish_lz4(",
        "transport.decompress_body(",
    )),
    ("clickhouse", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_query_body(",
        "pub fn (c $&Client) exec_lz4(",
        "pub fn (c $&Client) query_lz4(",
        "pub fn (p &Pool) exec_lz4(",
        "pub fn (p &Pool) query_lz4(",
    )),
    ("mongodb", (
        "#compress/lz4",
        "pub const COMPRESSOR_LZ4 = 4",
        "pub fn validate_mongo_compressor_id(",
        "pub fn encode_op_compressed_lz4(",
        "pub fn (c $&Client) run_command_lz4(",
        "pub fn (c $&TlsClient) run_command_lz4(",
        "pub fn (p &Pool) run_command_lz4(",
        "pub fn (p &TlsPool) run_command_lz4(",
        "transport.lz4_decompress_limit(",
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


class V155MqChMongoLz4BoundsTests(unittest.TestCase):
    def test_v155_manifest_contracts_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 55, 0))
        xm = re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(xm)
        self.assertGreaterEqual(tuple(int(x) for x in xm.groups()), (0, 18, 2))
        self.assertIn("xu: !ver 0.18.2", manifest)

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.55.0", root_readme)
        self.assertIn("xu: !ver 0.18.2", root_readme)

        transport_src = (ROOT / "transport" / "http_decode.xu").read_text(encoding="utf-8")
        self.assertIn('enc == "x-lz4"', transport_src)

        for pkg_name, required_tokens in TARGET_PKGS_V155:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.55.0", readme, f"{pkg_name}/README.md missing v1.55.0 section")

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
        self.assertGreaterEqual(total_xu_files, 429)
        self.assertIn(str(total_xu_files), root_readme)

        tf = ROOT / "tests" / "v155_mq_ch_mongo_lz4_bounds.xu"
        self.assertTrue(tf.is_file(), "missing v155_mq_ch_mongo_lz4_bounds.xu")
        self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, "v155_mq_ch_mongo_lz4_bounds.xu >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_v155 = tf.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v155_suite_") as td:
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
                ("v155_all55_zero_warn", all55_src, None),
                ("v155_mq_ch_mongo_lz4_bounds", src_v155, "PASS v155_mq_ch_mongo_lz4_bounds"),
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

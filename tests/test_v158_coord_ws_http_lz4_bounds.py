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


TARGET_PKGS_V158 = (
    ("etcd", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_etcd_payload(",
        "pub fn (c $&Client) request_lz4(",
        "pub fn (c $&Client) put_lz4(",
        "pub fn (c $&Client) compare_and_swap_lz4(",
        "pub fn (p &Pool) put_lz4(",
        "pub fn (p &Pool) txn_raw_lz4(",
        "pub fn (p &Pool) compare_and_swap_lz4(",
    )),
    ("consul", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_consul_payload(",
        "pub fn (c $&Client) put_kv_lz4(",
        "pub fn (c $&Client) put_kv_cas_lz4(",
        "pub fn (c $&Client) register_service_lz4(",
        "pub fn (p &Pool) put_kv_lz4(",
        "pub fn (p &Pool) put_kv_cas_lz4(",
        "pub fn (p &Pool) register_service_lz4(",
    )),
    ("nacos", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_nacos_payload(",
        "pub fn (c Client) publish_config_lz4(",
        "pub fn (c Client) publish_config_typed_lz4(",
        "pub fn (p &Pool) publish_config_lz4(",
        "pub fn (p &Pool) publish_config_typed_lz4(",
    )),
    ("websocket", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        "pub fn compress_payload_lz4(",
        "pub fn decompress_payload_lz4_limit(",
        "pub fn (c WsClient) send_lz4(",
        "pub fn (c WsClient) read_lz4_limit(",
        "pub fn (c WsClient) send_lz4_secure(",
        "pub fn (c WsClient) read_lz4_secure_limit(",
        "pub fn (p &WsPool) roundtrip_lz4_limit(",
        "pub fn (p &WsPool) echo_lz4(",
    )),
    ("transport", (
        "#compress/lz4",
        'pub const ENCODING_LZ4 = "lz4"',
        'pub const ACCEPT_ENCODING_ALL = "gzip, zstd, lz4"',
        "pub fn normalize_http_encoding(",
        "pub fn compress_http_body_limit(",
        "pub fn build_http_request_lz4(",
        "pub fn (p &ConnPool) post_lz4_limit(",
        "pub fn (c &PoolCache) post_lz4_limit(",
    )),
    ("oauth2", (
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn client_credentials_lz4(",
        "pub fn introspect_token_lz4(",
    )),
    ("openai", (
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_request_payload(",
        "pub fn (c &Client) chat_compressed(",
        "pub fn (c &Client) chat_lz4(",
    )),
    ("anthropic", (
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_messages_payload(",
        "pub fn (c &Client) messages_compressed(",
        "pub fn (c &Client) messages_lz4(",
    )),
    ("gemini", (
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_generate_payload(",
        "pub fn (c &Client) generate_compressed(",
        "pub fn (c &Client) generate_lz4(",
    )),
    ("cohere", (
        'pub const ENCODING_LZ4 = "lz4"',
        "Accept-Encoding: gzip, zstd, lz4",
        "pub fn compress_chat_payload(",
        "pub fn (c &Client) chat_compressed(",
        "pub fn (c &Client) chat_with_lz4(",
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


class V158CoordWsHttpLz4BoundsTests(unittest.TestCase):
    def test_v158_manifest_contracts_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 58, 0))
        xm = re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(xm)
        self.assertGreaterEqual(tuple(int(x) for x in xm.groups()), (0, 18, 2))
        self.assertIn("xu: !ver 0.18.2", manifest)

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.58.0", root_readme)
        self.assertIn("xu: !ver 0.18.2", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V158:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.58.0", readme, f"{pkg_name}/README.md missing v1.58.0 section")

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
        self.assertGreaterEqual(total_xu_files, 451)
        self.assertIn(str(total_xu_files), root_readme)

        tf = ROOT / "tests" / "v158_coord_ws_http_lz4_bounds.xu"
        self.assertTrue(tf.is_file(), "missing v158_coord_ws_http_lz4_bounds.xu")
        self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, "v158_coord_ws_http_lz4_bounds.xu >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_v158 = tf.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v158_suite_") as td:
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
                ("v158_all55_zero_warn", all55_src, None),
                ("v158_coord_ws_http_lz4_bounds", src_v158, "PASS v158_coord_ws_http_lz4_bounds"),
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

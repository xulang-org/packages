import json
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

HTTP_CLOUD_POOLS = (
    ("etcd", "Pool"),
    ("consul", "Pool"),
    ("nacos", "Pool"),
    ("qdrant", "Pool"),
    ("milvus", "MilvusPool"),
    ("chroma", "Pool"),
    ("clickhouse", "Pool"),
    ("influxdb", "Pool"),
    ("elasticsearch", "Pool"),
    ("meilisearch", "MeiliPool"),
    ("neo4j", "Pool"),
    ("s3", "Pool"),
    ("prometheus", "Pool"),
)


class V129HttpCloudPoolsTtlReadmesTests(unittest.TestCase):
    def test_v129_manifest_sub500_all310_files_lock_outside_io_and_synced_readmes(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 29, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)

        over_500 = []
        stale_readmes = []
        xu_count = 0
        forbidden_readme_phrases = (
            "connection-object pool migration",
            "TLS connections are not pooled",
            "`Pool.search` currently fails",
            "`Pool.search` and `Pool.search_match` currently fail",
            "未实现总连接上限、借用等待取消、闲置超时",
            "没有闲置过期",
            "没有 max_open、等待队列、空闲超时",
            "establish a verified TLS connection per request",
        )

        for pkg in packages:
            readme_path = pkg / "README.md"
            self.assertTrue(readme_path.is_file(), f"{pkg.name} missing README.md")
            rtxt = readme_path.read_text(encoding="utf-8")
            for phrase in forbidden_readme_phrases:
                if phrase in rtxt:
                    stale_readmes.append(f"{pkg.name}: {phrase}")
            for xu_file in sorted(pkg.glob("*.xu")):
                xu_count += 1
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")

        self.assertGreaterEqual(xu_count, 310)
        self.assertEqual(over_500, [], f"Files reaching or exceeding 500-line ceiling: {over_500}")
        self.assertEqual(stale_readmes, [], f"Stale v1.0.0 README claims found: {stale_readmes}")

        # Verify shared transport/http_pool_state.xu executes zero conn_close inside channel critical sections
        hps = (ROOT / "transport" / "http_pool_state.xu").read_text(encoding="utf-8")
        for lock_take, lock_put in (("<-meta", "meta <- m"), ("<-state", "state <- st")):
            pos = 0
            while True:
                idx = hps.find(lock_take, pos)
                if idx < 0:
                    break
                end_idx = hps.find(lock_put, idx)
                self.assertGreater(end_idx, idx, f"Unmatched {lock_take} in transport/http_pool_state.xu")
                crit = hps[idx:end_idx]
                self.assertNotIn("sp_quiet_close_fd(", crit)
                self.assertNotIn("net.conn_close(", crit)
                pos = end_idx + len(lock_put)

        # Verify all 13 HTTP & cloud-native pools implement full TTL + is_closed + dual-mode seeding contracts & synced READMEs
        for pkg_name, struct_name in HTTP_CLOUD_POOLS:
            pool_src = "\n".join(
                f.read_text(encoding="utf-8") for f in sorted((ROOT / pkg_name).glob("pool*.xu"))
            )
            for required_sig in (
                f"pub fn (p &{struct_name}) is_closed() bool",
                f"pub fn (p &{struct_name}) idle_count() int",
                f"pub fn (p &{struct_name}) plain_idle_count() int",
                f"pub fn (p &{struct_name}) tls_idle_count() int",
                f"pub fn (p &{struct_name}) set_idle_ttl_ns(ttl_ns int)",
                f"pub fn (p &{struct_name}) idle_ttl_ns() int",
                f"pub fn (p &{struct_name}) evict_expired() int",
                f"pub fn (p &{struct_name}) seed_fd(fd int) int",
                f"pub fn (p &{struct_name}) seed_tls_conn(conn transport.Conn) int",
            ):
                self.assertIn(required_sig, pool_src, f"{pkg_name} missing {required_sig}")
            self.assertNotIn("net.conn_close(", pool_src, f"{pkg_name} should delegate fd close to transport.sp_*")

            rtxt = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            for doc_token in ("set_idle_ttl_ns", "evict_expired", "is_closed", "set_tls_pem"):
                self.assertIn(doc_token, rtxt, f"{pkg_name}/README.md missing {doc_token}")

        # Joint 54-package zero-warning compilation check
        work = Path(tempfile.mkdtemp(prefix="xu_v129_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v129_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_all13_http_cloud_pools_plaintext_and_https_mtls_ttl_and_post_close_guards(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v129_inproc_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)
        (work / "mtls_bundle.json").write_text(
            json.dumps({
                "ca": ca_crt.read_text(encoding="utf-8"),
                "sc": srv_crt.read_text(encoding="utf-8"),
                "sk": srv_key.read_text(encoding="utf-8"),
                "cc": cli_crt.read_text(encoding="utf-8"),
                "ck": cli_key.read_text(encoding="utf-8"),
            }),
            encoding="utf-8",
        )
        try:
            for name, marker in (
                ("v129_http_pools_a", "V129_PLAIN_TTL_OK"),
                ("v129_http_pools_b", "V129_HTTPS_MTLS_TTL_OK"),
            ):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                self.assertLess(len(fixture_src.splitlines()), 500, f"tests/{name}.xu must stay < 500 lines")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=_xu_env(work),
                    timeout=45,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

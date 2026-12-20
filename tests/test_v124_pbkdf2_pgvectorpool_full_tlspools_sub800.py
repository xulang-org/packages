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


class V124Pbkdf2PgVectorPoolFullTlsPoolsSub800Tests(unittest.TestCase):
    def test_all_54_packages_strictly_under_800_lines_13_tls_pem_12_tlspools_and_zero_warnings(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 24, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)

        over_800 = []
        legacy_json = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 800:
                    over_800.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
                if "json.parse(" in text or "json.Doc" in text:
                    legacy_json.append(str(xu_file.relative_to(ROOT)))

        self.assertEqual(over_800, [], f"Files exceeding strict <800-line budget: {over_800}")
        self.assertEqual(legacy_json, [], f"Files still using legacy json.parse/json.Doc: {legacy_json}")

        # Verify 13/13 binary/TCP packages with TLS clients support tls_connect_pem & tls_from_conn
        for bpkg, fname in (
            ("postgres", "tls_client.xu"),
            ("mysql", "tls.xu"),
            ("dns", "tls.xu"),
            ("redis", "tls.xu"),
            ("kafka", "tls.xu"),
            ("mongodb", "tls.xu"),
            ("mqtt", "tls.xu"),
            ("nats", "tls.xu"),
            ("rabbitmq", "tls.xu"),
            ("smtp", "tls.xu"),
            ("cassandra", "tls.xu"),
            ("memcached", "tls.xu"),
            ("zookeeper", "tls.xu"),
        ):
            tls_src = (ROOT / bpkg / fname).read_text(encoding="utf-8")
            self.assertIn("pub fn tls_connect_pem(", tls_src, f"{bpkg}/{fname} missing tls_connect_pem")
            self.assertIn("pub fn tls_from_conn(", tls_src, f"{bpkg}/{fname} missing tls_from_conn")

        # Verify all 12 TlsPool packages + websocket.WsPool
        for tls_pool_pkg in (
            "redis", "kafka", "nats", "mongodb", "grpc",
            "cassandra", "memcached", "rabbitmq", "mqtt", "smtp", "dns", "zookeeper",
        ):
            combined = "\n".join(
                f.read_text(encoding="utf-8") for f in sorted((ROOT / tls_pool_pkg).glob("*.xu"))
            )
            self.assertIn("pub struct TlsPool", combined, f"{tls_pool_pkg} missing TlsPool")
            self.assertIn("pub fn new_tls_pool(", combined, f"{tls_pool_pkg} missing new_tls_pool")

        # Verify postgres SCRAM-SHA-256 uses stdlib #crypto/pbkdf2
        for auth_rel in ("postgres/auth.xu", "postgres/tlsauth.xu"):
            auth_src = (ROOT / auth_rel).read_text(encoding="utf-8")
            self.assertIn("#crypto/pbkdf2", auth_src)
            self.assertIn("pbkdf2.key_sha256(", auth_src)

        # Verify rag.PgVectorPool supports transactional upsert_batch
        rag_src = "\n".join(
            f.read_text(encoding="utf-8") for f in sorted((ROOT / "rag").glob("*.xu"))
        )
        self.assertIn("pub fn (p &PgVectorPool) upsert_batch(", rag_src)

        work = Path(tempfile.mkdtemp(prefix="xu_v124_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v124_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_7_new_mtls_tlspools_pbkdf2_pgvectorpool_and_sub800_splits(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v124_inproc_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)
        bundle_path = work / "mtls_bundle.json"
        bundle_path.write_text(
            json.dumps({
                "ca": ca_crt.read_text(encoding="utf-8"),
                "sc": srv_crt.read_text(encoding="utf-8"),
                "sk": srv_key.read_text(encoding="utf-8"),
                "cc": cli_crt.read_text(encoding="utf-8"),
                "ck": cli_key.read_text(encoding="utf-8"),
            }),
            encoding="utf-8",
        )

        fixture_src = (ROOT / "tests" / "v124_inproc_suite.xu").read_text(encoding="utf-8")
        try:
            exe = _build_xu(work, "v124_inproc_suite", fixture_src)
            res = subprocess.run(
                [str(exe)],
                cwd=work,
                capture_output=True,
                text=True,
                env=_xu_env(work),
                timeout=45,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V124_INPROC_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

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


class V125MongoScramPlainPoolsReadmesSub700Tests(unittest.TestCase):
    def test_all_54_packages_sub700_lines_54_readmes_zero_handrolled_pbkdf2_and_zero_warnings(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 25, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)

        missing_readmes = []
        over_700 = []
        legacy_json = []
        for pkg in packages:
            readme_path = pkg / "README.md"
            if not readme_path.is_file() or not readme_path.read_text(encoding="utf-8").lstrip().startswith("# "):
                missing_readmes.append(pkg.name)
            for xu_file in sorted(pkg.glob("*.xu")):
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 700:
                    over_700.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
                if "json.parse(" in text or "json.Doc" in text:
                    legacy_json.append(str(xu_file.relative_to(ROOT)))

        self.assertEqual(missing_readmes, [], f"Sub-packages missing README.md: {missing_readmes}")
        self.assertEqual(over_700, [], f"Files exceeding strict <700-line budget: {over_700}")
        self.assertEqual(legacy_json, [], f"Files still using legacy json.parse/json.Doc: {legacy_json}")

        # Verify ALL SCRAM-SHA-256 packages (postgres + mongodb) use stdlib #crypto/pbkdf2
        for auth_rel in ("postgres/auth.xu", "postgres/tlsauth.xu", "mongodb/auth.xu"):
            auth_src = (ROOT / auth_rel).read_text(encoding="utf-8")
            self.assertIn("#crypto/pbkdf2", auth_src, f"{auth_rel} missing #crypto/pbkdf2")
            self.assertIn("pbkdf2.key_sha256(", auth_src, f"{auth_rel} missing pbkdf2.key_sha256")
            self.assertNotIn("while i < rounds", auth_src, f"{auth_rel} still contains hand-rolled PBKDF2 loop")

        # Verify mongodb mTLS SCRAM-SHA-256 APIs
        mongo_auth = (ROOT / "mongodb" / "auth.xu").read_text(encoding="utf-8")
        mongo_tls_pool = (ROOT / "mongodb" / "tls_pool.xu").read_text(encoding="utf-8")
        self.assertIn("pub fn (c $&TlsClient) authenticate_scram_sha256(", mongo_auth)
        self.assertIn("pub fn new_tls_pool_auth(", mongo_tls_pool)

        # Verify grpc PlainPool & Pool plaintext multi-stream wiring + zookeeper Session Pool
        grpc_plain_pool = (ROOT / "grpc" / "plain_pool.xu").read_text(encoding="utf-8")
        grpc_pool = (ROOT / "grpc" / "pool.xu").read_text(encoding="utf-8")
        zk_pool = (ROOT / "zookeeper" / "pool.xu").read_text(encoding="utf-8")
        self.assertIn("pub struct PlainPool", grpc_plain_pool)
        self.assertIn("pub plain_pool PlainPool", grpc_pool)
        self.assertIn("<< p.plain_pool.call_unary(", grpc_pool)
        self.assertIn("idle_sessions chan Session", zk_pool)
        self.assertIn("pub fn (p &Pool) get_session()", zk_pool)

        work = Path(tempfile.mkdtemp(prefix="xu_v125_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v125_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_mongo_mtls_scram_plain_grpc_and_zk_pools_and_sub700_splits(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v125_inproc_"))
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

        fixture_src = (ROOT / "tests" / "v125_inproc_suite.xu").read_text(encoding="utf-8")
        try:
            exe = _build_xu(work, "v125_inproc_suite", fixture_src)
            res = subprocess.run(
                [str(exe)],
                cwd=work,
                capture_output=True,
                text=True,
                env=_xu_env(work),
                timeout=45,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V125_INPROC_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

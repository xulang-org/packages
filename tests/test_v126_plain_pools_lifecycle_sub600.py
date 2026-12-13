import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _xu_env  # noqa: E402


class V126PlainPoolsLifecycleSub600Tests(unittest.TestCase):
    def test_all_54_packages_sub600_lines_12_lockfree_plain_and_tls_pools_and_zero_warnings(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 26, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)

        missing_readmes = []
        stale_readme_notes = []
        over_600 = []
        legacy_json = []
        for pkg in packages:
            readme_path = pkg / "README.md"
            if not readme_path.is_file():
                missing_readmes.append(pkg.name)
            else:
                rtxt = readme_path.read_text(encoding="utf-8")
                if not rtxt.lstrip().startswith("# "):
                    missing_readmes.append(pkg.name)
                if "尚待修复" in rtxt or "审计待办" in rtxt or "仍不提供压缩或 streaming RPC" in rtxt:
                    stale_readme_notes.append(pkg.name)
            for xu_file in sorted(pkg.glob("*.xu")):
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 600:
                    over_600.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
                if "json.parse(" in text or "json.Doc" in text:
                    legacy_json.append(str(xu_file.relative_to(ROOT)))

        self.assertEqual(missing_readmes, [], f"Sub-packages missing README.md: {missing_readmes}")
        self.assertEqual(stale_readme_notes, [], f"Sub-packages with stale v1.0 README notes: {stale_readme_notes}")
        self.assertEqual(over_600, [], f"Files exceeding strict <600-line budget: {over_600}")
        self.assertEqual(legacy_json, [], f"Files still using legacy json.parse/json.Doc: {legacy_json}")

        # Verify all 12 binary/TCP middleware packages have lock-free meta-managed plaintext pools + dup + idle_count + seed_fd
        for bpkg in (
            "redis", "mongodb", "cassandra", "memcached",
            "kafka", "nats", "rabbitmq", "mqtt", "smtp", "dns",
            "grpc", "zookeeper",
        ):
            combined = "\n".join(
                f.read_text(encoding="utf-8") for f in sorted((ROOT / bpkg).glob("*pool*.xu"))
            )
            self.assertIn("seed_fd(fd int)", combined, f"{bpkg} plaintext pool missing seed_fd")
            self.assertIn("idle_count() int", combined, f"{bpkg} pool missing idle_count")
            self.assertIn("dup()", combined, f"{bpkg} pool missing dup")

        # Verify new plaintext auth pool constructors on kafka and mqtt
        self.assertIn("pub fn new_pool_sasl_plain(", (ROOT / "kafka" / "pool.xu").read_text(encoding="utf-8"))
        self.assertIn("pub fn new_pool_auth(", (ROOT / "mqtt" / "pool.xu").read_text(encoding="utf-8"))

        work = Path(tempfile.mkdtemp(prefix="xu_v126_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v126_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_10_upgraded_plain_pools_lifecycle_and_16_sub600_splits(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v126_inproc_"))
        try:
            for name, marker in (("v126_inproc_a", "V126_PART_A_OK"), ("v126_inproc_b", "V126_PART_B_OK")):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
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

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _build_xu, _gen_mtls_certs, _xu_env  # noqa: E402


class V122ArenaMtlsSub1000Tests(unittest.TestCase):
    def test_all_54_packages_strictly_under_1000_lines_and_compile_zero_warnings(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 22, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        offenders = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 1000:
                    offenders.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(offenders, [], f"Files exceeding strict <1000-line budget: {offenders}")

        for bpkg in (
            "redis", "kafka", "mongodb", "mqtt", "nats",
            "rabbitmq", "smtp", "cassandra", "memcached", "zookeeper",
        ):
            tls_src = (ROOT / bpkg / "tls.xu").read_text(encoding="utf-8")
            self.assertIn("pub fn tls_connect_pem(", tls_src, f"{bpkg}/tls.xu missing tls_connect_pem")

        work = Path(tempfile.mkdtemp(prefix="xu_v122_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v122_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_arena_json_mtls_redis_tlspool_wspool_and_split_modules(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v122_inproc_"))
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

        st_path = work / "tiny.safetensors"
        st_hdr = json.dumps({
            "weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}
        }).encode("utf-8")
        st_data = struct.pack("<4f", 1.25, -2.5, 3.75, 0.5)
        st_path.write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + st_data)

        fixture_src = (ROOT / "tests" / "v122_inproc_suite.xu").read_text(encoding="utf-8")
        try:
            exe = _build_xu(work, "v122_inproc_suite", fixture_src)
            res = subprocess.run(
                [str(exe)],
                cwd=work,
                capture_output=True,
                text=True,
                env=_xu_env(work),
                timeout=45,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V122_INPROC_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

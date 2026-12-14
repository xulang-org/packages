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


class V128ConcurrencyEdgeSub500Tests(unittest.TestCase):
    def test_v128_manifest_strict_sub500_all308_files_and_lock_outside_io_contracts(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 28, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 55)

        over_500 = []
        xu_count = 0
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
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

        self.assertGreaterEqual(xu_count, 308)
        self.assertEqual(over_500, [], f"Files reaching or exceeding 500-line ceiling: {over_500}")

        # Verify 100% is_closed() parity across transport, websocket, postgres, mysql, grpc, zookeeper & all 10 binary middleware pools
        required_is_closed = [
            ("transport/pool.xu", "pub fn (p &ConnPool) is_closed() bool"),
            ("websocket/pool.xu", "pub fn (p &WsPool) is_closed() bool"),
            ("postgres/pool.xu", "pub fn (p &WirePool) is_closed() bool"),
            ("mysql/pool.xu", "pub fn (p &WirePool) is_closed() bool"),
            ("grpc/plain_pool.xu", "pub fn (p &PlainPool) is_closed() bool"),
            ("grpc/pool.xu", "pub fn (p &TlsPool) is_closed() bool"),
            ("grpc/pool.xu", "pub fn (p &Pool) is_closed() bool"),
            ("zookeeper/pool.xu", "pub fn (p &Pool) is_closed() bool"),
            ("zookeeper/tls_pool.xu", "pub fn (p &TlsPool) is_closed() bool"),
        ]
        for mw in ("redis", "kafka", "nats", "mongodb", "cassandra", "memcached", "rabbitmq", "mqtt"):
            required_is_closed.append((f"{mw}/pool.xu", "pub fn (p &Pool) is_closed() bool"))
            required_is_closed.append((f"{mw}/tls_pool.xu", "pub fn (p &TlsPool) is_closed() bool"))
        required_is_closed.extend([
            ("smtp/pool.xu", "pub fn (p &SmtpPool) is_closed() bool"),
            ("smtp/tls_pool.xu", "pub fn (p &TlsPool) is_closed() bool"),
            ("dns/pool.xu", "pub fn (p &DnsPool) is_closed() bool"),
            ("dns/tls_pool.xu", "pub fn (p &TlsPool) is_closed() bool"),
        ])

        for rel_path, sig in required_is_closed:
            src = (ROOT / rel_path).read_text(encoding="utf-8")
            self.assertIn(sig, src, f"{rel_path} missing {sig}")

            # Audit every <-p.meta critical section in pool files: zero socket/TLS close or protocol quit syscalls inside <-p.meta .. p.meta <- m
            pos = 0
            while True:
                idx = src.find("<-p.meta", pos)
                if idx < 0:
                    break
                end_idx = src.find("p.meta <- m", idx)
                self.assertGreater(end_idx, idx, f"{rel_path} has unmatched <-p.meta at offset {idx}")
                crit = src[idx:end_idx]
                for forbidden in (
                    "safe_close(",
                    "close_fd(",
                    "close_conn_quiet(",
                    "quiet_close_",
                    "quiet_quit_",
                    "pg_terminate_and_close(",
                    "mysql_quit_and_close(",
                    "net.conn_close(",
                    ".disconnect()",
                ):
                    self.assertNotIn(
                        forbidden,
                        crit,
                        f"{rel_path} executes {forbidden} while holding <-p.meta lock:\n{crit}",
                    )
                pos = end_idx + len("p.meta <- m")

        # Joint 54-package zero-warning compilation check
        work = Path(tempfile.mkdtemp(prefix="xu_v128_all54_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v128_all54_check", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_concurrent_oversubscribed_checkout_inflight_close_and_split_modules(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v128_inproc_"))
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
                ("v128_concurrency_a", "V128_PART_A_OK"),
                ("v128_concurrency_b", "V128_PART_B_OK"),
            ):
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

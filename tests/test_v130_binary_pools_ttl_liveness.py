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

BINARY_PKGS = (
    "redis",
    "mongodb",
    "cassandra",
    "memcached",
    "kafka",
    "nats",
    "rabbitmq",
    "mqtt",
    "smtp",
    "dns",
    "grpc",
    "zookeeper",
)


class V130BinaryPoolsTtlLivenessTests(unittest.TestCase):
    def test_v130_manifest_all25_pool_ttl_liveness_contracts_readmes_and_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 30, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        # Verify RabbitMQ ping() no longer mutates broker state via xu_ping_queue
        for rmq_xu in sorted((ROOT / "rabbitmq").glob("*.xu")):
            self.assertNotIn("xu_ping_queue", rmq_xu.read_text(encoding="utf-8"))

        # Verify all 25 binary & messaging pool types expose idle TTL + ping_on_borrow + ping + is_closed
        pool_specs = [
            ("redis/pool.xu", "Pool", "string"),
            ("redis/tls_pool.xu", "TlsPool", "string"),
            ("mongodb/pool.xu", "Pool", "bool"),
            ("mongodb/tls_pool.xu", "TlsPool", "bool"),
            ("cassandra/pool.xu", "Pool", "bool"),
            ("cassandra/tls_pool.xu", "TlsPool", "bool"),
            ("memcached/pool.xu", "Pool", "bool"),
            ("memcached/tls_pool.xu", "TlsPool", "bool"),
            ("kafka/pool.xu", "Pool", "bool"),
            ("kafka/tls_pool.xu", "TlsPool", "bool"),
            ("nats/pool.xu", "Pool", "bool"),
            ("nats/tls_pool.xu", "TlsPool", "bool"),
            ("rabbitmq/pool.xu", "Pool", "bool"),
            ("rabbitmq/tls_pool.xu", "TlsPool", "bool"),
            ("mqtt/pool.xu", "Pool", "bool"),
            ("mqtt/tls_pool.xu", "TlsPool", "bool"),
            ("smtp/pool.xu", "SmtpPool", "bool"),
            ("smtp/tls_pool.xu", "TlsPool", "bool"),
            ("dns/pool.xu", "DnsPool", "bool"),
            ("dns/tls_pool.xu", "TlsPool", "bool"),
            ("grpc/plain_pool.xu", "PlainPool", "bool"),
            ("grpc/pool.xu", "TlsPool", "bool"),
            ("zookeeper/pool.xu", "Pool", "bool"),
            ("zookeeper/tls_pool.xu", "TlsPool", "bool"),
        ]
        for rel_path, type_name, ping_ret in pool_specs:
            src = (ROOT / rel_path).read_text(encoding="utf-8")
            for sig in (
                f"pub fn (p &{type_name}) set_idle_ttl_ns(ttl_ns int)",
                f"pub fn (p &{type_name}) idle_ttl_ns() int",
                f"pub fn (p &{type_name}) evict_expired() int",
                f"pub fn (p &{type_name}) set_ping_on_borrow(enable bool)",
                f"pub fn (p &{type_name}) ping_on_borrow() bool",
                f"pub fn (p &{type_name}) ping() {ping_ret}",
                f"pub fn (p &{type_name}) is_closed() bool",
                "idle_since: p.idle_since",
            ):
                self.assertIn(sig, src, f"{rel_path} ({type_name}) missing {sig}")

        # 25th pool type: grpc.Pool dual-mode facade (split across grpc/pool.xu + grpc/pool_dual.xu)
        grpc_dual = (ROOT / "grpc/pool.xu").read_text(encoding="utf-8") + "\n" + (
            ROOT / "grpc/pool_dual.xu"
        ).read_text(encoding="utf-8")
        for sig in (
            "pub fn (p &Pool) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (p &Pool) idle_ttl_ns() int",
            "pub fn (p &Pool) evict_expired() int",
            "pub fn (p &Pool) set_ping_on_borrow(enable bool)",
            "pub fn (p &Pool) ping_on_borrow() bool",
            "pub fn (p &Pool) ping() bool",
            "pub fn (p &Pool) is_closed() bool",
        ):
            self.assertIn(sig, grpc_dual, f"grpc.Pool missing {sig}")

        # Verify all 12 sub-package READMEs document evict_expired and set_ping_on_borrow
        for pkg in BINARY_PKGS:
            readme = (ROOT / pkg / "README.md").read_text(encoding="utf-8")
            self.assertIn("evict_expired", readme, f"{pkg}/README.md missing evict_expired")
            self.assertIn("set_ping_on_borrow", readme, f"{pkg}/README.md missing set_ping_on_borrow")

        # Verify 100% of .xu files across all 54 packages remain strictly < 500 lines
        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [])

    def test_inproc_all12_binary_protocols_dual_mode_ttl_eviction_and_ping_on_borrow_failover(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v130_inproc_"))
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
                ("v130_binary_pools_a", "V130_PART_A_OK"),
                ("v130_binary_pools_b", "V130_PART_B_OK"),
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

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

UPDATED_READMES = (
    "oauth2",
    "graphql",
    "qdrant",
    "rag",
    "agent",
)


class V132AgentRagOauth2GraphqlLivenessTests(unittest.TestCase):
    def test_v132_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 32, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        # 1. Verify oauth2 Config & TokenSource expose TTL, borrow-probe, timeout/retry, SNI & post-close guard
        oa_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "oauth2").glob("*.xu")))
        for sig in (
            "pub max_retries int",
            "pub tls_server_name string",
            "pub fn (c $&Config) set_timeout_ns(ns int)",
            "pub fn (c $&Config) set_max_retries(n int)",
            "pub fn (c $&Config) set_tls_server_name(name string)",
            "pub fn (c &Config) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (c &Config) evict_expired() int",
            "pub fn (c &Config) set_ping_on_borrow(enable bool)",
            "pub fn (c &Config) ping_on_borrow() bool",
            "pub fn (c &Config) seed_conn(conn transport.Conn) int",
            "pub fn (c &Config) probe_http() bool",
            "pub fn (ts &TokenSource) is_closed() bool",
            "pub fn (ts &TokenSource) close() int",
            "pub fn (ts &TokenSource) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (ts &TokenSource) evict_expired() int",
            "pub fn (ts &TokenSource) set_ping_on_borrow(enable bool)",
            "pub fn (ts &TokenSource) set_timeout_ns(ns int)",
            "pub fn (ts &TokenSource) set_max_retries(n int)",
        ):
            self.assertIn(sig, oa_src, f"oauth2 missing {sig}")

        # 2. Verify graphql Client & Subscription expose TTL, borrow-probe, retry, and subscribe_on_pool
        gql_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "graphql").glob("*.xu")))
        for sig in (
            "pub max_retries int",
            "pub fn (c $&Client) set_max_retries(n int)",
            "pub fn (c $&Client) set_tls_server_name(name string)",
            "pub fn (c &Client) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (c &Client) evict_expired() int",
            "pub fn (c &Client) set_ping_on_borrow(enable bool)",
            "pub fn (c &Client) ping_on_borrow() bool",
            "pub fn (c &Client) seed_conn(conn transport.Conn) int",
            "pub fn (c &Client) probe_http() bool",
            "pub fn (c &Client) subscribe(",
            "pub fn subscribe_with_options(",
            "pub fn subscribe_on_pool(pool &ws.WsPool,",
            "pub fn (s $&Subscription) set_timeout_ns(ns int)",
            "pub fn (s &Subscription) timeout_ns() int",
            "pub fn (s $&Subscription) ping() bool",
        ):
            self.assertIn(sig, gql_src, f"graphql missing {sig}")

        # 3. Verify qdrant & rag (QdrantVectorStore & PgVectorPool) expose dual-mode borrow-probe, TTL, and retry
        qd_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "qdrant").glob("*.xu")))
        for sig in (
            "pub fn (c $&Client) set_timeout_ns(ns int)",
            "pub fn (c $&Client) set_max_retries(n int)",
            "pub fn (p &Pool) set_ping_on_borrow(enable bool)",
            "pub fn (p &Pool) ping_on_borrow() bool",
            "pub fn (p &Pool) set_timeout_ns(ns int)",
            "pub fn (p &Pool) set_max_retries(n int)",
            "pub fn (p &Pool) probe_http() bool",
        ):
            self.assertIn(sig, qd_src, f"qdrant missing {sig}")

        rag_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "rag").glob("*.xu")))
        for sig in (
            "pub fn open_pgvector_pool_with_ttl(",
            "pub fn (p &PgVectorPool) dup() PgVectorPool",
            "pub fn (p &PgVectorPool) is_closed() bool",
            "pub fn (p &PgVectorPool) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (p &PgVectorPool) evict_expired() int",
            "pub fn (p &PgVectorPool) set_ping_on_borrow(enable bool)",
            "pub fn (p &PgVectorPool) ping_on_borrow() bool",
            "pub fn open_qdrant_store_pool(",
            "pub fn (s &QdrantVectorStore) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (s &QdrantVectorStore) evict_expired() int",
            "pub fn (s &QdrantVectorStore) set_ping_on_borrow(enable bool)",
            "pub fn (s &QdrantVectorStore) is_closed() bool",
        ):
            self.assertIn(sig, rag_src, f"rag missing {sig}")

        # 4. Verify agent 4 executors, AgentSwarm, and A2A/OTLP pooled helpers
        ag_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "agent").glob("*.xu")))
        for typ in ("Agent", "ResponsesAgent", "AnthropicAgent", "GeminiAgent"):
            for sig in (
                f"pub fn (a $&{typ}) set_timeout_ns(ns int)",
                f"pub fn (a $&{typ}) set_max_retries(n int)",
                f"pub fn (a &{typ}) set_idle_ttl_ns(ttl_ns int)",
                f"pub fn (a &{typ}) evict_expired() int",
                f"pub fn (a &{typ}) set_ping_on_borrow(enable bool)",
                f"pub fn (a &{typ}) close() int",
            ):
                self.assertIn(sig, ag_src, f"agent ({typ}) missing {sig}")
        for sig in (
            "pub fn (s $&AgentSwarm) set_idle_ttl_ns(ttl_ns int)",
            "pub fn (s &AgentSwarm) evict_expired() int",
            "pub fn (s $&AgentSwarm) set_ping_on_borrow(enable bool)",
            "pub fn (s $&AgentSwarm) set_timeout_ns(ns int)",
            "pub fn (s $&AgentSwarm) set_max_retries(n int)",
            "pub fn (s &AgentSwarm) is_closed() bool",
            "pub fn (s $&AgentSwarm) close() int",
            "pub fn discover_a2a_skills_with_client(cli &a2a.Client) string",
            "pub fn delegate_to_a2a_with_client(cli &a2a.Client,",
            "pub fn export_traces_with_exporter(exp &otel.OtlpExporter,",
        ):
            self.assertIn(sig, ag_src, f"agent missing {sig}")

        # 5. Verify sub-package READMEs document set_ping_on_borrow and evict_expired
        for pkg in UPDATED_READMES:
            readme = (ROOT / pkg / "README.md").read_text(encoding="utf-8")
            self.assertIn("set_ping_on_borrow", readme, f"{pkg}/README.md missing set_ping_on_borrow")
            self.assertIn("evict_expired", readme, f"{pkg}/README.md missing evict_expired")

        # 6. Verify 100% of .xu files across all 54 packages AND tests/v132_*.xu remain strictly < 500 lines
        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v132_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [])

    def test_inproc_agent_rag_oauth2_and_graphql_liveness_ttl_and_retry(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v132_inproc_"))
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
                ("v132_agent_rag_oauth2_gql_a", "V132_PART_A_OK"),
                ("v132_agent_rag_oauth2_gql_b", "V132_PART_B_OK"),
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

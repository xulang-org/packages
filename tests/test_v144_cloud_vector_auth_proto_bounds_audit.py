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


TARGET_PKGS_V144 = (
    ("s3", (
        "pub const MAX_OBJECT_KEY_BYTES = 1024",
        "pub const MAX_UPLOAD_OBJECT_BYTES = 67108864",
        "pub const MAX_DELETE_BATCH_KEYS = 1000",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
        "fn validate_s3_object_key(",
    )),
    ("etcd", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("consul", (
        "pub const MAX_KV_VALUE_BYTES = 16777216",
        "pub const MAX_KV_KEY_BYTES = 1024",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
        "fn validate_consul_kv_key(",
    )),
    ("nacos", (
        "pub const MAX_CONFIG_BYTES = 16777216",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
        "fn validate_nacos_ident(",
    )),
    ("clickhouse", (
        "pub const MAX_QUERY_BODY_BYTES = 67108864",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
        "fn validate_ch_table_ident(",
    )),
    ("influxdb", (
        "pub const MAX_WRITE_BODY_BYTES = 67108864",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("prometheus", (
        "pub const MAX_PUSH_BODY_BYTES = 16777216",
        "pub fn (p &Pusher) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("milvus", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub const MAX_VECTOR_DIM = 65536",
        "pub const MAX_BATCH_ENTITIES = 10000",
        "pub fn (c &MilvusClient) is_closed() bool",
        "pub fn (p &MilvusPool) is_closed() bool",
    )),
    ("chroma", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("qdrant", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub const MAX_VECTOR_DIM = 65536",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (c &Client) clone_client() Client",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("elasticsearch", (
        "pub const MAX_REQUEST_BODY_BYTES = 67108864",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("meilisearch", (
        "pub const MAX_REQUEST_BODY_BYTES = 67108864",
        "pub fn (c &MeiliClient) is_closed() bool",
        "pub fn (p &MeiliPool) is_closed() bool",
    )),
    ("neo4j", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub fn (c &Neo4jClient) is_closed() bool",
        "pub fn (p &Pool) is_closed() bool",
    )),
    ("oauth2", (
        "pub const MAX_OAUTH_BODY_BYTES = 4194304",
        "pub const MAX_DEVICE_POLL_ATTEMPTS = 1024",
        "pub fn (c &Config) is_closed() bool",
        "pub fn (ts &TokenSource) is_closed() bool",
        "pub fn is_valid_pkce_verifier(",
    )),
    ("graphql", (
        "pub const MAX_GRAPHQL_QUERY_BYTES = 4194304",
        "pub const MAX_GRAPHQL_BATCH_SIZE = 256",
        "pub fn new_local_client(",
        "pub fn (c &Client) is_local() bool",
        "pub fn (c &Client) is_closed() bool",
    )),
    ("mcp", (
        "pub const MAX_MCP_RPC_BYTES = 10485760",
        "pub fn new_local_client(",
        "pub fn new_inproc_client(",
        "pub fn (c &Client) is_local() bool",
        "pub fn (c &Client) is_closed() bool",
    )),
    ("a2a", (
        "pub const MAX_A2A_RPC_BYTES = 10485760",
        "pub fn new_local_client(",
        "pub fn new_inproc_client(",
        "pub fn (c &Client) is_local() bool",
        "pub fn (c &Client) is_closed() bool",
        "pub fn (s &Server) agent_card_json() string",
    )),
)


class V144CloudVectorAuthProtoBoundsAuditTests(unittest.TestCase):
    def test_v144_manifest_contracts_readmes_all22_http_clients_zero_warnings_and_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 44, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.44.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V144:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 200, f"{pkg_name}/README.md too short")

        # Verify 100% of all 22 PoolCache-backed HTTP/HTTPS client packages expose is_closed()
        all_22_http_clients = (
            "openai", "anthropic", "gemini", "cohere", "otel",
            "s3", "etcd", "consul", "nacos",
            "milvus", "chroma", "qdrant", "elasticsearch", "meilisearch", "neo4j",
            "clickhouse", "influxdb", "prometheus",
            "oauth2", "graphql", "mcp", "a2a",
        )
        for pkg_name in all_22_http_clients:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            self.assertIn("is_closed() bool", src, f"{pkg_name} missing is_closed() bool")

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 55)
        over_500 = []
        xu_total = 0
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                xu_total += 1
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v144_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 385)

        work = Path(tempfile.mkdtemp(prefix="xu_v144_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            proj = work / "v144_all55_zero_warn"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "xu.xun").write_text(
                f'module: v144_all55_zero_warn\nversion: !ver 0.1.0\nxu: !ver 0.18.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
                encoding="utf-8",
            )
            (proj / "main.xu").write_text(
                f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n",
                encoding="utf-8",
            )
            env = _xu_env(work)
            xu_bin = Path(env.get("XU", str((ROOT.parent / "xu" / "bin" / "xu").resolve())))
            cres = subprocess.run(
                [str(xu_bin), "build", str(proj / "main.xu"), "-o", str(work / "all55_zero_warn_bin")],
                cwd=proj,
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(cres.returncode, 0, f"55-pkg build failed:\n{cres.stdout}\n{cres.stderr}")
            self.assertNotIn("warning:", cres.stderr.lower(), f"Compiler warnings emitted:\n{cres.stderr}")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_v144_cloud_vector_analytics_auth_and_local_proto_bounds(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v144_run_"))
        try:
            env = _xu_env(work)
            for name, marker in (
                ("v144_cloud_proto_bounds_a", "V144_PART_A_OK"),
                ("v144_cloud_proto_bounds_b", "V144_PART_B_OK"),
            ):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, f"{name} failed:\n{res.stdout}\n{res.stderr}")
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

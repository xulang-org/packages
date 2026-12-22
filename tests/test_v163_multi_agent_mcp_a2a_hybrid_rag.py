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
from test_v161_cross_proto_lz4_pool_fault_injection import EXPECTED_LZ4_PACKAGES_45  # noqa: E402


TARGET_PKGS_V163 = (
    ("agent", (
        "fn swarm_member_guard_input(",
        "agent swarm: max turns exceeded",
        "fn run_mcp_local_async(",
        "pub const MAX_WORKFLOW_AGENTS = 64",
    )),
    ("prompt", (
        "pub const MAX_REQUIRED_KEYS = 256",
        "pub const MAX_PROMPT_BATCH_ITEMS = 256",
        "pub const MAX_PROMPT_BATCH_WORKERS = 32",
        "pub fn (e &Executor) extract_batch_json_lz4(",
    )),
    ("guardrails", (
        "fn sanitize_safety_category(",
        "pub const MAX_GUARD_WORKERS = 32",
        "pub fn (g &SafetyGuard) run_red_team_concurrent_lz4(",
    )),
    ("eval", (
        "pub const MAX_RAGAS_CONTEXTS = 256",
        "pub const MAX_EVAL_BATCH_WORKERS = 32",
        "pub fn (j &Judge) evaluate_rag_batch_lz4(",
    )),
    ("mcp", (
        "fn encode_rpc_request_checked(",
        "pub const MAX_MCP_STREAM_EVENTS = 4096",
        "pub fn (c $&Client) rpc_call_stream_lz4(",
        "pub fn (c $&Client) call_tool_stream_lz4(",
    )),
    ("a2a", (
        "fn validate_a2a_extra_headers(",
        "pub fn (c &Client) send_task_stream_compressed(",
        "pub fn (c &Client) send_task_stream_lz4(",
        "pub fn (c &Client) send_task_stream_chan_lz4(",
    )),
    ("rag", (
        "pub const MAX_RRF_SOURCES = 32",
        "pub fn fuse_search_hits_rrf(",
        "pub fn fuse_weighted_hits(",
        "pub fn (s $&QdrantVectorStore) upsert_chunk_lz4(",
        "pub fn (s $&QdrantVectorStore) upsert_batch_lz4(",
    )),
    ("postgres", (
        "pub const MAX_PGVECTOR_SEARCH_LIMIT = 65536",
        "pub const MAX_PGVECTOR_HNSW_M = 128",
        "pub fn pgvector_create_hnsw_index_sql(",
        "float32-overflowing",
    )),
    ("qdrant", (
        "pub const MAX_QDRANT_BATCH_POINTS = 4096",
        "pub const MAX_QDRANT_SEARCH_LIMIT = 16384",
        "overflows float32",
    )),
)


def _package_warnings(output: str, proj: Path) -> list:
    bad = []
    root_s = str(ROOT)
    proj_s = str(proj)
    for ln in output.splitlines():
        if "warning:" in ln.lower():
            if root_s in ln or proj_s in ln or "/src/runtime/" not in ln:
                bad.append(ln)
    return bad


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
    combined = res.stdout + res.stderr
    pkg_warns = _package_warnings(combined, proj)
    if res.returncode != 0 or pkg_warns:
        raise AssertionError(f"build failed or emitted package warnings:\n{combined}")
    return exe


class V163MultiAgentMcpA2aHybridRagTests(unittest.TestCase):
    def test_v163_manifest_multi_agent_mcp_a2a_hybrid_rag_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 63, 0))
        xm = re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(xm)
        self.assertGreaterEqual(tuple(int(x) for x in xm.groups()), (0, 18, 2))
        self.assertIn("xu: !ver 0.18.2", manifest)

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.63.0", root_readme)
        self.assertIn("xu: !ver 0.18.2", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V163:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.63.0", readme, f"{pkg_name}/README.md missing v1.63.0 section")

        pkg_dirs = sorted(
            d for d in ROOT.iterdir()
            if d.is_dir() and (d / "mod.xu").is_file()
        )
        self.assertGreaterEqual(len(pkg_dirs), 55)

        total_xu_files = 0
        lz4_enabled = []
        for pkg in pkg_dirs:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            has_lz4 = False
            for xu_file in sorted(pkg.glob("*.xu")):
                total_xu_files += 1
                txt = xu_file.read_text(encoding="utf-8")
                if "lz4" in txt:
                    has_lz4 = True
                n_lines = len(txt.splitlines())
                self.assertLess(n_lines, 500, f"{pkg.name}/{xu_file.name} has {n_lines} lines (>= 500)")
                self.assertNotIn("json.parse(", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.parse(")
                self.assertNotIn("json.Doc", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.Doc")
                self.assertNotIn(
                    'Accept-Encoding: gzip, zstd\\r\\n"',
                    txt,
                    f"{pkg.name}/{xu_file.name} still has legacy Accept-Encoding without lz4",
                )
            if has_lz4:
                lz4_enabled.append(pkg.name)

        self.assertEqual(tuple(lz4_enabled), EXPECTED_LZ4_PACKAGES_45)
        self.assertGreaterEqual(total_xu_files, 468)
        self.assertIn(str(total_xu_files), root_readme)

        fixtures = (
            ("v163_multi_agent_prompt_guard_eval_a", "PASS v163_multi_agent_prompt_guard_eval_a"),
            ("v163_mcp_a2a_lz4_sse_stream_b", "PASS v163_mcp_a2a_lz4_sse_stream_b"),
            ("v163_hybrid_rag_pgvector_qdrant_c", "PASS v163_hybrid_rag_pgvector_qdrant_c"),
            ("v163_e2e_agent_mcp_a2a_rag_eval_d", "PASS v163_e2e_agent_mcp_a2a_rag_eval_d"),
        )
        for name, _ in fixtures:
            tf = ROOT / "tests" / f"{name}.xu"
            self.assertTrue(tf.is_file(), f"missing {tf.name}")
            self.assertLess(
                len(tf.read_text(encoding="utf-8").splitlines()),
                500,
                f"{tf.name} >= 500 lines",
            )

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"

        with tempfile.TemporaryDirectory(prefix="xu_v163_suite_") as td:
            base = Path(td)
            ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(base)
            bundle_json = json.dumps({
                "ca": ca_crt.read_text(encoding="utf-8"),
                "sc": srv_crt.read_text(encoding="utf-8"),
                "sk": srv_key.read_text(encoding="utf-8"),
                "cc": cli_crt.read_text(encoding="utf-8"),
                "ck": cli_key.read_text(encoding="utf-8"),
            })
            jobs = [("v163_all55_zero_warn", all55_src, None)]
            for name, expected in fixtures:
                code = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                jobs.append((name, code, expected))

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

            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(build_and_maybe_run, jobs))


if __name__ == "__main__":
    unittest.main()

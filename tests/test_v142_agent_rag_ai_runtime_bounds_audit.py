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


TARGET_PKGS_V142 = (
    ("prompt", (
        "pub const MAX_EXTRACT_INPUT_BYTES = 4194304",
        "pub const MAX_JSON_SCAN_CANDIDATES = 512",
        "pub const MAX_REGISTRY_JSON_BYTES = 16777216",
        "pub const MAX_PARSE_RETRIES = 16",
        "pub fn extract_structured_local(",
        "pub fn new_local_executor(",
        "pub fn (r &PromptRegistry) is_closed() bool",
        "pub fn (r &PromptRegistry) close() int",
    )),
    ("guardrails", (
        "pub const MAX_GUARDRAIL_TEXT_BYTES = 4194304",
        "pub const MAX_REDTEAM_CASES = 16384",
        "pub fn check_safety_local(",
        "pub fn check_input_strict_local(",
        "pub fn check_output_strict_local(",
        "pub fn new_local_guard(",
    )),
    ("eval", (
        "pub const MAX_EVAL_TEXT_BYTES = 4194304",
        "pub const MAX_EVAL_TOKENS = 32768",
        "pub const MAX_ROUGE_L_TOKENS = 4096",
        "pub const MAX_ECE_BINS = 1024",
        "pub const MAX_SCHEMA_ERRORS = 256",
        "pub const MAX_DATASET_BYTES = 67108864",
        "pub const MAX_EVAL_CASES = 100000",
        "pub fn judge_local(",
        "pub fn compare_local(",
        "pub fn compare_local_debiased(",
        "pub fn evaluate_rag_judge_local(",
        "pub fn new_local_judge(",
    )),
    ("rag", (
        "pub const MAX_RAG_DIM = 65536",
        "pub const MAX_RAG_TEXT_BYTES = 16777216",
        "pub const MAX_RAG_JSON_BYTES = 67108864",
        "pub const MAX_RAG_CHUNKS = 262144",
        "pub const MAX_GRAPH_TRIPLES = 262144",
        "pub const MAX_GRAPH_HOPS = 16",
        "pub fn (s &MemoryStore) is_closed() bool",
        "pub fn (s $&MemoryStore) close() int",
        "pub fn index_document_local(",
        "pub fn retrieve_local(",
        "pub fn rerank_with_fn(",
        "pub fn expand_queries_local(",
        "pub fn hyde_document_local(",
        "pub fn contextualize_chunks_local(",
        "pub fn extract_triples_local(",
        "pub fn (kg $&KnowledgeGraph) ingest_text_local(",
    )),
    ("agent", (
        "pub const MAX_AGENT_INPUT_BYTES = 4194304",
        "pub const MAX_TOOL_ARGS_BYTES = 1048576",
        "pub const MAX_TOOL_NAME_BYTES = 256",
        "pub const MAX_TOOL_CALLS_PER_TURN = 64",
        "pub const MAX_AGENT_TURNS = 256",
        "pub const MAX_CHECKPOINT_BYTES = 16777216",
        "pub const MAX_CHECKPOINT_MESSAGES = 4096",
        "pub const MAX_GRAPH_STEPS = 4096",
        "pub fn utf8_truncate_prefix(",
        "pub fn utf8_truncate_suffix(",
        "pub fn normalize_tool_arguments_json(",
        "pub fn new_local_agent(",
        "pub fn (a $&Agent) set_local_chat_handler(",
        "pub fn (a &Agent) run_with_local_mcp(",
        "pub fn (s $&Session) send_with_local_mcp(",
        "pub fn discover_local_a2a_skills_prompt(",
        "pub fn delegate_to_local_a2a(",
        "pub fn run_handoff_local(",
        "pub fn (a &Agent) is_closed() bool",
        "pub fn (r &SkillRegistry) is_closed() bool",
        "pub fn (m &AgentMemory) is_closed() bool",
    )),
)


class V142AgentRagAiRuntimeBoundsAuditTests(unittest.TestCase):
    def test_v142_manifest_contracts_readmes_zero_warnings_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 42, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.42.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V142:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 200, f"{pkg_name}/README.md too short")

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
        for tf in sorted((ROOT / "tests").glob("v142_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 384)

        work = Path(tempfile.mkdtemp(prefix="xu_v142_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            _build_xu(work, "v142_all55_zero_warn", f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_inproc_v142_offline_ai_runtime_bounds_and_lifecycle_release(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v142_run_"))
        try:
            env = _xu_env(work)
            for name, marker in (
                ("v142_ai_runtime_bounds_a", "V142_PART_A_OK"),
                ("v142_ai_runtime_bounds_b", "V142_PART_B_OK"),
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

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

HTTP_CLOUD_12 = (
    ("etcd", "Client", "Pool"),
    ("consul", "Client", "Pool"),
    ("nacos", "Client", "Pool"),
    ("milvus", "MilvusClient", "MilvusPool"),
    ("chroma", "Client", "Pool"),
    ("clickhouse", "Client", "Pool"),
    ("influxdb", "Client", "Pool"),
    ("elasticsearch", "Client", "Pool"),
    ("meilisearch", "MeiliClient", "MeiliPool"),
    ("neo4j", "Neo4jClient", "Pool"),
    ("s3", "Client", "Pool"),
    ("prometheus", "Pusher", "Pool"),
)

AI_POOLED_4 = (
    ("eval", "Judge", ("new_openai_judge", "new_anthropic_judge", "new_gemini_judge", "compare_debiased", "evaluate_rag")),
    ("guardrails", "SafetyGuard", ("new_openai_guard", "new_anthropic_guard", "new_gemini_guard", "check_input", "check_output", "run_red_team_strict")),
    ("synth", "Generator", ("new_openai_generator", "new_anthropic_generator", "new_gemini_generator", "generate_sft", "generate_dpo_pair", "distill_dataset", "generate_rlvr")),
    ("prompt", "Executor", ("new_openai_executor", "new_anthropic_executor", "new_gemini_executor", "set_max_parse_retries", "extract_json", "extract_template_json")),
)


class V133EvalGuardSynthPromptHttpPoolsTests(unittest.TestCase):
    def test_v133_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 33, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        # 1. Verify all 12 HTTP & cloud-native packages expose full borrow-liveness, timeout, and retry parity
        for pkg_name, cli_struct, pool_struct in HTTP_CLOUD_12:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for sig in (
                f"pub fn (c $&{cli_struct}) set_timeout_ns(ns int)" if cli_struct != "Pusher" else "pub fn (p $&Pusher) set_timeout_ns(ns int)",
                f"pub fn (c $&{cli_struct}) set_max_retries(n int)" if cli_struct != "Pusher" else "pub fn (p $&Pusher) set_max_retries(n int)",
                f"pub fn (c &{cli_struct}) set_ping_on_borrow(enable bool)" if cli_struct != "Pusher" else "pub fn (p &Pusher) set_ping_on_borrow(enable bool)",
                f"pub fn (c &{cli_struct}) probe_http() bool" if cli_struct != "Pusher" else "pub fn (p &Pusher) probe_http() bool",
                f"pub fn (c &{cli_struct}) seed_conn(conn transport.Conn) int" if cli_struct != "Pusher" else "pub fn (p &Pusher) seed_conn(conn transport.Conn) int",
                f"pub fn (p &{pool_struct}) set_ping_on_borrow(enable bool)",
                f"pub fn (p &{pool_struct}) ping_on_borrow() bool",
                f"pub fn (p &{pool_struct}) set_timeout_ns(ns int)",
                f"pub fn (p &{pool_struct}) timeout_ns() int",
                f"pub fn (p &{pool_struct}) set_max_retries(n int)",
                f"pub fn (p &{pool_struct}) max_retries() int",
                f"pub fn (p &{pool_struct}) probe_http() bool",
                f"pub fn (p &{pool_struct}) ping() bool",
            ):
                self.assertIn(sig, src, f"{pkg_name} missing {sig}")

            pool_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("pool*.xu")))
            self.assertNotIn("net.conn_close(", pool_src, f"{pkg_name}/pool*.xu must not call net.conn_close directly")

            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            for tok in ("set_ping_on_borrow", "set_max_retries", "evict_expired", "is_closed"):
                self.assertIn(tok, readme, f"{pkg_name}/README.md missing {tok}")

        # 2. Verify eval, guardrails, synth, and prompt pooled handles & READMEs
        for pkg_name, handle_name, extra_tokens in AI_POOLED_4:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in (
                f"pub struct {handle_name}",
                "is_closed() bool",
                "close() int",
                "set_idle_ttl_ns(ttl_ns int)",
                "evict_expired() int",
                "set_ping_on_borrow(enable bool)",
                "ping_on_borrow() bool",
                "set_timeout_ns(ns int)",
                "timeout_ns() int",
                "set_max_retries(n int)",
                "max_retries() int",
                "set_tls_pem(",
                "seed_conn(conn transport.Conn) int",
                "probe_http() bool",
                *extra_tokens,
            ):
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            for rtok in (handle_name, "set_ping_on_borrow", "evict_expired", "set_max_retries"):
                self.assertIn(rtok, readme, f"{pkg_name}/README.md missing {rtok}")

        # 3. Strict < 500 line ceiling across all 54 packages AND tests/v133_*.xu
        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v133_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_eval_guardrails_synth_prompt_and_12_http_cloud_pools_liveness_and_retry(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v133_inproc_"))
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
                ("v133_ai_http_liveness_a", "V133_PART_A_OK"),
                ("v133_ai_http_liveness_b", "V133_PART_B_OK"),
            ):
                fixture_src = (ROOT / "tests" / f"{name}.xu").read_text(encoding="utf-8")
                exe = _build_xu(work, name, fixture_src)
                res = subprocess.run(
                    [str(exe)],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=_xu_env(work),
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(marker, res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

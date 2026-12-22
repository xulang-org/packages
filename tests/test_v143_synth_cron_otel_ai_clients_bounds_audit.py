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


TARGET_PKGS_V143 = (
    ("transport", (
        "pub const MAX_URL_SEGMENT_BYTES = 512",
        "pub fn (c &PoolCache) is_closed() bool",
        "pub fn validate_url_path_segment(",
        "pub fn validate_url_query_value(",
        "pub fn sanitize_multipart_token(",
        "pub fn format_finite_json_f64(",
        "pub fn validate_json_object_or_default(",
    )),
    ("openai", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub const MAX_UPLOAD_FILE_BYTES = 67108864",
        "pub fn (c &Client) is_closed() bool",
        "transport.validate_url_path_segment(",
        "transport.sanitize_multipart_token(",
        "transport.format_finite_json_f64(",
    )),
    ("anthropic", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub fn (c &Client) is_closed() bool",
        "transport.format_finite_json_f64(",
        "transport.validate_json_object_or_default(",
    )),
    ("gemini", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub const MAX_BATCH_EMBED_ITEMS = 2048",
        "pub fn (c &Client) is_closed() bool",
        "fn validate_gemini_model_segment(",
        "transport.format_finite_json_f64(",
    )),
    ("cohere", (
        "pub const MAX_REQUEST_BODY_BYTES = 16777216",
        "pub const MAX_EMBED_TEXTS = 2048",
        "pub fn (c &Client) is_closed() bool",
        "transport.format_finite_json_f64(",
        "transport.validate_json_object_or_default(",
    )),
    ("synth", (
        "pub const MAX_SYNTH_TEXT_BYTES = 4194304",
        "pub const MAX_SYNTH_DATASET_BYTES = 67108864",
        "pub const MAX_SYNTH_EXAMPLES = 100000",
        "pub const MAX_RLVR_ATTEMPTS = 64",
        "pub fn new_local_generator(",
        "pub fn generate_sft_local(",
        "pub fn evolve_instruction_local(",
        "pub fn parse_dpo_jsonl(",
        "pub fn parse_rlvr_jsonl(",
    )),
    ("cron", (
        "pub const MAX_CRON_EXPR_BYTES = 1024",
        "pub const MAX_CRON_COMMA_PARTS = 128",
        "pub const MAX_NEXT_N = 4096",
        "pub const DEFAULT_MAX_JOBS = 4096",
        "pub fn (s &Schedule) is_valid() bool",
        "pub fn (sc &Scheduler) set_max_jobs(",
        "pub fn (sc &Scheduler) next_wake_unix() int",
        "pub fn (sc &Scheduler) tick_unix(",
    )),
    ("otel", (
        "pub const MAX_SPAN_ATTRS = 256",
        "pub const MAX_SPAN_EVENTS = 256",
        "pub const MAX_HISTOGRAM_BOUNDS = 256",
        "pub const MAX_LOG_BODY_BYTES = 262144",
        "pub fn new_local_exporter(",
        "pub fn (e &OtlpExporter) is_closed() bool",
        "pub fn (t &Tracer) is_closed() bool",
        "pub fn (m &Meter) is_closed() bool",
        "pub fn (l &Logger) is_closed() bool",
    )),
)


class V143SynthCronOtelAiClientsBoundsAuditTests(unittest.TestCase):
    def test_v143_manifest_contracts_readmes_zero_warnings_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 43, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.43.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V143:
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
        for tf in sorted((ROOT / "tests").glob("v143_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")
        self.assertGreaterEqual(xu_total, 385)

        work = Path(tempfile.mkdtemp(prefix="xu_v143_all55_"))
        try:
            imports = "\n".join(
                f'p{i} #"github.com/xulang-org/packages/{p.name}"'
                for i, p in enumerate(packages)
            )
            res = subprocess.run(
                [
                    str((ROOT.parent / "xu" / "bin" / "xu").resolve()),
                    "build",
                    "-o",
                    str(work / "all55_bin"),
                ],
                cwd=work,
                capture_output=True,
                text=True,
            )
            _ = res
            proj = work / "v143_all55_zero_warn"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "xu.xun").write_text(
                f'module: v143_all55_zero_warn\nversion: !ver 0.1.0\nxu: !ver 0.18.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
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

    def test_inproc_v143_ai_clients_synth_cron_and_otel_bounds_and_lifecycle(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v143_run_"))
        try:
            env = _xu_env(work)
            for name, marker in (
                ("v143_runtime_clients_bounds_a", "V143_PART_A_OK"),
                ("v143_runtime_clients_bounds_b", "V143_PART_B_OK"),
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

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


TARGET_PKGS_V137 = (
    ("postgres", (
        "pub const MAX_PGVECTOR_DIM = 65536",
        "pub fn vector_encode_checked(",
        "pub fn vector_encode_f64_checked(",
        "non-finite float in pgvector",
    )),
    ("agent", (
        "pub const MAX_SKILL_FRONTMATTER_BYTES = 262144",
        "pub const MAX_SKILL_FILE_BYTES = 4194304",
        "pub fn parse_skill_markdown_strict(",
        "pub struct SkillRegistry",
        "pub fn new_skill_registry() SkillRegistry",
        "pub fn (r &SkillRegistry) dup() SkillRegistry",
        "m.store.get_chunk(",
    )),
    ("rag", (
        "pub fn (s &MemoryStore) get_chunk(idx int) Chunk",
    )),
    ("prompt", (
        "pub const MAX_TEMPLATE_DEPTH = 64",
        "pub const MAX_RENDERED_PROMPT_BYTES = 4194304",
        "pub const MAX_FEW_SHOT_DIM = 65536",
        "pub fn (r &PromptRegistry) dup() PromptRegistry",
        "pub fn (r &PromptRegistry) set_max_templates(",
    )),
    ("gateway", (
        "pub const MAX_SEMANTIC_CACHE_DIM = 65536",
        "mu_ch chan int",
        "gw_lock_ro(",
    )),
    ("transport", (
        "pub fn gunzip_limit(src &string, max_out int) string",
        "flate.inflate_from_limit(",
        "d.valid_node(",
    )),
    ("grpc", (
        "transport.gunzip_limit(body, MAX_GRPC_MESSAGE_BYTES)",
        "skip_pb_field(",
    )),
    ("kafka", (
        "pub const MAX_KAFKA_DECOMPRESSED_BYTES = 67108864",
        "transport.gunzip_limit(raw_records, MAX_KAFKA_DECOMPRESSED_BYTES)",
        "zstd.decompress_limit(raw_records, MAX_KAFKA_DECOMPRESSED_BYTES",
        "if batch_len < 49",
    )),
    ("dns", (
        "pub fn validate_domain(domain &string) bool",
        "ptr == cur",
    )),
    ("zookeeper", (
        "pub const MAX_ZK_WATCH_EVENTS = 4096",
        "truncated children list",
    )),
    ("cassandra", (
        "non-zero rows with zero columns",
        "truncated rows payload",
    )),
    ("prometheus", (
        "pub const MAX_METRIC_SERIES = 16384",
        "pub fn (r &Registry) dup() Registry",
        "sanitize_raw_gauge_val(",
        "dropped_series()",
    )),
    ("otel", (
        "pub const DEFAULT_MAX_QUEUE = 8192",
        "set_max_queue_size(limit int)",
        "dropped_count() int",
        "sanitize_otel_bounds(",
    )),
)


class V137CodecYamlTensorBoundsAuditTests(unittest.TestCase):
    def test_v137_manifest_contracts_readmes_and_strict_sub500(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 37, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.37.0", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V137:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertGreater(len(readme.strip()), 120, f"{pkg_name}/README.md too short")

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        over_500 = []
        for pkg in packages:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= 500:
                    over_500.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        for tf in sorted((ROOT / "tests").glob("v137_*.xu")):
            n_lines = len(tf.read_text(encoding="utf-8").splitlines())
            if n_lines >= 500:
                over_500.append(f"{tf.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(over_500, [], f"Files >= 500 lines: {over_500}")

    def test_inproc_v137_yaml_tensor_wire_codecs_and_telemetry_bounds(self):
        import sqlite3
        work = Path(tempfile.mkdtemp(prefix="xu_v137_audit_"))
        try:
            sconn = sqlite3.connect(str(work / "v137_corrupt_vec.db"))
            sconn.execute(
                "CREATE TABLE agent_memory ("
                "id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, text TEXT NOT NULL, "
                "source TEXT NOT NULL, metadata TEXT NOT NULL, embedding TEXT NOT NULL)"
            )
            sconn.execute("CREATE TABLE agent_memory_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            sconn.execute("INSERT INTO agent_memory_meta VALUES ('dim', '3'), ('next_id', '2')")
            sconn.execute(
                "INSERT INTO agent_memory VALUES ('mem_1', 'memory', 'bad', 't', '{}', '[1.0,NaN,0.0]')"
            )
            sconn.commit()
            sconn.close()

            (work / "v137_ok_meta.md").write_bytes(
                b"\xef\xbb\xbf---  \r\n"
                b"name: calc-unit\r\n"
                b"description: Compute vector sums\r\n"
                b"tags: [math, vec]\r\n"
                b"tools:\r\n  - sum_vec\r\n  - dot_vec\r\n"
                b"metadata:\r\n  owner: core\r\n  bad_nan: .nan\r\n  bad_inf: .inf\r\n"
                b"...\r\nVector sum notes.\r\n"
            )
            (work / "v137_hr_doc.md").write_text("----\nHeading\n----\nParagraph\n", encoding="utf-8")
            (work / "v137_bad_unclosed.md").write_text("---\nname: unclosed\ntext\n", encoding="utf-8")
            (work / "v137_bad_list.md").write_text("---\n- a\n- b\n---\ntext\n", encoding="utf-8")

            env = _xu_env(work)
            for name, marker in (
                ("v137_codec_bounds_a", "V137_PART_A_OK"),
                ("v137_codec_bounds_b", "V137_PART_B_OK"),
                ("v137_codec_bounds_c", "V137_PART_C_OK"),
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

from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v121_middleware_tls_pools import _xu_env  # noqa: E402
from test_v120_connpool_ecosystem import XU  # noqa: E402


TARGET_PKGS_V154 = (
    ("transport", (
        "#compress/lz4",
        "pub fn lz4_decompress_limit(",
        'is_lz4 := enc == "lz4"',
    )),
    ("kafka", (
        "#compress/lz4",
        "pub const COMPRESSION_LZ4 = 3",
        "transport.lz4_decompress_limit(",
    )),
    ("oauth2", (
        "#crypto/ed448",
        "pub fn sign_ed448_jwt(",
        "pub fn verify_id_token_ed448(",
        "pub fn verify_id_token_hs384(",
        "pub fn verify_id_token_hs512(",
        "pub fn decrypt_id_token_jwe_dir(",
        "pub fn decrypt_id_token_jwe_a256kw(",
    )),
    ("s3", (
        "#sort",
        "hmac.sum256_bytes(",
        "sort.strings(",
        "sort.pdq_slice_func(",
    )),
    ("postgres", (
        "hmac.sum256_bytes(",
        "sha256.sum256_bytes(",
    )),
    ("mongodb", (
        "hmac.sum256_bytes(",
        "sha256.sum256_bytes(",
    )),
    ("prometheus", (
        "#sort",
        "sort.f64s(",
        "sort.pdq_slice_func(",
    )),
    ("agent", (
        "#sort",
        "sort.strings(",
    )),
)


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
    if res.returncode != 0 or "warning:" in (res.stdout + res.stderr).lower():
        raise AssertionError(f"build failed or emitted warnings:\n{res.stdout}\n{res.stderr}")
    return exe


class V154Xu0182UpgradesTests(unittest.TestCase):
    def test_v154_xu0182_manifest_contracts_zero_warnings_sub500_and_inproc(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 54, 0))
        xm = re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(xm)
        self.assertGreaterEqual(tuple(int(x) for x in xm.groups()), (0, 18, 2))
        self.assertIn("xu: !ver 0.18.2", manifest)

        root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("v1.54.0", root_readme)
        self.assertIn("xu: !ver 0.18.2", root_readme)

        for pkg_name, required_tokens in TARGET_PKGS_V154:
            src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / pkg_name).glob("*.xu")))
            for tok in required_tokens:
                self.assertIn(tok, src, f"{pkg_name} missing {tok}")
            readme = (ROOT / pkg_name / "README.md").read_text(encoding="utf-8")
            self.assertIn("v1.54.0", readme, f"{pkg_name}/README.md missing v1.54.0 section")

        pkg_dirs = sorted(
            d for d in ROOT.iterdir()
            if d.is_dir() and (d / "mod.xu").is_file()
        )
        self.assertGreaterEqual(len(pkg_dirs), 55)

        total_xu_files = 0
        for pkg in pkg_dirs:
            self.assertTrue((pkg / "README.md").is_file(), f"{pkg.name} missing README.md")
            for xu_file in sorted(pkg.glob("*.xu")):
                total_xu_files += 1
                txt = xu_file.read_text(encoding="utf-8")
                n_lines = len(txt.splitlines())
                self.assertLess(n_lines, 500, f"{pkg.name}/{xu_file.name} has {n_lines} lines (>= 500)")
                self.assertNotIn("json.parse(", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.parse(")
                self.assertNotIn("json.Doc", txt, f"{pkg.name}/{xu_file.name} uses forbidden json.Doc")
        self.assertGreaterEqual(total_xu_files, 428)
        self.assertIn(str(total_xu_files), root_readme)

        tf = ROOT / "tests" / "v154_xu0182_upgrades.xu"
        self.assertTrue(tf.is_file(), "missing v154_xu0182_upgrades.xu")
        self.assertLess(len(tf.read_text(encoding="utf-8").splitlines()), 500, "v154_xu0182_upgrades.xu >= 500 lines")

        imports = "\n".join(
            f'p_{idx} #"github.com/xulang-org/packages/{pkg.name}"'
            for idx, pkg in enumerate(pkg_dirs)
        )
        all55_src = f"@main\n{imports}\n\nfn main() int {{\n    << 0\n}}\n"
        src_v154 = tf.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="xu_v154_suite_") as td:
            base = Path(td)
            jobs = (
                ("v154_all55_zero_warn", all55_src, None),
                ("v154_xu0182_upgrades", src_v154, "PASS v154_xu0182_upgrades"),
            )

            def build_and_maybe_run(item):
                name, code, expected = item
                sub = base / name
                sub.mkdir(parents=True, exist_ok=True)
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

            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(build_and_maybe_run, jobs))


if __name__ == "__main__":
    unittest.main()

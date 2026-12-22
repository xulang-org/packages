import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_v120_connpool_ecosystem import XU  # noqa: E402
from test_v121_middleware_tls_pools import _xu_env  # noqa: E402

NEXUS_MCP_BIN = ROOT.parent / "nexus" / "build" / "nexus-mcp"


def _package_warnings(output: str, proj: Path) -> list:
    bad = []
    root_s = str(ROOT)
    proj_s = str(proj)
    for ln in output.splitlines():
        if "warning:" in ln.lower():
            if root_s in ln or proj_s in ln or "/src/runtime/" not in ln:
                bad.append(ln)
    return bad


class V164AvatarDriveTests(unittest.TestCase):
    def test_v164_invariants_sub500_arenadoc_and_no_ffi(self) -> None:
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 64, 0))
        self.assertIn("avatar_drive", (ROOT / "REFERENCES.md").read_text(encoding="utf-8"))

        pkg_dir = ROOT / "avatar_drive"
        self.assertTrue((pkg_dir / "README.md").is_file())
        self.assertGreater(len((pkg_dir / "README.md").read_text(encoding="utf-8").strip()), 200)
        self.assertFalse((pkg_dir / "xu.xun").exists())

        xu_files = sorted(pkg_dir.glob("*.xu"))
        self.assertEqual(len(xu_files), 6)
        for xf in xu_files + [ROOT / "tests" / "v164_avatar_drive_suite.xu"]:
            txt = xf.read_text(encoding="utf-8")
            n_lines = len(txt.splitlines())
            self.assertLess(n_lines, 500, f"{xf.relative_to(ROOT)} has {n_lines} lines (>= 500)")
            self.assertNotIn("json.parse(", txt, f"{xf.name} uses forbidden json.parse(")
            self.assertNotIn("json.Doc", txt, f"{xf.name} uses forbidden json.Doc")
            if xf.parent == pkg_dir:
                self.assertTrue(
                    txt.startswith('@"github.com/xulang-org/packages/avatar_drive"'),
                    f"{xf.name} missing canonical package header",
                )
                self.assertNotIn("#ffi", txt, f"{xf.name} must remain 100% pure Xu (no #ffi)")

    def test_v164_avatar_drive_runtime_and_nexus_interop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            proj = work / "v164_avatar_drive"
            proj.mkdir(parents=True, exist_ok=True)
            (proj / "xu.xun").write_text(
                f'module: v164_avatar_drive\nversion: !ver 0.1.0\nxu: !ver 0.20.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n',
                encoding="utf-8",
            )
            suite_src = (ROOT / "tests" / "v164_avatar_drive_suite.xu").read_text(encoding="utf-8")
            (proj / "main.xu").write_text(suite_src, encoding="utf-8")
            exe = work / "v164_avatar_drive_bin"
            build = subprocess.run(
                [str(XU), "build", str(proj / "main.xu"), "-o", str(exe)],
                cwd=proj,
                env=_xu_env(work),
                capture_output=True,
                text=True,
                timeout=90,
            )
            combined = build.stdout + build.stderr
            warns = _package_warnings(combined, proj)
            self.assertEqual(build.returncode, 0, f"build failed:\n{combined}")
            self.assertEqual(warns, [], f"unexpected package warnings:\n{warns}")

            emitted = work / "avatar_params.json"
            run = subprocess.run(
                [str(exe), "--emit-params", str(emitted)],
                cwd=work,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASS: v164_avatar_drive_suite", run.stdout)
            payload = json.loads(emitted.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], "nexus.xuhead_params")
            self.assertEqual(len(payload["openxr_weights"]), 68)

            if NEXUS_MCP_BIN.is_file():
                out_dir = work / "nexus_xuhead_interop"
                reqs = [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "xuhead.studio",
                            "arguments": {
                                "action": "export",
                                "xuhead_path": "native",
                                "params_json_path": str(emitted),
                                "out_dir": str(out_dir),
                                "panel_size": 256,
                            },
                        },
                    },
                ]
                mcp = subprocess.run(
                    [str(NEXUS_MCP_BIN)],
                    input="\n".join(json.dumps(r) for r in reqs) + "\n",
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
                lines = [json.loads(ln) for ln in mcp.stdout.splitlines() if ln.strip()]
                self.assertGreaterEqual(len(lines), 2, mcp.stdout)
                self.assertNotIn("error", lines[1], lines[1])
                result_txt = lines[1]["result"]["content"][0]["text"]
                bundle = json.loads(result_txt)
                self.assertGreater(bundle["foreground_pixels"], 100, bundle)
                self.assertTrue((out_dir / "xuhead.glb").is_file())
                self.assertTrue((out_dir / "portrait.png").is_file())


if __name__ == "__main__":
    unittest.main()

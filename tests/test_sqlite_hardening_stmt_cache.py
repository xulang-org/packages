"""Tests for SQLite safe-by-default hardening and bounded LRU prepared-statement cache."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PACKAGES = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("XU_ROOT", PACKAGES.parent / "xu")).expanduser().resolve()
XU = Path(os.environ.get("XU", str(REPO / "bin/xu"))).resolve()


def compiler_env(work: Path) -> dict:
    env = dict(
        os.environ,
        XUPATH="",
        XU_CACHE=str(work / "cache"),
        XU_ROOT=str(REPO),
        XU_STDLIB_ROOT=str(REPO / "src"),
        XU_PACKAGES_ROOT=str(PACKAGES),
        XU_TASK_POLL="0",
    )
    for key in ("XUOS", "XUARCH", "XU_HEAP_STATS"):
        env.pop(key, None)
    return env


class SqliteHardeningStmtCacheTests(unittest.TestCase):
    def build_and_run(self, source: str, timeout: int = 30) -> str:
        with tempfile.TemporaryDirectory(prefix="xu-sqlite-sec-") as td:
            work = Path(td)
            source = source.replace("#sqlite\n", 'sqlite #"github.com/xulang-org/packages/sqlite"\n')
            manifest = work / "xu.xun"
            manifest.write_text(
                f'module: sqlite_hardening_test\n'
                f'version: !ver 0.1.0\n'
                f'require:\n'
                f'  "github.com/xulang-org/packages": file:{PACKAGES}\n',
                encoding="utf-8",
            )
            entry = work / "main.xu"
            entry.write_text(source, encoding="utf-8")
            binary = work / "app"
            env = compiler_env(work)
            build = subprocess.run(
                [str(XU), "build", str(work), "-o", str(binary)],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            if build.returncode != 0:
                self.fail(f"build failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}")
            if os.uname().sysname == "Darwin":
                subprocess.run(["codesign", "--force", "--sign", "-", str(binary)], check=True, capture_output=True)
            run = subprocess.run(
                [str(binary)],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if run.returncode != 0:
                self.fail(f"run failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}")
            return run.stdout.strip()

    def test_hardening_defaults_and_dsn_isolation(self):
        with tempfile.TemporaryDirectory(prefix="xu-sqlite-db-") as td:
            db_path = (Path(td) / "sec.db").as_posix()
            source = rf'''@main
#sqlite
#database/sql/driver

fn main() {{
    // 1. Default options: trusted_schema=OFF, load_extension blocked.
    def_opts := sqlite.default_options()
    if def_opts.trusted_schema || def_opts.allow_load_extension || def_opts.stmt_cache_size != 32 {{
        println("BAD_DEFAULTS")
        <<
    }}
    c := sqlite.open_conn("{db_path}", def_opts)
    dc := c.dup()
    ts := dc.query("PRAGMA trusted_schema", []driver.NamedValue{{}})
    if ts.err.len > 0 || ts.cells.len != 1 || ts.cells[0] != "i:0" {{
        println("BAD_TS_DEFAULT:" + ts.err)
        <<
    }}
    le := dc.query("SELECT load_extension('nonexistent_xu_ext')", []driver.NamedValue{{}})
    if le.err.len == 0 {{
        println("LOAD_EXT_NOT_BLOCKED")
        <<
    }}
    _ := dc.exec("CREATE TABLE t (id INTEGER PRIMARY KEY)", []driver.NamedValue{{}})
    ce := c.close_conn()
    if ce.len > 0 {{
        println("CLOSE_ERR:" + ce)
        <<
    }}

    // 2. Read-only connection also enforces trusted_schema=OFF.
    $ro_opts := sqlite.default_options()
    ro_opts.read_only = true
    ro := sqlite.open_conn("{db_path}", ro_opts)
    ro_dc := ro.dup()
    ro_ts := ro_dc.query("PRAGMA trusted_schema", []driver.NamedValue{{}})
    if ro_ts.err.len > 0 || ro_ts.cells.len != 1 || ro_ts.cells[0] != "i:0" {{
        println("BAD_TS_RO:" + ro_ts.err)
        <<
    }}
    _ := ro.close_conn()

    // 3. DSN query parameters MUST NOT enable trusted_schema or allow_load_extension.
    dsn := "{db_path}?trusted_schema=1&_trusted_schema=1&allow_load_extension=1&_allow_load_extension=1"
    c_dsn := sqlite.open_conn(dsn, sqlite.default_options())
    dc_dsn := c_dsn.dup()
    dsn_ts := dc_dsn.query("PRAGMA trusted_schema", []driver.NamedValue{{}})
    if dsn_ts.err.len > 0 || dsn_ts.cells.len != 1 || dsn_ts.cells[0] != "i:0" {{
        println("DSN_BYPASSED_TS:" + dsn_ts.err)
        <<
    }}
    dsn_le := dc_dsn.query("SELECT load_extension('nonexistent_xu_ext')", []driver.NamedValue{{}})
    if dsn_le.err.len == 0 {{
        println("DSN_BYPASSED_LE")
        <<
    }}
    _ := c_dsn.close_conn()

    // 4. Explicit OpenOptions opt-in for trusted_schema=true sets PRAGMA trusted_schema=1.
    $opt_in := sqlite.default_options()
    opt_in.trusted_schema = true
    c_opt := sqlite.open_conn("{db_path}", opt_in)
    dc_opt := c_opt.dup()
    opt_ts := dc_opt.query("PRAGMA trusted_schema", []driver.NamedValue{{}})
    if opt_ts.err.len > 0 || opt_ts.cells.len != 1 || opt_ts.cells[0] != "i:1" {{
        println("BAD_TS_OPTIN:" + opt_ts.err)
        <<
    }}
    _ := c_opt.close_conn()

    // 5. Invalid stmt_cache_size rejected cleanly.
    $bad_lo := sqlite.default_options()
    bad_lo.stmt_cache_size = -1
    c_lo := sqlite.open_conn(":memory:", bad_lo)
    if c_lo.dup().last_error().len == 0 {{
        println("BAD_LO_ACCEPTED")
        <<
    }}
    _ := c_lo.close_conn()

    $bad_hi := sqlite.default_options()
    bad_hi.stmt_cache_size = 999
    c_hi := sqlite.open_conn(":memory:", bad_hi)
    if c_hi.dup().last_error().len == 0 {{
        println("BAD_HI_ACCEPTED")
        <<
    }}
    _ := c_hi.close_conn()

    println("HARDENING_OK")
}}
'''
            self.assertEqual(self.build_and_run(source), "HARDENING_OK")

    def test_stmt_cache_hits_lru_and_ddl_invalidation(self):
        source = r'''@main
#sqlite
#database/sql/driver

fn main() {
    // 1. Warm cache reuse across int, string, f64, blob, NULL.
    c := sqlite.open_conn(":memory:", sqlite.default_options())
    dc := c.dup()
    if c.exec_script("CREATE TABLE kv (k INTEGER PRIMARY KEY, s TEXT, f REAL, b BLOB)").len > 0 {
        println("CREATE_ERR")
        <<
    }
    ins_sql := "INSERT INTO kv (k, s, f, b) VALUES (?, ?, ?, ?)"
    for i in 1:6 {
        $args := [driver.NamedValue{name: "", ordinal: 1, value: i}, driver.NamedValue{name: "", ordinal: 2, value: "v" + str(i)}, driver.NamedValue{name: "", ordinal: 3, value: f64(i) * 1.5}, driver.NamedValue{name: "", ordinal: 4, value: [u8(i), u8(i + 1)]}]
        if i == 5 {
            args[3] = driver.NamedValue{name: "", ordinal: 4, value: ""}
        }
        res := dc.exec(ins_sql, args)
        if res.err.len > 0 {
            println("INS_ERR:" + res.err)
            <<
        }
    }
    sel_sql := "SELECT s, f, b FROM kv WHERE k = ?"
    for i in 1:6 {
        qr := dc.query(sel_sql, [driver.NamedValue{name: "", ordinal: 1, value: i}])
        if qr.err.len > 0 || qr.cells.len != 3 || qr.cells[0] != "s:v" + str(i) {
            println("SEL_ERR:" + qr.err)
            <<
        }
    }
    st1 := c.stmt_cache_stats()
    if st1.entries != 2 || st1.capacity != 32 || st1.misses != 2 || st1.hits != 8 {
        println("BAD_STATS1:" + str(st1.entries) + "," + str(st1.hits) + "," + str(st1.misses))
        <<
    }

    // 2. DDL invalidation (DROP TABLE + recreate with different schema) clears cache cleanly.
    if dc.exec("DROP TABLE kv", []driver.NamedValue{}).err.len > 0 {
        println("DROP_ERR")
        <<
    }
    st_drop := c.stmt_cache_stats()
    if st_drop.entries != 0 {
        println("CACHE_NOT_CLEARED_ON_DROP:" + str(st_drop.entries))
        <<
    }
    if dc.exec("CREATE TABLE kv (k INTEGER PRIMARY KEY, label TEXT)", []driver.NamedValue{}).err.len > 0 {
        println("RECREATE_ERR")
        <<
    }
    reins_args := [driver.NamedValue{name: "", ordinal: 1, value: 42}, driver.NamedValue{name: "", ordinal: 2, value: "after_ddl"}]
    if dc.exec("INSERT INTO kv (k, label) VALUES (?, ?)", reins_args).err.len > 0 {
        println("REINS_ERR")
        <<
    }
    qr2 := dc.query("SELECT label FROM kv WHERE k = ?", [driver.NamedValue{name: "", ordinal: 1, value: 42}])
    if qr2.err.len > 0 || qr2.cells.len != 1 || qr2.cells[0] != "s:after_ddl" {
        println("RESEL_ERR:" + qr2.err)
        <<
    }
    if dc.exec("VACUUM", []driver.NamedValue{}).err.len > 0 {
        println("VACUUM_ERR")
        <<
    }
    if c.stmt_cache_stats().entries != 0 {
        println("CACHE_NOT_CLEARED_ON_VACUUM")
        <<
    }
    _ := dc.query("SELECT label FROM kv WHERE k = ?", [driver.NamedValue{name: "", ordinal: 1, value: 42}])
    if c.exec_script("SELECT 1").len > 0 || c.stmt_cache_stats().entries != 0 {
        println("CACHE_NOT_CLEARED_ON_SCRIPT")
        <<
    }
    if c.close_conn().len > 0 {
        println("CLOSE_ERR")
        <<
    }

    // 3. LRU eviction with capacity = 2.
    $lru_opts := sqlite.default_options()
    lru_opts.stmt_cache_size = 2
    cl := sqlite.open_conn(":memory:", lru_opts)
    dl := cl.dup()
    _ := dl.query("SELECT 1", []driver.NamedValue{})
    _ := dl.query("SELECT 2", []driver.NamedValue{})
    // Touch Q1 so Q2 becomes least-recently-used.
    _ := dl.query("SELECT 1", []driver.NamedValue{})
    // Insert Q3 -> must evict Q2, keep Q1 and Q3.
    _ := dl.query("SELECT 3", []driver.NamedValue{})
    stl := cl.stmt_cache_stats()
    if stl.entries != 2 || stl.hits != 1 || stl.misses != 3 {
        println("BAD_LRU1:" + str(stl.entries) + "," + str(stl.hits) + "," + str(stl.misses))
        <<
    }
    // Q1 should still HIT; Q2 should MISS.
    _ := dl.query("SELECT 1", []driver.NamedValue{})
    stl2 := cl.stmt_cache_stats()
    if stl2.hits != 2 || stl2.misses != 3 {
        println("BAD_LRU_Q1:" + str(stl2.hits) + "," + str(stl2.misses))
        <<
    }
    _ := dl.query("SELECT 2", []driver.NamedValue{})
    stl3 := cl.stmt_cache_stats()
    if stl3.entries != 2 || stl3.hits != 2 || stl3.misses != 4 {
        println("BAD_LRU_Q2:" + str(stl3.hits) + "," + str(stl3.misses))
        <<
    }
    _ := cl.close_conn()

    // 4. Capacity 0 disables caching completely.
    $off_opts := sqlite.default_options()
    off_opts.stmt_cache_size = 0
    co := sqlite.open_conn(":memory:", off_opts)
    do := co.dup()
    _ := do.query("SELECT 1", []driver.NamedValue{})
    _ := do.query("SELECT 1", []driver.NamedValue{})
    sto := co.stmt_cache_stats()
    if sto.entries != 0 || sto.hits != 0 || sto.misses != 0 {
        println("BAD_DISABLED:" + str(sto.entries) + "," + str(sto.hits) + "," + str(sto.misses))
        <<
    }
    _ := co.close_conn()

    println("CACHE_OK")
}
'''
        self.assertEqual(self.build_and_run(source), "CACHE_OK")


if __name__ == "__main__":
    unittest.main()

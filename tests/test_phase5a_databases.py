"""Phase 5-A verification tests for core database drivers (postgres, mysql, redis, cassandra, mongodb)."""
import base64
import contextlib
import hashlib
import hmac
import os
import signal
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

PACKAGES = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("XU_ROOT", PACKAGES.parent / "xu")).expanduser().resolve()
XU = Path(os.environ.get("XU", str(REPO / "bin/xu"))).resolve()


def compiler_env(work: Path, extra=None) -> dict:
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
    if extra:
        env.update(extra)
    return env


def exact(peer, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = peer.recv(size - len(data))
        if not chunk:
            raise EOFError("peer closed before complete message")
        data += chunk
    return data


@contextlib.contextmanager
def tcp_server(handler, accept_count: int = 1):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(max(accept_count, 4))
    listener.settimeout(0.2)
    stopped = threading.Event()
    errors = []
    stats = {"connections": 0}

    def serve():
        try:
            with listener:
                while not stopped.is_set() and stats["connections"] < accept_count:
                    try:
                        peer, _ = listener.accept()
                    except socket.timeout:
                        continue
                    stats["connections"] += 1
                    with peer:
                        peer.settimeout(10)
                        handler(peer, stats["connections"] - 1)
        except Exception as err:
            errors.append(err)

    endpoint = f"127.0.0.1:{listener.getsockname()[1]}"
    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    failed = False
    try:
        yield endpoint, stats
    except BaseException:
        failed = True
        raise
    finally:
        stopped.set()
        worker.join(12)
        if worker.is_alive():
            raise AssertionError("mock server did not terminate")
        if errors and not failed:
            raise AssertionError(f"mock server failed: {errors!r}")


class Phase5ADatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runpy
        checker = runpy.run_path(str(PACKAGES / "scripts/check_product_compiler.py"))
        checker["main"]()

    def build_and_run(self, source: str, packages, runtime_env=None, timeout: int = 25):
        with tempfile.TemporaryDirectory(prefix="xu-phase5a-") as path:
            work = Path(path)
            for name in packages:
                source = source.replace(f"#{name}\n", f'{name} #"github.com/xulang-org/packages/{name}"\n')
            (work / "main.xu").write_text(source)
            (work / "xu.xun").write_text(
                f'module: phase5a_test\nversion: !ver 0.1.0\nrequire:\n  "github.com/xulang-org/packages": file:{PACKAGES}\n'
            )
            exe = work / "probe"
            built = subprocess.run(
                [str(XU), "build", str(work), "-o", str(exe)],
                cwd=REPO,
                env=compiler_env(work),
                capture_output=True,
                text=True,
                timeout=90,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            if os.uname().sysname == "Darwin":
                subprocess.run(["codesign", "--force", "--sign", "-", str(exe)], check=True, capture_output=True)
            env = dict(os.environ)
            if runtime_env:
                env.update(runtime_env)
            proc = subprocess.Popen(
                [str(exe)],
                cwd=work,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(os.name == "posix"),
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                stdout, stderr = proc.communicate()
                self.fail(f"probe timed out: {stdout}{stderr}")
            self.assertEqual(proc.returncode, 0, stdout + stderr)
            return stdout

    def test_postgres_phase5a_prepared_copy_listen_sqlstate_mtls(self):
        def pkt(kind: bytes, body: bytes) -> bytes:
            return kind + struct.pack(">I", len(body) + 4) + body

        def read_fe(conn):
            kind = exact(conn, 1)
            length = struct.unpack(">I", exact(conn, 4))[0]
            body = exact(conn, length - 4)
            return kind, body

        events = []

        def peer(conn, _idx):
            length = struct.unpack(">I", exact(conn, 4))[0]
            exact(conn, length - 4)
            conn.sendall(pkt(b"R", struct.pack(">I", 0)) + pkt(b"Z", b"I"))

            # 1. BEGIN READ UNCOMMITTED READ ONLY
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"Q")
            events.append(body[:-1].decode())
            conn.sendall(pkt(b"C", b"BEGIN\0") + pkt(b"Z", b"T"))

            # 2. Prepared Parse + Describe('S') + Sync
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"P")
            stmt_name = body.split(b"\0", 1)[0].decode()
            events.append(f"PREP:{stmt_name}")
            d_kind, d_body = read_fe(conn)
            self.assertEqual(d_kind, b"D")
            self.assertEqual(d_body, b"S" + stmt_name.encode() + b"\0")
            s_kind, _ = read_fe(conn)
            self.assertEqual(s_kind, b"S")
            col1 = b"id\0" + struct.pack(">IhIhih", 0, 0, 23, 4, -1, 0)
            col2 = b"raw\0" + struct.pack(">IhIhih", 0, 0, 17, -1, -1, 0)
            conn.sendall(
                pkt(b"1", b"")
                + pkt(b"t", struct.pack(">HI", 1, 23))
                + pkt(b"T", struct.pack(">H", 2) + col1 + col2)
                + pkt(b"Z", b"T")
            )

            # 3. Two Bind + Execute + Sync calls WITHOUT Parse
            for call_i in range(2):
                b_kind, b_body = read_fe(conn)
                self.assertEqual(b_kind, b"B")
                self.assertIn(stmt_name.encode() + b"\0", b_body)
                e_kind, _ = read_fe(conn)
                self.assertEqual(e_kind, b"E")
                s2_kind, _ = read_fe(conn)
                self.assertEqual(s2_kind, b"S")
                events.append(f"EXEC:{call_i}")
                val_id = str(10 + call_i).encode()
                val_raw = b"\\x0a0b"
                row = (
                    struct.pack(">Hi", 2, len(val_id))
                    + val_id
                    + struct.pack(">i", len(val_raw))
                    + val_raw
                )
                extra = b""
                if call_i == 1:
                    extra = pkt(b"A", struct.pack(">I", 900) + b"events\0row_read\0")
                conn.sendall(
                    extra
                    + pkt(b"2", b"")
                    + pkt(b"D", row)
                    + pkt(b"C", b"SELECT 1\0")
                    + pkt(b"Z", b"T")
                )

            # 4. Close('S', stmt_name) + Sync
            c_kind, c_body = read_fe(conn)
            self.assertEqual(c_kind, b"C")
            self.assertEqual(c_body, b"S" + stmt_name.encode() + b"\0")
            s3_kind, _ = read_fe(conn)
            self.assertEqual(s3_kind, b"S")
            events.append(f"CLOSE:{stmt_name}")
            conn.sendall(pkt(b"3", b"") + pkt(b"Z", b"T"))

            # 5. COMMIT
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"Q")
            events.append(body[:-1].decode())
            conn.sendall(pkt(b"C", b"COMMIT\0") + pkt(b"Z", b"I"))

            # 6. COPY IN
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"Q")
            self.assertIn(b"FROM STDIN", body)
            conn.sendall(pkt(b"G", struct.pack(">BHHH", 0, 2, 0, 0)))
            copy_rows = []
            while True:
                k, bd = read_fe(conn)
                if k == b"d":
                    copy_rows.append(bd.decode())
                elif k == b"c":
                    break
                else:
                    raise AssertionError(f"unexpected COPY IN frame {k!r}")
            events.append("COPY_IN:" + "".join(copy_rows))
            conn.sendall(pkt(b"C", b"COPY 2\0") + pkt(b"Z", b"I"))

            # 7. COPY OUT
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"Q")
            self.assertIn(b"TO STDOUT", body)
            conn.sendall(
                pkt(b"H", struct.pack(">BHHH", 0, 2, 0, 0))
                + pkt(b"d", b"1\talpha\n")
                + pkt(b"d", b"2\tbeta\n")
                + pkt(b"c", b"")
                + pkt(b"C", b"COPY 2\0")
                + pkt(b"Z", b"I")
            )

            # 8. LISTEN events
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"Q")
            events.append(body[:-1].decode())
            conn.sendall(pkt(b"C", b"LISTEN\0") + pkt(b"Z", b"I"))

            # 9. pg_notify parameterized extended query -> also triggers async NotificationResponse
            while True:
                k, bd = read_fe(conn)
                if k == b"S":
                    break
            conn.sendall(
                pkt(b"1", b"")
                + pkt(b"2", b"")
                + pkt(b"C", b"SELECT 1\0")
                + pkt(b"Z", b"I")
            )
            # Deliver async notification for wait_notification
            conn.sendall(pkt(b"A", struct.pack(">I", 777) + b"events\0hello_pg\0"))

            # 10. Structured SQLSTATE error
            kind, body = read_fe(conn)
            self.assertEqual(kind, b"Q")
            err_body = (
                b"SERROR\0"
                + b"C23505\0"
                + b"Mduplicate key value\0"
                + b"DKey (id)=(1) already exists.\0"
                + b"HUse ON CONFLICT.\0"
                + b"ndup_pkey\0"
                + b"\0"
            )
            conn.sendall(pkt(b"E", err_body) + pkt(b"Z", b"I"))

            # 11. Terminate
            kind, _ = read_fe(conn)
            self.assertEqual(kind, b"X")

        source = '''@main
#postgres
#database/sql/driver
#os
fn main() int {
    // Verify DSN mTLS and sslmode=require options parse cleanly
    cfg := postgres.parse_dsn("postgres://u:p@127.0.0.1:5432/db?sslmode=require&sslcert=/tmp/c.pem&sslkey=/tmp/k.pem") >>> (err) {
        println(err.msg())
        << 1
    }
    if cfg.ssl_mode != "require" || cfg.client_cert_file != "/tmp/c.pem" || cfg.client_key_file != "/tmp/k.pem" {
        << 2
    }
    arr := postgres.parse_pg_array(&"{alpha,\\"b,c\\",NULL,delta}")
    if arr.len != 4 || arr[0] != "alpha" || arr[1] != "b,c" || arr[2] != "" || arr[3] != "delta" {
        << 3
    }

    pc := postgres.open_conn("postgres://test@" + os.getenv("PG_EP") + "/test?sslmode=disable") >>> (err) {
        println(err.msg())
        << 4
    }
    dc := pc.conn()

    // 1. READ UNCOMMITTED + READ ONLY tx
    tx := dc.begin_tx(1, true)

    // 2. Named prepared statement executed twice + closed
    st := dc.prepare("SELECT id, raw FROM items WHERE id = $$1")
    if st.num_input() != 1 { << 5 }
    r1 := st.query([driver.NamedValue{name: "", ordinal: 1, value: 10}])
    if r1.err.len > 0 || r1.cells.len != 2 || r1.cells[0] != "i:10" || r1.cells[1] != "y:0a0b" {
        println("r1 err=" + r1.err)
        << 6
    }
    r2 := st.query([driver.NamedValue{name: "", ordinal: 1, value: 11}])
    if r2.err.len > 0 || r2.cells[0] != "i:11" { << 7 }
    cerr := st.close()
    if cerr.len > 0 { << 8 }
    terr := tx.commit()
    if terr.len > 0 { << 9 }

    // Buffered notification captured during r2
    notes := pc.drain_notifications()
    if notes.len != 1 || notes[0].pid != 900 || notes[0].channel != "events" || notes[0].payload != "row_read" {
        << 10
    }

    // 6. COPY IN & 7. COPY OUT
    copied := pc.copy_from("COPY items FROM STDIN", ["1\\ta\\n", "2\\tb\\n"]) >>> (err) {
        println(err.msg())
        << 11
    }
    if copied != 2 { << 12 }
    out_chunks := pc.copy_to("COPY items TO STDOUT") >>> (err) {
        println(err.msg())
        << 13
    }
    if out_chunks.len != 2 || out_chunks[0] != "1\\talpha\\n" || out_chunks[1] != "2\\tbeta\\n" {
        << 14
    }

    // 8-9. LISTEN + NOTIFY + wait_notification
    pc.listen("events") >>> (err) { println(err.msg())
        << 15 }
    pc.notify("events", "hello_pg") >>> (err) { println(err.msg())
        << 16 }
    wn := pc.wait_notification() >>> (err) { println(err.msg())
        << 17 }
    if wn.pid != 777 || wn.channel != "events" || wn.payload != "hello_pg" { << 18 }

    // 10. Structured SQLSTATE error
    eres := dc.exec("INSERT INTO dup VALUES (1)", []driver.NamedValue{})
    if eres.err.len == 0 { << 19 }
    code := postgres.extract_sqlstate(&eres.err)
    if code != "23505" {
        println("bad sqlstate: " + eres.err)
        << 20
    }

    _ := dc.close()
    println("postgres phase5a ok")
    << 0
}
'''
        with tcp_server(peer) as (ep, _):
            out = self.build_and_run(source, ["postgres"], runtime_env={"PG_EP": ep})
            self.assertIn("postgres phase5a ok", out)
        self.assertEqual(
            events,
            [
                "BEGIN ISOLATION LEVEL READ UNCOMMITTED READ ONLY",
                "PREP:xu_stmt_1",
                "EXEC:0",
                "EXEC:1",
                "CLOSE:xu_stmt_1",
                "COMMIT",
                "COPY_IN:1\ta\n2\tb\n",
                "LISTEN events",
            ],
        )

    def test_mysql_phase5a_binary_prepared_statements(self):
        def pkt(seq: int, payload: bytes) -> bytes:
            return len(payload).to_bytes(3, "little") + bytes([seq & 255]) + payload

        def read_pkt(conn):
            hdr = exact(conn, 4)
            n = int.from_bytes(hdr[:3], "little")
            return hdr[3], exact(conn, n)

        def lenenc_str(b: bytes) -> bytes:
            n = len(b)
            if n < 251:
                return bytes([n]) + b
            if n < 65536:
                return b"\xfc" + struct.pack("<H", n) + b
            return b"\xfd" + n.to_bytes(3, "little") + b

        def read_lenenc(buf: bytes, off: int):
            tag = buf[off]
            if tag < 251:
                return tag, off + 1
            if tag == 252:
                return struct.unpack("<H", buf[off + 1:off + 3])[0], off + 3
            raise AssertionError(f"unexpected lenenc tag {tag}")

        def coldef(name: bytes, kind: int, flags: int = 0) -> bytes:
            return (
                lenenc_str(b"def")
                + lenenc_str(b"test")
                + lenenc_str(b"t")
                + lenenc_str(b"t")
                + lenenc_str(name)
                + lenenc_str(name)
                + b"\x0c"
                + struct.pack("<HIBHB", 33, 64, kind, flags, 0)
                + b"\x00\x00"
            )

        observed = {}

        def peer(conn, _idx):
            scramble = b"12345678901234567890"
            greeting = (
                b"\x0a5.7.0\x00"
                + struct.pack("<I", 1)
                + scramble[:8]
                + b"\x00"
                + struct.pack("<HBHH", 0x8201, 45, 2, 0x0080)
                + bytes([21])
                + b"\x00" * 10
                + scramble[8:]
                + b"\x00mysql_native_password\x00"
            )
            conn.sendall(pkt(0, greeting))
            read_pkt(conn)
            conn.sendall(pkt(2, b"\x00\x00\x00\x02\x00\x00\x00"))
            eof = b"\xfe\x00\x00\x02\x00"

            # 1. COM_STMT_PREPARE #1 (7 params, 0 cols)
            _, req = read_pkt(conn)
            self.assertEqual(req[0], 22)
            observed["prep1_sql"] = req[1:].decode()
            conn.sendall(pkt(1, b"\x00" + struct.pack("<IHHBH", 42, 0, 7, 0, 0)))
            s = 2
            for idx in range(7):
                conn.sendall(pkt(s, coldef(f"p{idx}".encode(), 253)))
                s += 1
            conn.sendall(pkt(s, eof))

            # 2. COM_STMT_EXECUTE #1 (stmt 42)
            _, req = read_pkt(conn)
            self.assertEqual(req[0], 23)
            sid = struct.unpack("<I", req[1:5])[0]
            self.assertEqual(sid, 42)
            self.assertEqual(req[10], 0x40)  # null bitmap: only bit 6 set -> 0x40
            self.assertEqual(req[11], 1)  # new_params_bind_flag
            types = [struct.unpack("<BB", req[12 + 2 * i:14 + 2 * i]) for i in range(7)]
            self.assertEqual([t[0] for t in types], [8, 253, 1, 5, 252, 12, 6])
            off = 12 + 14
            v_int = struct.unpack("<q", req[off:off + 8])[0]; off += 8
            sln, off = read_lenenc(req, off)
            v_str = req[off:off + sln].decode(); off += sln
            v_bool = req[off]; off += 1
            v_dbl = struct.unpack("<d", req[off:off + 8])[0]; off += 8
            bln, off = read_lenenc(req, off)
            v_blob = req[off:off + bln]; off += bln
            dt_len = req[off]; off += 1
            self.assertEqual(dt_len, 7)
            yr = struct.unpack("<H", req[off:off + 2])[0]
            mo, dy, hr, mn, sc = req[off + 2:off + 7]
            off += 7
            self.assertEqual(off, len(req))
            observed["exec1_vals"] = (v_int, v_str, v_bool, v_dbl, v_blob, f"{yr:04d}-{mo:02d}-{dy:02d} {hr:02d}:{mn:02d}:{sc:02d}")
            conn.sendall(pkt(1, b"\x00\x01\x63\x02\x00\x00\x00"))  # affected=1, last_id=99

            # 3. COM_STMT_PREPARE #2 (1 param, 7 cols)
            _, req = read_pkt(conn)
            self.assertEqual(req[0], 22)
            conn.sendall(pkt(1, b"\x00" + struct.pack("<IHHBH", 43, 7, 1, 0, 0)))
            conn.sendall(pkt(2, coldef(b"id", 3)))
            conn.sendall(pkt(3, eof))
            s = 4
            for name, kind in [(b"t", 1), (b"s", 2), (b"l", 3), (b"d", 5), (b"dt", 12), (b"b", 252), (b"n", 253)]:
                conn.sendall(pkt(s, coldef(name, kind)))
                s += 1
            conn.sendall(pkt(s, eof))

            # 4. COM_STMT_EXECUTE #2 (stmt 43) -> binary resultset
            _, req = read_pkt(conn)
            self.assertEqual(req[0], 23)
            self.assertEqual(struct.unpack("<I", req[1:5])[0], 43)
            conn.sendall(pkt(1, b"\x07"))
            s = 2
            for name, kind in [(b"t", 1), (b"s", 2), (b"l", 3), (b"d", 5), (b"dt", 12), (b"b", 252), (b"n", 253)]:
                conn.sendall(pkt(s, coldef(name, kind)))
                s += 1
            conn.sendall(pkt(s, eof)); s += 1
            # null bitmap length for 7 cols = (7+7+2)//8 = 2 bytes. Col index 6 has bit 6+2 = 8 -> byte 1 bit 0 (0x01)
            row = (
                b"\x00\x00\x01"
                + struct.pack("<bhi d", -5, -1234, 98765, 3.5)
                + bytes([7]) + struct.pack("<HBBBBB", 2026, 11, 29, 8, 9, 10)
                + lenenc_str(b"\x01\x02\x03")
            )
            conn.sendall(pkt(s, row)); s += 1
            conn.sendall(pkt(s, eof))

            # 5. COM_STMT_CLOSE 42, 43
            closed_ids = []
            while True:
                _, req = read_pkt(conn)
                if req[0] == 25:
                    closed_ids.append(struct.unpack("<I", req[1:5])[0])
                elif req[0] == 1:
                    break
            observed["closed_ids"] = closed_ids

        source = '''@main
#mysql
#database/sql/driver
#os
#time
fn main() int {
    cfg := mysql.parse_dsn("mysql://u:p@127.0.0.1:3306/db?tls=true&tlscert=/tmp/mc.pem&tlskey=/tmp/mk.pem") >>> (err) {
        println(err.msg())
        << 1
    }
    if cfg.client_cert_file != "/tmp/mc.pem" || cfg.client_key_file != "/tmp/mk.pem" { << 2 }

    c := mysql.open("mysql://test:secret@" + os.getenv("MYSQL_EP") + "/test?tls=false")
    st1 := c.prepare("INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?)")
    if st1.num_input() != 7 {
        println("num_input=" + str(st1.num_input()))
        er0 := st1.exec([]driver.NamedValue{})
        println("er0=" + er0.err)
        << 3
    }
    dt := time.date(2026, 11, 29, 12, 34, 56, 0)
    args1 := [
        driver.NamedValue{name: "", ordinal: 1, value: 42},
        driver.NamedValue{name: "", ordinal: 2, value: "hi"},
        driver.NamedValue{name: "", ordinal: 3, value: true},
        driver.NamedValue{name: "", ordinal: 4, value: -1.25},
        driver.NamedValue{name: "", ordinal: 5, value: [u8(222), u8(173)]},
        driver.NamedValue{name: "", ordinal: 6, value: dt},
        driver.NamedValue{name: "", ordinal: 7, value: driver.Null{}}
    ]
    er := st1.exec(args1)
    if er.err.len > 0 || er.rows_affected != 1 || er.last_insert_id != 99 {
        println("exec err=" + er.err)
        << 4
    }

    st2 := c.prepare("SELECT t, s, l, d, dt, b, n FROM items WHERE id = ?")
    if st2.num_input() != 1 { << 5 }
    rr := st2.query([driver.NamedValue{name: "", ordinal: 1, value: 7}])
    if rr.err.len > 0 || rr.ncols != 7 || rr.cells.len != 7 {
        println("query err=" + rr.err)
        << 6
    }
    if rr.cells[0] != "i:-5" || rr.cells[1] != "i:-1234" || rr.cells[2] != "i:98765" || rr.cells[3] != "f:3.5" || rr.cells[4] != "s:2026-11-29 08:09:10" || rr.cells[5] != "y:010203" || rr.cells[6] != "n:" {
        println("bad cells: " + rr.cells[0] + " | " + rr.cells[3] + " | " + rr.cells[4] + " | " + rr.cells[5] + " | " + rr.cells[6])
        << 7
    }

    _ := st1.close()
    // Closed statement must reject subsequent execution
    er_closed := st1.exec([
        driver.NamedValue{name: "", ordinal: 1, value: 42},
        driver.NamedValue{name: "", ordinal: 2, value: "hi"},
        driver.NamedValue{name: "", ordinal: 3, value: true},
        driver.NamedValue{name: "", ordinal: 4, value: -1.25},
        driver.NamedValue{name: "", ordinal: 5, value: [u8(222), u8(173)]},
        driver.NamedValue{name: "", ordinal: 6, value: dt},
        driver.NamedValue{name: "", ordinal: 7, value: driver.Null{}}
    ])
    if er_closed.err.len == 0 { << 8 }
    _ := st2.close()
    _ := c.close()
    println("mysql phase5a ok")
    << 0
}
'''
        with tcp_server(peer) as (ep, _):
            out = self.build_and_run(source, ["mysql"], runtime_env={"MYSQL_EP": ep})
            self.assertIn("mysql phase5a ok", out)
        self.assertEqual(observed["prep1_sql"], "INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?)")
        self.assertEqual(observed["exec1_vals"], (42, "hi", 1, -1.25, b"\xde\xad", "2026-11-29 12:34:56"))
        self.assertEqual(observed["closed_ids"], [42, 43])

    def test_redis_phase5a_tls_acl_tx_pubsub_streams_lua_scan(self):
        def read_resp_cmd(buf: bytes):
            idx = buf.find(b"\r\n")
            if idx < 0:
                return None, buf
            assert buf[:1] == b"*"
            n = int(buf[1:idx])
            pos = idx + 2
            args = []
            for _ in range(n):
                if pos >= len(buf):
                    return None, buf
                nl = buf.find(b"\r\n", pos)
                if nl < 0:
                    return None, buf
                assert buf[pos:pos + 1] == b"$"
                blen = int(buf[pos + 1:nl])
                start = nl + 2
                end = start + blen
                if end + 2 > len(buf):
                    return None, buf
                args.append(buf[start:end].decode())
                pos = end + 2
            return args, buf[pos:]

        plain_cmds = []

        def plain_peer(conn, _idx):
            buf = b""
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while True:
                    cmd, buf = read_resp_cmd(buf)
                    if cmd is None:
                        break
                    plain_cmds.append(cmd)
                    op = cmd[0].upper()
                    if op == "AUTH":
                        self.assertEqual(cmd, ["AUTH", "alice", "s3cr3t"])
                        conn.sendall(b"+OK\r\n")
                    elif op == "WATCH":
                        conn.sendall(b"+OK\r\n")
                    elif op == "MULTI":
                        conn.sendall(b"+OK\r\n")
                    elif op in ("SET", "INCR") and "MULTI" in [c[0] for c in plain_cmds] and "EXEC" not in [c[0] for c in plain_cmds[-2:]]:
                        # Inside exec_tx pipeline before EXEC reply is consumed
                        conn.sendall(b"+QUEUED\r\n")
                    elif op == "EXEC":
                        conn.sendall(b"*2\r\n+OK\r\n:11\r\n")
                    elif op == "PUBLISH":
                        conn.sendall(b":1\r\n")
                    elif op == "SUBSCRIBE":
                        conn.sendall(b"*3\r\n$9\r\nsubscribe\r\n$4\r\nnews\r\n:1\r\n")
                        conn.sendall(b"*3\r\n$7\r\nmessage\r\n$4\r\nnews\r\n$5\r\nhello\r\n")
                    elif op == "XADD":
                        conn.sendall(b"$5\r\n100-0\r\n")
                    elif op == "XLEN":
                        conn.sendall(b":2\r\n")
                    elif op == "XRANGE":
                        conn.sendall(b"*1\r\n*2\r\n$5\r\n100-0\r\n*2\r\n$1\r\nk\r\n$1\r\nv\r\n")
                    elif op in ("XREAD", "XREADGROUP"):
                        conn.sendall(b"*1\r\n*2\r\n$6\r\nmystrm\r\n*1\r\n*2\r\n$5\r\n100-0\r\n*2\r\n$1\r\na\r\n$1\r\n1\r\n")
                    elif op == "XGROUP":
                        conn.sendall(b"+OK\r\n")
                    elif op == "XACK":
                        conn.sendall(b":1\r\n")
                    elif op == "EVAL":
                        conn.sendall(b":99\r\n")
                    elif op == "SCRIPT" and cmd[1].upper() == "LOAD":
                        conn.sendall(b"$4\r\nsha1\r\n")
                    elif op == "SCRIPT" and cmd[1].upper() == "EXISTS":
                        conn.sendall(b"*2\r\n:1\r\n:0\r\n")
                    elif op == "EVALSHA":
                        conn.sendall(b"$3\r\nlua\r\n")
                    elif op in ("SCAN", "HSCAN", "SSCAN", "ZSCAN"):
                        conn.sendall(b"*2\r\n$1\r\n0\r\n*2\r\n$2\r\nk1\r\n$2\r\nk2\r\n")
                    elif op == "ZINCRBY":
                        conn.sendall(b"$3\r\n5.5\r\n")
                    elif op == "SINTER":
                        conn.sendall(b"*1\r\n$6\r\ncommon\r\n")
                    elif op == "BLPOP":
                        conn.sendall(b"$-1\r\n")
                    elif op == "PING":
                        conn.sendall(b"+PONG\r\n")
                    else:
                        conn.sendall(b"+OK\r\n")

        with tempfile.TemporaryDirectory(prefix="xu-redis-tls-") as td:
            td = Path(td)
            key = td / "key.pem"
            cert = td / "cert.pem"
            cfg = td / "openssl.cnf"
            cfg.write_text("[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n[dn]\nCN=localhost\n[v3]\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n")
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert), "-days", "1", "-config", str(cfg)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)

            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)
            tls_cmds = []
            tls_errs = []

            def serve_tls():
                try:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as conn:
                        buf = b""
                        while True:
                            chunk = conn.recv(4096)
                            if not chunk:
                                break
                            buf += chunk
                            while True:
                                cmd, buf = read_resp_cmd(buf)
                                if cmd is None:
                                    break
                                tls_cmds.append(cmd)
                                op = cmd[0].upper()
                                if op == "PING":
                                    conn.sendall(b"+PONG\r\n")
                                elif op == "GET":
                                    conn.sendall(b"$5\r\ntlsok\r\n")
                                else:
                                    conn.sendall(b"+OK\r\n")
                except Exception as exc:
                    tls_errs.append(exc)
                finally:
                    tls_listener.close()

            tls_thread = threading.Thread(target=serve_tls, daemon=True)
            tls_thread.start()

            source = f'''@main
#redis
#crypto/tls
#crypto/x509
#os
fn try_open_url(u string) bool {{
    _ := redis.open_url(u) >>> (err) {{ << false }}
    << true
}}
fn main() int {{
    u := redis.parse_url("rediss://alice:s3cr3t@localhost:{tls_port}/2")
    if !u.tls || u.username != "alice" || u.password != "s3cr3t" || u.db != 2 {{ << 1 }}

    // Verify open_url rejects rediss:// cleanly
    if try_open_url("rediss://localhost:{tls_port}") {{ << 2 }}

    pem := read_file("{cert}") >>> (err) {{ println(err.msg())
        << 3 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ println(err.msg())
        << 4 }}
    $tc := redis.open_tls_url_config("rediss://alice:s3cr3t@localhost:{tls_port}/2", tcfg) >>> (err) {{
        println(err.msg())
        << 5
    }}
    tping := tc.ping() >>> (err) {{ println(err.msg())
        << 6 }}
    tget := tc.get("k") >>> (err) {{ println(err.msg())
        << 6 }}
    if tping != "PONG" || tget != "tlsok" {{ << 6 }}
    _ := tc.close() >>> (err) {{ << 7 }}

    // Plain client tests for ACL + TX + Pub/Sub + Streams + Lua + SCAN
    $c := redis.open_auth_user(os.getenv("REDIS_EP"), "alice", "s3cr3t") >>> (err) {{
        println(err.msg())
        << 8
    }}
    w_res := c.watch(["k1"]) >>> (err) {{ << 9 }}
    if w_res != "OK" {{ << 9 }}
    $p := c.pipeline()
    p.set("k1", "v1")
    p.incr("cnt")
    txr := c.exec_tx($&p) >>> (err) {{ println(err.msg())
        << 10 }}
    txr1 := txr[1].as_int() >>> (err) {{ << 11 }}
    if txr.len != 2 || txr1 != 11 {{ << 11 }}

    if c.publish("news", "hi") >>> (err) {{ << 12 }} != 1 {{ << 12 }}
    if c.xadd("mystrm", "*", ["k", "v"]) >>> (err) {{ << 13 }} != "100-0" {{ << 13 }}
    if c.xadd_maxlen("mystrm", 10, true, "*", ["k", "v"]) >>> (err) {{ << 14 }} != "100-0" {{ << 14 }}
    if c.xlen("mystrm") >>> (err) {{ << 15 }} != 2 {{ << 15 }}
    xr := c.xrange("mystrm", "-", "+", 5) >>> (err) {{ << 16 }}
    if xr.len != 1 || xr[0].id != "100-0" || xr[0].fields[1] != "v" {{ << 16 }}
    xrs := c.xread(["mystrm"], ["0-0"], 1, -1) >>> (err) {{ << 17 }}
    if xrs.len != 1 || xrs[0].stream != "mystrm" {{ << 17 }}
    if c.xgroup_create("mystrm", "g1", "0", true) >>> (err) {{ << 18 }} != "OK" {{ << 18 }}
    xrg := c.xreadgroup("g1", "c1", ["mystrm"], [">"], 1, -1) >>> (err) {{ << 19 }}
    if xrg.len != 1 {{ << 19 }}
    if c.xack("mystrm", "g1", ["100-0"]) >>> (err) {{ << 20 }} != 1 {{ << 20 }}

    ev := c.eval("return 99", []string{{}}, []string{{}}) >>> (err) {{ << 21 }}
    evi := ev.as_int() >>> (err) {{ << 21 }}
    if evi != 99 {{ << 21 }}
    sha := c.script_load("return 'lua'") >>> (err) {{ << 22 }}
    if sha != "sha1" {{ << 22 }}
    ex := c.script_exists(["sha1", "nope"]) >>> (err) {{ << 23 }}
    if ex.len != 2 || !ex[0] || ex[1] {{ << 23 }}
    evs := c.evalsha(sha, []string{{}}, []string{{}}) >>> (err) {{ << 24 }}
    evss := evs.as_string() >>> (err) {{ << 24 }}
    if evss != "lua" {{ << 24 }}

    sc := c.scan("0", "k*", 10) >>> (err) {{ << 25 }}
    if sc.cursor != "0" || sc.items.len != 2 || sc.items[0] != "k1" {{ << 25 }}
    _ := c.hscan("h", "0", "*", 5) >>> (err) {{ << 25 }}
    _ := c.sscan("s", "0", "*", 5) >>> (err) {{ << 25 }}
    _ := c.zscan("z", "0", "*", 5) >>> (err) {{ << 25 }}
    if c.zincrby("z", 2.5, "m") >>> (err) {{ << 26 }} != "5.5" {{ << 26 }}
    si := c.sinter(["s1", "s2"]) >>> (err) {{ << 27 }}
    if si.len != 1 || si[0] != "common" {{ << 27 }}
    bl := c.blpop(["l"], 1) >>> (err) {{ << 28 }}
    if bl.len != 0 {{ << 28 }}

    subs := c.subscribe(["news"]) >>> (err) {{ << 29 }}
    if subs.len != 1 || subs[0].kind != "subscribe" || subs[0].count != 1 {{ << 29 }}
    msg := c.read_message() >>> (err) {{ << 30 }}
    if msg.kind != "message" || msg.channel != "news" || msg.payload != "hello" {{ << 30 }}
    _ := c.close()
    println("redis phase5a ok")
    << 0
}}
'''
            with tcp_server(plain_peer) as (ep, _):
                out = self.build_and_run(source, ["redis"], runtime_env={"REDIS_EP": ep})
                self.assertIn("redis phase5a ok", out)
            tls_thread.join(timeout=5)
            self.assertFalse(tls_errs, tls_errs)
            self.assertEqual(tls_cmds[0], ["AUTH", "alice", "s3cr3t"])
            self.assertEqual(tls_cmds[1], ["SELECT", "2"])

    def test_cassandra_phase5a_rows_prepare_paging_auth_batch(self):
        def frame(opcode: int, stream: int, body: bytes) -> bytes:
            return bytes([0x84, 0]) + struct.pack(">H", stream) + bytes([opcode]) + struct.pack(">I", len(body)) + body

        def read_frame(conn):
            hdr = exact(conn, 9)
            stream = struct.unpack(">H", hdr[2:4])[0]
            op = hdr[4]
            blen = struct.unpack(">I", hdr[5:9])[0]
            body = exact(conn, blen) if blen > 0 else b""
            return op, stream, body

        def cql_sstr(s: bytes) -> bytes:
            return struct.pack(">H", len(s)) + s

        def cql_bytes(b: bytes) -> bytes:
            return struct.pack(">I", len(b)) + b

        seen = {}

        def peer(conn, _idx):
            op, stream, _ = read_frame(conn)
            self.assertEqual(op, 1)  # STARTUP
            conn.sendall(frame(3, stream, cql_sstr(b"org.apache.cassandra.auth.PasswordAuthenticator")))

            op, stream, body = read_frame(conn)
            self.assertEqual(op, 15)  # AUTH_RESPONSE
            tok_len = struct.unpack(">I", body[:4])[0]
            self.assertEqual(body[4:4 + tok_len], b"\x00cassuser\x00casspass")
            conn.sendall(frame(16, stream, cql_bytes(b"")))  # AUTH_SUCCESS

            # USE demo;
            op, stream, _ = read_frame(conn)
            self.assertEqual(op, 7)
            conn.sendall(frame(8, stream, struct.pack(">I", 3) + cql_sstr(b"demo")))

            # Paged QUERY page 1
            op, stream, body = read_frame(conn)
            self.assertEqual(op, 7)
            cols_meta = (
                struct.pack(">II", 0x0003, 5)
                + cql_bytes(b"tok_2")
                + cql_sstr(b"demo") + cql_sstr(b"users")
                + cql_sstr(b"id") + struct.pack(">H", 9)
                + cql_sstr(b"name") + struct.pack(">H", 13)
                + cql_sstr(b"flag") + struct.pack(">H", 4)
                + cql_sstr(b"score") + struct.pack(">H", 7)
                + cql_sstr(b"raw") + struct.pack(">H", 3)
            )
            r1 = cql_bytes(struct.pack(">i", 1)) + cql_bytes(b"ada") + cql_bytes(b"\x01") + cql_bytes(struct.pack(">d", 9.5)) + cql_bytes(b"\xab\xcd")
            r2 = cql_bytes(struct.pack(">i", 2)) + struct.pack(">i", -1) + cql_bytes(b"\x00") + cql_bytes(struct.pack(">d", -1.25)) + struct.pack(">i", -1)
            conn.sendall(frame(8, stream, struct.pack(">I", 2) + cols_meta + struct.pack(">I", 2) + r1 + r2))

            # Paged QUERY page 2
            op, stream, body = read_frame(conn)
            self.assertEqual(op, 7)
            self.assertIn(b"tok_2", body)
            cols_meta2 = (
                struct.pack(">II", 0x0001, 1)
                + cql_sstr(b"demo") + cql_sstr(b"users")
                + cql_sstr(b"id") + struct.pack(">H", 9)
            )
            conn.sendall(frame(8, stream, struct.pack(">I", 2) + cols_meta2 + struct.pack(">I", 1) + cql_bytes(struct.pack(">i", 3))))

            # PREPARE
            op, stream, body = read_frame(conn)
            self.assertEqual(op, 9)
            bind_meta = (
                struct.pack(">III", 0x0001, 2, 1) + struct.pack(">H", 0)
                + cql_sstr(b"demo") + cql_sstr(b"users")
                + cql_sstr(b"id") + struct.pack(">H", 9)
                + cql_sstr(b"name") + struct.pack(">H", 13)
            )
            res_meta = (
                struct.pack(">II", 0x0001, 1)
                + cql_sstr(b"demo") + cql_sstr(b"users")
                + cql_sstr(b"name") + struct.pack(">H", 13)
            )
            conn.sendall(frame(8, stream, struct.pack(">I", 4) + cql_sstr(b"st_1") + bind_meta + res_meta))

            # EXECUTE prepared
            op, stream, body = read_frame(conn)
            self.assertEqual(op, 10)
            self.assertTrue(body.startswith(cql_sstr(b"st_1")))
            seen["exec_body"] = body
            conn.sendall(frame(8, stream, struct.pack(">I", 2) + res_meta + struct.pack(">I", 1) + cql_bytes(b"grace")))

            # BATCH
            op, stream, body = read_frame(conn)
            self.assertEqual(op, 13)
            self.assertEqual(body[0], 0)  # BATCH_LOGGED
            self.assertEqual(struct.unpack(">H", body[1:3])[0], 2)
            seen["batch_ok"] = True
            conn.sendall(frame(8, stream, struct.pack(">I", 1)))  # VOID

        source = '''@main
#cassandra
#os
fn main() int {
    p := cassandra.open_pool_auth(os.getenv("CASS_EP"), "demo", "cassuser", "casspass", 2)
    r1 := p.query_paged("SELECT id, name, flag, score, raw FROM users", cassandra.CONSISTENCY_QUORUM, 2, "") >>> (err) {
        println(err.msg())
        << 1
    }
    if !r1.has_more_pages || r1.paging_state != "tok_2" || r1.columns.len != 5 || r1.rows.len != 2 {
        << 2
    }
    if r1.rows[0][0] != "1" || r1.rows[0][1] != "ada" || r1.rows[0][2] != "true" || r1.rows[0][3] != "9.5" || r1.rows[0][4] != "0xabcd" {
        << 3
    }
    if !r1.row_nulls[1][1] || r1.rows[1][2] != "false" || !r1.row_nulls[1][4] {
        << 4
    }

    r2 := p.query_paged("SELECT id FROM users", cassandra.CONSISTENCY_QUORUM, 2, r1.paging_state) >>> (err) {
        println(err.msg())
        << 5
    }
    if r2.has_more_pages || r2.rows.len != 1 || r2.rows[0][0] != "3" { << 6 }

    prep_vals := [cassandra.val_int(7), cassandra.val_text("grace")]
    r3 := p.prepare_and_execute(
        "SELECT name FROM users WHERE id = ? AND name = ?",
        cassandra.CONSISTENCY_LOCAL_ONE,
        &prep_vals
    ) >>> (err) {
        println(err.msg())
        << 7
    }
    if r3.rows.len != 1 || r3.rows[0][0] != "grace" { << 8 }

    q1 := cassandra.BatchQuery{is_prepared: false, cql: "INSERT INTO users (id) VALUES (4)", stmt_id: "", values: []cassandra.QueryValue{}}
    q2 := cassandra.BatchQuery{is_prepared: true, cql: "", stmt_id: "st_1", values: [cassandra.val_int(8), cassandra.val_text("b")]}
    bqs := [q1, q2]
    bres := p.batch(cassandra.BATCH_LOGGED, &bqs, cassandra.CONSISTENCY_QUORUM) >>> (err) {
        println(err.msg())
        << 9
    }
    if bres != "VOID" { << 10 }
    p.close()
    println("cassandra phase5a ok")
    << 0
}
'''
        with tcp_server(peer) as (ep, _):
            out = self.build_and_run(source, ["cassandra"], runtime_env={"CASS_EP": ep})
            self.assertIn("cassandra phase5a ok", out)
        self.assertTrue(seen.get("batch_ok"))

    def test_mongodb_phase5a_scram_bson_crud_aggregate_cursor(self):
        def bdoc(fields: bytes) -> bytes:
            return struct.pack("<I", len(fields) + 5) + fields + b"\x00"

        def bstr(k: bytes, v: bytes) -> bytes:
            return b"\x02" + k + b"\x00" + struct.pack("<I", len(v) + 1) + v + b"\x00"

        def bi32(k: bytes, v: int) -> bytes:
            return b"\x10" + k + b"\x00" + struct.pack("<i", v)

        def bi64(k: bytes, v: int) -> bytes:
            return b"\x12" + k + b"\x00" + struct.pack("<q", v)

        def bbool(k: bytes, v: bool) -> bytes:
            return b"\x08" + k + b"\x00" + (b"\x01" if v else b"\x00")

        def bbin(k: bytes, v: bytes) -> bytes:
            return b"\x05" + k + b"\x00" + struct.pack("<I", len(v)) + b"\x00" + v

        def barr(k: bytes, docs: list) -> bytes:
            inner = b"".join(b"\x03" + str(i).encode() + b"\x00" + d for i, d in enumerate(docs))
            return b"\x04" + k + b"\x00" + bdoc(inner)

        def read_op_msg(conn):
            hdr = exact(conn, 16)
            length, req_id, _, op = struct.unpack("<IIII", hdr)
            self.assertEqual(op, 2013)
            body = exact(conn, length - 16)
            return req_id, body[5:]

        def send_op_msg(conn, resp_to: int, fields: bytes):
            body = b"\x00\x00\x00\x00\x00" + bdoc(fields)
            conn.sendall(struct.pack("<IIII", len(body) + 16, 500, resp_to, 2013) + body)

        def extract_bson_val(doc_bytes: bytes, key: bytes):
            off = 4
            while off < len(doc_bytes) - 1:
                t = doc_bytes[off]
                k_end = doc_bytes.index(0, off + 1)
                name = doc_bytes[off + 1:k_end]
                val_off = k_end + 1
                if t == 2:
                    n = struct.unpack("<I", doc_bytes[val_off:val_off + 4])[0]
                    val = doc_bytes[val_off + 4:val_off + 4 + n - 1]
                    off = val_off + 4 + n
                elif t in (3, 4):
                    n = struct.unpack("<I", doc_bytes[val_off:val_off + 4])[0]
                    val = doc_bytes[val_off:val_off + n]
                    off = val_off + n
                elif t == 5:
                    n = struct.unpack("<I", doc_bytes[val_off:val_off + 4])[0]
                    val = doc_bytes[val_off + 5:val_off + 5 + n]
                    off = val_off + 5 + n
                elif t == 16:
                    val = struct.unpack("<i", doc_bytes[val_off:val_off + 4])[0]
                    off = val_off + 4
                elif t == 18:
                    val = struct.unpack("<q", doc_bytes[val_off:val_off + 8])[0]
                    off = val_off + 8
                elif t == 8:
                    val = doc_bytes[val_off] != 0
                    off = val_off + 1
                else:
                    raise AssertionError(f"unexpected type {t}")
                if name == key:
                    return val
            return None

        ops_seen = []

        def peer(conn, conn_idx):
            salt = b"randomsalt123456"
            rounds = 32
            password = b"s3cr3t!"
            auth_cache = {}
            while True:
                try:
                    req_id, doc_bytes = read_op_msg(conn)
                except EOFError:
                    break
                if extract_bson_val(doc_bytes, b"hello") is not None:
                    send_op_msg(conn, req_id, bi32(b"ok", 1))
                elif extract_bson_val(doc_bytes, b"saslStart") is not None:
                    client_first = extract_bson_val(doc_bytes, b"payload").decode()
                    bare = client_first[3:]
                    cnonce = bare.split("r=", 1)[1]
                    snonce = cnonce + "srvnonce99"
                    server_first = f"r={snonce},s={base64.b64encode(salt).decode()},i={rounds}"
                    auth_cache["bare"] = bare
                    auth_cache["server_first"] = server_first
                    auth_cache["snonce"] = snonce
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + bi32(b"conversationId", 7) + bbool(b"done", False) + bbin(b"payload", server_first.encode()))
                elif extract_bson_val(doc_bytes, b"saslContinue") is not None:
                    client_final = extract_bson_val(doc_bytes, b"payload").decode()
                    without_p, p_part = client_final.rsplit(",p=", 1)
                    salted = hashlib.pbkdf2_hmac("sha256", password, salt, rounds)
                    ckey = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
                    skey_hash = hashlib.sha256(ckey).digest()
                    auth_msg = f"{auth_cache['bare']},{auth_cache['server_first']},{without_p}".encode()
                    csig = hmac.new(skey_hash, auth_msg, hashlib.sha256).digest()
                    expected_proof = base64.b64encode(bytes(a ^ b for a, b in zip(ckey, csig))).decode()
                    self.assertEqual(p_part, expected_proof)
                    server_key = hmac.new(salted, b"Server Key", hashlib.sha256).digest()
                    server_sig = base64.b64encode(hmac.new(server_key, auth_msg, hashlib.sha256).digest()).decode()
                    if conn_idx == 1:
                        server_sig = "AAAA"
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + bi32(b"conversationId", 7) + bbool(b"done", True) + bbin(b"payload", f"v={server_sig}".encode()))
                elif extract_bson_val(doc_bytes, b"insert") is not None:
                    ops_seen.append("insert")
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + bi32(b"n", 2))
                elif extract_bson_val(doc_bytes, b"find") is not None:
                    lim = extract_bson_val(doc_bytes, b"limit")
                    ops_seen.append("find_one" if lim == 1 else "find")
                    d1 = bdoc(bstr(b"name", b"a"))
                    if lim == 1:
                        cur = bdoc(bi64(b"id", 0) + bstr(b"ns", b"app.items") + barr(b"firstBatch", [d1]))
                    else:
                        cur = bdoc(bi64(b"id", 777) + bstr(b"ns", b"app.items") + barr(b"firstBatch", [d1]))
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + b"\x03cursor\x00" + cur)
                elif extract_bson_val(doc_bytes, b"getMore") is not None:
                    ops_seen.append("getMore")
                    d2 = bdoc(bstr(b"name", b"b"))
                    cur = bdoc(bi64(b"id", 0) + bstr(b"ns", b"app.items") + barr(b"nextBatch", [d2]))
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + b"\x03cursor\x00" + cur)
                elif extract_bson_val(doc_bytes, b"killCursors") is not None:
                    ops_seen.append("killCursors")
                    send_op_msg(conn, req_id, bi32(b"ok", 1))
                elif extract_bson_val(doc_bytes, b"update") is not None:
                    ops_seen.append("update")
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + bi32(b"n", 2) + bi32(b"nModified", 1))
                elif extract_bson_val(doc_bytes, b"delete") is not None:
                    ops_seen.append("delete")
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + bi32(b"n", 1))
                elif extract_bson_val(doc_bytes, b"count") is not None:
                    ops_seen.append("count")
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + bi32(b"n", 5))
                elif extract_bson_val(doc_bytes, b"aggregate") is not None:
                    ops_seen.append("aggregate")
                    d_agg = bdoc(bi32(b"total", 42))
                    cur = bdoc(bi64(b"id", 0) + bstr(b"ns", b"app.items") + barr(b"firstBatch", [d_agg]))
                    send_op_msg(conn, req_id, bi32(b"ok", 1) + b"\x03cursor\x00" + cur)
                else:
                    raise AssertionError(f"unhandled command: {doc_bytes!r}")

        source = '''@main
#mongodb
#os
fn try_connect_auth(ep string) bool {
    _ := mongodb.connect_auth(ep, "adminuser", "s3cr3t!", "admin") >>> (err) { << false }
    << true
}
fn main() int {
    // 1. BSON full types roundtrip
    raw_doc := mongodb.build_doc(
        mongodb.bson_double("pi", 3.25) +
        mongodb.bson_binary("bin", 0, "abc") +
        mongodb.bson_regex("re", "^a", "i") +
        mongodb.bson_null("nilv") +
        mongodb.bson_utc_datetime("ts", 1700000000000) +
        mongodb.bson_int64("big", 9000000000) +
        mongodb.bson_bool("flag", true)
    )
    if mongodb.find_bson_double(raw_doc + "", "pi") != 3.25 { << 1 }
    if mongodb.find_bson_binary(raw_doc + "", "bin") != "abc" { << 2 }
    if !mongodb.bson_has_field(raw_doc + "", "nilv") || !mongodb.find_bson_bool(raw_doc + "", "flag") { << 3 }
    if mongodb.find_bson_int64(raw_doc + "", "big") != 9000000000 { << 4 }

    // 2. SCRAM-SHA-256 authenticated pool + CRUD + cursor + aggregate
    pool := mongodb.open_pool_auth(os.getenv("MONGO_EP"), "adminuser", "s3cr3t!", "admin", 2)
    d1 := mongodb.build_doc(mongodb.bson_string("name", "a"))
    d2 := mongodb.build_doc(mongodb.bson_string("name", "b"))
    ins_n := pool.insert_many("app", "items", [d1, d2]) >>> (err) { println(err.msg())
        << 5 }
    if ins_n != 2 { << 5 }
    one := pool.find_one("app", "items", mongodb.bson_string("name", "a")) >>> (err) { println(err.msg())
        << 6 }
    if mongodb.find_bson_string(one, "name") != "a" { << 6 }

    $c := pool.get() >>> (err) { println(err.msg())
        << 7 }
    all := c.find_all("app", "items", "", 1) >>> (err) {
        println(err.msg())
        << 8
    }
    if all.len != 2 || mongodb.find_bson_string(all[0], "name") != "a" || mongodb.find_bson_string(all[1], "name") != "b" {
        << 9
    }
    _ := c.kill_cursors("app", "items", 777) >>> (err) { println(err.msg())
        << 9 }
    pool.put(c)

    ur := pool.update_many("app", "items", "", mongodb.bson_doc("$$set", mongodb.build_doc(mongodb.bson_int32("v", 1))), false) >>> (err) { println(err.msg())
        << 10 }
    if ur.matched != 2 || ur.modified != 1 { << 10 }
    del_n := pool.delete_one("app", "items", mongodb.bson_string("name", "a")) >>> (err) { println(err.msg())
        << 11 }
    if del_n != 1 { << 11 }
    cnt_n := pool.count_documents("app", "items", "") >>> (err) { println(err.msg())
        << 12 }
    if cnt_n != 5 { << 12 }
    ag := pool.aggregate("app", "items", [mongodb.bson_doc("$$match", mongodb.build_doc(""))], 10) >>> (err) { println(err.msg())
        << 13 }
    if ag.docs.len != 1 || mongodb.find_bson_int32(ag.docs[0], "total") != 42 { << 13 }
    pool.close()

    // 3. Wrong server signature must be rejected on second connection
    if try_connect_auth(os.getenv("MONGO_EP")) { << 14 }

    println("mongodb phase5a ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=2) as (ep, _):
            out = self.build_and_run(source, ["mongodb"], runtime_env={"MONGO_EP": ep})
            self.assertIn("mongodb phase5a ok", out)
        self.assertEqual(ops_seen, ["insert", "find_one", "find", "getMore", "killCursors", "update", "delete", "count", "aggregate"])


if __name__ == "__main__":
    unittest.main()

"""Phase 2-A hardening verification tests for non-AI Xu packages."""
import base64
import contextlib
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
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


class Phase2AHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runpy
        checker = runpy.run_path(str(PACKAGES / "scripts/check_product_compiler.py"))
        checker["main"]()

    def build_and_run(self, source: str, packages, runtime_env=None, timeout: int = 20):
        with tempfile.TemporaryDirectory(prefix="xu-phase2a-") as path:
            work = Path(path)
            for name in packages:
                source = source.replace(f"#{name}\n", f'{name} #"github.com/xulang-org/packages/{name}"\n')
            (work / "main.xu").write_text(source)
            (work / "xu.xun").write_text(
                f'module: phase2a_test\nversion: !ver 0.1.0\nrequire:\n  "github.com/xulang-org/packages": file:{PACKAGES}\n'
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

    def test_sqlite_concurrency_bulk_prepared_script_options_and_context(self):
        with tempfile.TemporaryDirectory(prefix="xu-sqlite-p2a-") as td:
            db_path = str(Path(td) / "stress.db")
            source = r'''@main
#sqlite
#database/sql
#database/sql/driver
#context
#os

fn worker(path string, tid int, ch chan string) {
    opts := sqlite.OpenOptions{
        read_only: false,
        busy_timeout_ms: 5000,
        wal_mode: true,
        foreign_keys: true,
        tx_mode: "immediate"
    }
    $db := sqlite.open_pool_with_options(path + "", 2, 1, opts)
    for i in 0:15 {
        id := 1000 + tid * 100 + i
        _ := db.exec("INSERT INTO children (id, parent_id, txt, raw) VALUES (?, ?, ?, ?)", id, 1, "row_" + str(id), [u8(tid & 255), u8(i & 255)]) >>> (err) {
            _ := db.close() >>> (_) { << }
            ch <- "worker exec err: " + err.msg()
            <<
        }
        r := db.query_row("SELECT txt FROM children WHERE id = ?", id)
        vals := r.take() >>> (err) {
            _ := db.close() >>> (_) { << }
            ch <- "worker query err: " + err.msg()
            <<
        }
        if vals.len != 1 || (vals[0] as string) != "row_" + str(id) {
            _ := db.close() >>> (_) { << }
            ch <- "worker value mismatch"
            <<
        }
    }
    _ := db.close() >>> (_) { << }
    ch <- ""
}

fn run(db_path string) int {
    opts := sqlite.OpenOptions{
        read_only: false,
        busy_timeout_ms: 5000,
        wal_mode: true,
        foreign_keys: true,
        tx_mode: "immediate"
    }
    conn := sqlite.open_conn(db_path + "", opts)
    script_err := conn.exec_script("CREATE TABLE parents (id INTEGER PRIMARY KEY); CREATE TABLE children (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parents(id), txt TEXT, raw BLOB); INSERT INTO parents VALUES (1);")
    if script_err.len > 0 {
        println("exec_script: " + script_err)
        << 1
    }

    dc := conn.dup()
    multi := dc.exec("SELECT 1; SELECT 2", []driver.NamedValue{})
    if multi.err.len == 0 {
        println("multi statement unexpectedly succeeded")
        << 2
    }
    fk_bad := dc.exec("INSERT INTO children VALUES (99999, 404, 'bad', X'00')", []driver.NamedValue{})
    if fk_bad.err.len == 0 {
        println("foreign_keys not enforced")
        << 3
    }

    // Prepared statement reuse across multiple executions and queries.
    stmt := dc.prepare("INSERT INTO children (id, parent_id, txt, raw) VALUES (?, 1, ?, ?)")
    for i in 1:6 {
        res := stmt.exec([
            driver.NamedValue{name: "", ordinal: 1, value: i},
            driver.NamedValue{name: "", ordinal: 2, value: "prep_" + str(i)},
            driver.NamedValue{name: "", ordinal: 3, value: [u8(i), u8(0), u8(i + 10)]}
        ])
        if res.err.len > 0 {
            println("stmt exec: " + res.err)
            << 4
        }
    }
    stmt.close()

    qstmt := dc.prepare("SELECT txt FROM children WHERE id = ?")
    for i in 1:6 {
        qr := qstmt.query([driver.NamedValue{name: "", ordinal: 1, value: i}])
        if qr.err.len > 0 || qr.cells.len != 1 || qr.cells[0] != "s:prep_" + str(i) {
            println("stmt query failed: " + qr.err)
            << 5
        }
    }
    qstmt.close()

    // Large string (64 KiB) + binary blob with embedded NULs via ffi.memcpy.
    $big_s := ""
    for i in 0:65536 {
        big_s.push_byte(65 + (i % 26))
    }
    $big_b := []u8{}
    for i in 0:4096 {
        if (i % 3) == 0 { big_b.push(u8(0)) }
        else if (i % 3) == 1 { big_b.push(u8(255)) }
        else { big_b.push(u8(i & 127)) }
    }
    $big_b2 := []u8{}
    for i in 0:4096 {
        if (i % 3) == 0 { big_b2.push(u8(0)) }
        else if (i % 3) == 1 { big_b2.push(u8(255)) }
        else { big_b2.push(u8(i & 127)) }
    }
    expected_y := driver.encode_value(big_b2)
    ins_big := dc.exec("INSERT INTO children (id, parent_id, txt, raw) VALUES (900, 1, ?, ?)", [
        driver.NamedValue{name: "", ordinal: 1, value: big_s + ""},
        driver.NamedValue{name: "", ordinal: 2, value: ~big_b}
    ])
    if ins_big.err.len > 0 {
        println("big insert: " + ins_big.err)
        << 6
    }
    got_big := dc.query("SELECT txt, raw FROM children WHERE id = 900", []driver.NamedValue{})
    if got_big.err.len > 0 || got_big.cells.len != 2 || got_big.cells[0] != "s:" + big_s {
        println("big text mismatch")
        << 7
    }
    if got_big.cells[1] != expected_y {
        println("big blob mismatch")
        << 8
    }

    // Immediate transaction mode works.
    tx := dc.begin()
    _ := dc.exec("INSERT INTO children VALUES (901, 1, 'tx', X'01')", []driver.NamedValue{})
    if tx.commit().len > 0 {
        println("immediate tx commit failed")
        << 9
    }
    conn.close_conn()

    // Concurrent goroutine stress on WAL file DB + sqlite_native mutex.
    done := chan string{cap: 4}
    for t in 0:4 {
        xu worker(db_path + "", t, done)
    }
    for _ in 0:4 {
        werr := <-done
        if werr.len > 0 {
            println(werr)
            << 10
        }
    }

    // Read-only rejection and pre-canceled context checks.
    ro := sqlite.open_conn(db_path + "", sqlite.OpenOptions{read_only: true, busy_timeout_ms: 5000, wal_mode: false, foreign_keys: true, tx_mode: ""})
    ro_dc := ro.dup()
    ro_res := ro_dc.exec("INSERT INTO parents VALUES (2)", []driver.NamedValue{})
    if ro_res.err.len == 0 {
        println("readonly allowed write")
        << 11
    }
    cnt_res := ro_dc.query("SELECT COUNT(*) FROM children", []driver.NamedValue{})
    if cnt_res.err.len > 0 || cnt_res.cells[0] != "i:67" {
        println("unexpected row count: " + cnt_res.err)
        << 12
    }
    $canc := context.with_cancel()
    canc.cancel()
    if ro_dc.reset_session(&canc.ctx).len == 0 {
        println("reset_session ignored canceled context")
        << 13
    }
    cstmt := ro_dc.prepare_context(&canc.ctx, "SELECT 1")
    cres := cstmt.query([]driver.NamedValue{})
    if cres.err.len == 0 {
        println("prepare_context ignored canceled context")
        << 14
    }
    cstmt.close()
    ro.close_conn()

    println("sqlite_phase2a_ok")
    << 0
}

fn main() {
    rc := run(os.getenv("TEST_DB_PATH"))
    if rc != 0 { <<< rc }
}
'''
            out = self.build_and_run(source, ["sqlite"], runtime_env={"TEST_DB_PATH": db_path}, timeout=30)
            self.assertIn("sqlite_phase2a_ok", out)

    def test_prometheus_shared_registry_histograms_summaries_exporter_and_push(self):
        captured = []

        def peer(peer_sock, _idx):
            raw = b""
            while b"\r\n\r\n" not in raw:
                chunk = peer_sock.recv(4096)
                if not chunk:
                    break
                raw += chunk
            head, body = raw.split(b"\r\n\r\n", 1)
            clen = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    clen = int(line.split(b":", 1)[1].strip())
            if len(body) < clen:
                body += exact(peer_sock, clen - len(body))
            captured.append((head.decode("utf-8"), body[:clen].decode("utf-8")))
            peer_sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

        with tcp_server(peer, accept_count=2) as (push_endpoint, _):
            with socket.socket() as probe_sock:
                probe_sock.bind(("127.0.0.1", 0))
                exporter_port = probe_sock.getsockname()[1]

            source = r'''@main
#prometheus
#net
#os
#strings

fn inc_worker(c prometheus.Counter, g prometheus.Gauge, done chan int) {
    $mc := c
    $mg := g
    for _ in 0:50 {
        mc.inc()
        mg.add(2.0)
    }
    done <- 1
}

fn run() int {
    $reg := prometheus.new_registry()
    $c := prometheus.new_counter("req_total", "Total\\requests\nline2")
    $g := prometheus.new_gauge("queue_depth", "Queue depth")
    $h := prometheus.new_histogram("lat_sec", "Latency", [0.1, 0.5, 1.0])
    $s := prometheus.new_summary("resp_bytes", "Size", prometheus.default_quantiles())

    // Register FIRST, then mutate AFTER registration (verifies shared channel state).
    reg.register_counter(c.dup())
    reg.register_gauge(g.dup())
    reg.register_histogram(h.dup())
    reg.register_summary(s.dup())

    c.inc_labels_f64([prometheus.Label{name: "z", value: "a\"b\\c\nd"}, prometheus.Label{name: "a", value: "1"}], 2.5)
    done := chan int{cap: 4}
    for _ in 0:4 {
        xu inc_worker(c.dup(), g.dup(), done)
    }
    for _ in 0:4 { _ := <-done }
    g.sub(50.0) // 4*50*2.0 - 50.0 = 350

    h.observe(0.05)
    h.observe(0.4)
    h.observe(2.0)

    s.observe(10.0)
    s.observe(20.0)
    s.observe(30.0)
    s.observe(40.0)
    s.observe(50.0)

    text := reg.gather()
    if !strings.contains(&text, "# HELP req_total Total\\\\requests\\nline2") {
        println("bad help escape:\n" + text)
        << 1
    }
    if !strings.contains(&text, "req_total{a=\"1\",z=\"a\\\"b\\\\c\\nd\"} 2.5") {
        println("bad sorted/escaped labels:\n" + text)
        << 2
    }
    if !strings.contains(&text, "req_total 200") {
        println("missing concurrent counter total:\n" + text)
        << 3
    }
    if !strings.contains(&text, "queue_depth 350") {
        println("missing gauge delta total:\n" + text)
        << 4
    }
    if !strings.contains(&text, "lat_sec_bucket{le=\"0.1\"} 1") ||
       !strings.contains(&text, "lat_sec_bucket{le=\"0.5\"} 2") ||
       !strings.contains(&text, "lat_sec_bucket{le=\"+Inf\"} 3") ||
       !strings.contains(&text, "lat_sec_count 3") {
        println("bad histogram:\n" + text)
        << 5
    }
    if !strings.contains(&text, "resp_bytes{quantile=\"0.5\"} 30") ||
       !strings.contains(&text, "resp_bytes_sum 150") ||
       !strings.contains(&text, "resp_bytes_count 5") {
        println("bad summary:\n" + text)
        << 6
    }

    http_resp := reg.metrics_http_response()
    if !strings.contains(&http_resp, "HTTP/1.1 200 OK") || !strings.contains(&http_resp, "req_total 200") {
        println("bad metrics_http_response")
        << 7
    }

    // Live serve_metrics_once x2 on loopback TCP.
    lfd := net.listen("127.0.0.1:" + os.getenv("EXPORTER_PORT")) >>> (err) {
        println("listen err: " + err.msg())
        << 8
    }
    println("EXPORTER_READY")
    _ := reg.serve_metrics_once(lfd) >>> (err) {
        println("serve1 err: " + err.msg())
        << 9
    }
    _ := reg.serve_metrics_once(lfd) >>> (err) {
        println("serve2 err: " + err.msg())
        << 10
    }
    net.conn_close(lfd) >>> (_) { << 13 }

    // Pushgateway PUT replace, DELETE, Auth, grouping labels.
    $pusher := prometheus.new_pusher(os.getenv("PUSH_ENDPOINT"), "my/job")
    pusher.set_auth_header("Bearer tok123")
    pusher.add_grouping_label("instance", "host/1")
    if !pusher.push_replace("up 1\n") {
        println("push_replace failed")
        << 11
    }
    if !pusher.delete_job() {
        println("delete_job failed")
        << 12
    }
    println("prom_phase2a_ok")
    << 0
}

fn main() {
    rc := run()
    if rc != 0 { <<< rc }
}
'''
            with tempfile.TemporaryDirectory(prefix="xu-prom-p2a-") as path:
                work = Path(path)
                src = source.replace("#prometheus\n", f'prometheus #"github.com/xulang-org/packages/prometheus"\n')
                (work / "main.xu").write_text(src)
                (work / "xu.xun").write_text(
                    f'module: phase2a_prom\nversion: !ver 0.1.0\nrequire:\n  "github.com/xulang-org/packages": file:{PACKAGES}\n'
                )
                exe = work / "probe"
                built = subprocess.run([str(XU), "build", str(work), "-o", str(exe)], cwd=REPO, env=compiler_env(work), capture_output=True, text=True, timeout=90)
                self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
                if os.uname().sysname == "Darwin":
                    subprocess.run(["codesign", "--force", "--sign", "-", str(exe)], check=True, capture_output=True)
                env = dict(os.environ, EXPORTER_PORT=str(exporter_port), PUSH_ENDPOINT=push_endpoint)
                proc = subprocess.Popen([str(exe)], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                conn1 = None
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    try:
                        conn1 = socket.create_connection(("127.0.0.1", exporter_port), timeout=5)
                        break
                    except OSError:
                        if proc.poll() is not None:
                            out, err = proc.communicate()
                            self.fail(f"exporter exited early: {out}{err}")
                        time.sleep(0.05)
                if conn1 is None:
                    proc.kill()
                    self.fail("timed out waiting for prometheus exporter port")
                with conn1 as s1:
                    s1.sendall(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    r1 = b""
                    while True:
                        c = s1.recv(4096)
                        if not c:
                            break
                        r1 += c
                self.assertIn(b"HTTP/1.1 200 OK", r1)
                self.assertIn(b"req_total 200", r1)

                with socket.create_connection(("127.0.0.1", exporter_port), timeout=5) as s2:
                    s2.sendall(b"GET /nope HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    r2 = b""
                    while True:
                        c = s2.recv(4096)
                        if not c:
                            break
                        r2 += c
                self.assertIn(b"HTTP/1.1 404 Not Found", r2)

                rest_out, stderr = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0, rest_out + stderr)
                self.assertIn("prom_phase2a_ok", rest_out)

        self.assertEqual(len(captured), 2)
        self.assertTrue(captured[0][0].startswith("PUT /metrics/job/my%2Fjob/instance/host%2F1 HTTP/1.1"))
        self.assertIn("Authorization: Bearer tok123", captured[0][0])
        self.assertEqual(captured[0][1], "up 1\n")
        self.assertTrue(captured[1][0].startswith("DELETE /metrics/job/my%2Fjob/instance/host%2F1 HTTP/1.1"))

    def test_s3_sigv4_multipart_presign_virtual_host_and_https_errors(self):
        requests_log = []

        def s3_peer(peer_sock, _idx):
            buf = b""
            while True:
                while b"\r\n\r\n" not in buf:
                    chunk = peer_sock.recv(4096)
                    if not chunk:
                        return
                    buf += chunk
                head_b, rest = buf.split(b"\r\n\r\n", 1)
                headers = {}
                lines = head_b.decode("utf-8").split("\r\n")
                req_line = lines[0]
                for ln in lines[1:]:
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                clen = int(headers.get("content-length", "0"))
                while len(rest) < clen:
                    chunk = peer_sock.recv(4096)
                    if not chunk:
                        break
                    rest += chunk
                body = rest[:clen].decode("utf-8")
                buf = rest[clen:]
                requests_log.append((req_line, headers, body))

                method, target, _ = req_line.split(" ", 2)
                if method == "PUT" and target == "/my-bucket" and len(body) > 0:
                    resp_body = b""
                    status = b"200 OK"
                elif method == "PUT" and target == "/us-bucket":
                    resp_body = b""
                    status = b"200 OK"
                elif method == "GET" and target == "/":
                    resp_body = b"<ListAllMyBucketsResult><Buckets><Bucket><Name>my-bucket</Name><CreationDate>2026-01-01</CreationDate></Bucket></Buckets></ListAllMyBucketsResult>"
                    status = b"200 OK"
                elif method == "PUT" and target.startswith("/my-bucket/dir/my%20file.txt") and "uploadId=" in target:
                    resp = b'HTTP/1.1 200 OK\r\nETag: "part-etag"\r\nContent-Length: 0\r\n\r\n'
                    peer_sock.sendall(resp)
                    continue
                elif method == "PUT" and target == "/my-bucket/dir/my%20file.txt":
                    resp_body = b""
                    status = b"200 OK"
                elif method == "HEAD" and target == "/my-bucket/dir/my%20file.txt":
                    resp = b'HTTP/1.1 200 OK\r\nContent-Length: 10\r\nETag: "abc123"\r\nContent-Type: text/plain\r\nLast-Modified: Wed, 01 Jan 2026 00:00:00 GMT\r\n\r\n'
                    peer_sock.sendall(resp)
                    continue
                elif method == "GET" and target == "/my-bucket/dir/my%20file.txt":
                    resp_body = b"01234"
                    status = b"206 Partial Content"
                elif method == "GET" and target.startswith("/my-bucket?"):
                    resp_body = (
                        b"<ListBucketResult><IsTruncated>true</IsTruncated>"
                        b"<NextContinuationToken>tok-2</NextContinuationToken>"
                        b"<Contents><Key>dir/my file.txt</Key><Size>10</Size><ETag>\"abc\"</ETag><LastModified>2026</LastModified></Contents>"
                        b"<CommonPrefixes><Prefix>dir/sub/</Prefix></CommonPrefixes>"
                        b"</ListBucketResult>"
                    )
                    status = b"200 OK"
                elif method == "PUT" and target == "/my-bucket/copied.txt":
                    resp_body = b"<CopyObjectResult><ETag>\"copy-etag\"</ETag></CopyObjectResult>"
                    status = b"200 OK"
                elif method == "POST" and target == "/my-bucket?delete=":
                    resp_body = b"<DeleteResult></DeleteResult>"
                    status = b"200 OK"
                elif method == "POST" and target == "/my-bucket/dir/my%20file.txt?uploads=":
                    resp_body = b"<InitiateMultipartUploadResult><UploadId>up-99</UploadId></InitiateMultipartUploadResult>"
                    status = b"200 OK"
                elif method == "POST" and "uploadId=up-99" in target:
                    resp_body = b"<CompleteMultipartUploadResult><ETag>\"final-etag\"</ETag></CompleteMultipartUploadResult>"
                    status = b"200 OK"
                elif method == "DELETE" and "uploadId=up-abort" in target:
                    resp_body = b""
                    status = b"204 No Content"
                else:
                    resp_body = b"<Error><Code>Unknown</Code></Error>"
                    status = b"400 Bad Request"

                peer_sock.sendall(
                    b"HTTP/1.1 " + status + b"\r\nContent-Length: " + str(len(resp_body)).encode() + b"\r\n\r\n" + resp_body
                )

        with tcp_server(s3_peer, accept_count=20) as (endpoint, _):
            source = r'''@main
#s3
#os
#strings

fn fail_s3_https() bool {
    p := s3.new_pool("https://127.0.0.1:1", "AKIA", "SECRET", "us-east-1", 1)
    _ := p.make_bucket("b") >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn run(ep string) int {
    $eu := s3.new_client(ep + "", "AKIA", "SECRET", "eu-west-1")
    eu.set_session_token("STS_TOK")
    _ := eu.make_bucket("my-bucket") >>>

    $us := s3.new_client(ep + "", "AKIA", "SECRET", "us-east-1")
    _ := us.make_bucket("us-bucket") >>>

    buckets := eu.list_buckets() >>>
    if buckets.len != 1 || buckets[0].name != "my-bucket" {
        println("bad list_buckets")
        << 1
    }

    _ := eu.put_object("my-bucket", "dir/my file.txt", "0123456789", "text/plain") >>>
    info := eu.head_object("my-bucket", "dir/my file.txt") >>>
    if info.size != 10 || info.etag != "\"abc123\"" || info.content_type != "text/plain" {
        println("bad head_object")
        << 2
    }
    rng := eu.get_object_range("my-bucket", "dir/my file.txt", 0, 4) >>>
    if rng != "01234" {
        println("bad get_object_range")
        << 3
    }

    listed := eu.list_objects_v2("my-bucket", "dir/a b", "/", "", 10) >>>
    if !listed.is_truncated || listed.next_continuation_token != "tok-2" ||
       listed.objects.len != 1 || listed.objects[0].key != "dir/my file.txt" ||
       listed.common_prefixes.len != 1 || listed.common_prefixes[0] != "dir/sub/" {
        println("bad list_objects_v2")
        << 4
    }

    cetag := eu.copy_object("my-bucket", "dir/my file.txt", "my-bucket", "copied.txt") >>>
    if cetag != "\"copy-etag\"" {
        println("bad copy_object")
        << 5
    }

    dcnt := eu.delete_objects("my-bucket", ["a", "b"]) >>>
    if dcnt != 2 {
        println("bad delete_objects")
        << 6
    }

    uid := eu.create_multipart_upload("my-bucket", "dir/my file.txt", "text/plain") >>>
    if uid != "up-99" { << 7 }
    et1 := eu.upload_part("my-bucket", "dir/my file.txt", uid + "", 1, "hello") >>>
    et2 := eu.upload_part("my-bucket", "dir/my file.txt", uid + "", 2, "world") >>>
    final_et := eu.complete_multipart_upload("my-bucket", "dir/my file.txt", uid + "", [
        s3.CompletedPart{part_number: 1, etag: et1},
        s3.CompletedPart{part_number: 2, etag: et2}
    ]) >>>
    if final_et != "\"final-etag\"" { << 8 }
    _ := eu.abort_multipart_upload("my-bucket", "dir/my file.txt", "up-abort") >>>

    $vh := s3.new_client("https://s3.example.com:443", "AKIA", "SECRET", "us-west-2")
    vh.set_session_token("TOK/1")
    vh.set_virtual_host(true)
    pget := vh.presign_get_url("bkt", "k 1.txt", 300)
    pput := vh.presign_put_url("bkt", "k 1.txt", 300)
    if !strings.contains(&pget, "https://bkt.s3.example.com/k%201.txt?") ||
       strings.contains(&pget, ":443") ||
       !strings.contains(&pget, "X-Amz-Algorithm=AWS4-HMAC-SHA256") ||
       !strings.contains(&pget, "X-Amz-Security-Token=TOK%2F1") ||
       !strings.contains(&pget, "X-Amz-Signature=") ||
       !strings.contains(&pput, "X-Amz-SignedHeaders=host") {
        println("bad presign url: " + pget)
        << 9
    }

    // HTTPS error propagation on Pool (must not silently return 0).
    if !fail_s3_https() {
        println("https s3 pool swallowed make_bucket error")
        << 10
    }

    println("s3_phase2a_ok")
    << 0
}

fn main() {
    _ := run(os.getenv("S3_EP")) >>> (err) {
        eprintln(err.msg())
        <<< 1
    }
}
'''
            out = self.build_and_run(source, ["s3"], runtime_env={"S3_EP": endpoint})
            self.assertIn("s3_phase2a_ok", out)

        # Verify request details: LocationConstraint, no double encoding, Content-MD5, STS header.
        self.assertIn("<LocationConstraint>eu-west-1</LocationConstraint>", requests_log[0][2])
        self.assertEqual(requests_log[0][1].get("x-amz-security-token"), "STS_TOK")
        self.assertEqual(requests_log[1][2], "")
        list_req_line = next(line for line, _, _ in requests_log if line.startswith("GET /my-bucket?"))
        self.assertIn("prefix=dir%2Fa%20b", list_req_line)
        self.assertNotIn("%252F", list_req_line)
        self.assertNotIn("%2520", list_req_line)
        del_req = next((hdrs, body) for line, hdrs, body in requests_log if line.startswith("POST /my-bucket?delete"))
        expected_md5 = base64.b64encode(hashlib.md5(del_req[1].encode("utf-8")).digest()).decode("ascii")
        self.assertEqual(del_req[0].get("content-md5"), expected_md5)

    def test_mysql_caching_sha2_rsa_oaep_datetime_tx_isolation_and_sqlstate(self):
        with tempfile.TemporaryDirectory(prefix="xu-mysql-p2a-") as td:
            td_path = Path(td)
            priv_pem = td_path / "priv.pem"
            pub_pem = td_path / "pub.pem"
            subprocess.run(["openssl", "genrsa", "-out", str(priv_pem), "2048"], check=True, capture_output=True)
            subprocess.run(["openssl", "rsa", "-in", str(priv_pem), "-pubout", "-out", str(pub_pem)], check=True, capture_output=True)
            pub_bytes = pub_pem.read_bytes()

            captured = {"sql": [], "decrypted_ok": 0}
            scramble1 = b"12345678"
            scramble2 = b"abcdefghijkl"
            full_scramble = scramble1 + scramble2  # 20 bytes

            def mysql_pkt(seq: int, payload: bytes) -> bytes:
                n = len(payload)
                return bytes((n & 255, (n >> 8) & 255, (n >> 16) & 255, seq & 255)) + payload

            def recv_pkt(conn):
                hdr = exact(conn, 4)
                plen = hdr[0] | (hdr[1] << 8) | (hdr[2] << 16)
                return hdr[3], exact(conn, plen)

            def greeting_pkt():
                return (
                    b"\x0a8.0.36-test\x00"
                    + struct.pack("<I", 1)
                    + scramble1 + b"\x00"
                    + struct.pack("<H", 0x8201)
                    + b"\x2d\x00\x00"
                    + struct.pack("<H", 0x0008)
                    + b"\x15"
                    + b"\x00" * 10
                    + scramble2 + b"\x00"
                    + b"caching_sha2_password\x00"
                )

            def handle_conn(conn, idx: int):
                conn.sendall(mysql_pkt(0, greeting_pkt()))
                seq, hs = recv_pkt(conn)
                if idx == 0:
                    # Fast auth (0x01 0x03) -> OK
                    conn.sendall(mysql_pkt(seq + 1, b"\x01\x03"))
                    conn.sendall(mysql_pkt(seq + 2, b"\x00\x00\x00"))
                else:
                    # Plaintext full auth (0x01 0x04 -> client 0x02 -> pub_pem -> OAEP password)
                    conn.sendall(mysql_pkt(seq + 1, b"\x01\x04"))
                    seq2, pub_req = recv_pkt(conn)
                    self.assertEqual(pub_req, b"\x02")
                    conn.sendall(mysql_pkt(seq2 + 1, b"\x01" + pub_bytes))
                    seq3, cipher = recv_pkt(conn)
                    dec = subprocess.run(
                        ["openssl", "pkeyutl", "-decrypt", "-inkey", str(priv_pem),
                         "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha1"],
                        input=cipher,
                        capture_output=True,
                        check=True,
                    ).stdout
                    plain_bytes = bytes(b ^ full_scramble[i % len(full_scramble)] for i, b in enumerate(dec))
                    self.assertEqual(plain_bytes, b"s3cr3t!\x00")
                    captured["decrypted_ok"] += 1
                    conn.sendall(mysql_pkt(seq3 + 1, b"\x00\x00\x00"))

                while True:
                    try:
                        _, body = recv_pkt(conn)
                    except EOFError:
                        break
                    if not body or body[0] == 1:
                        break
                    if body[0] == 14:
                        conn.sendall(mysql_pkt(1, b"\x00\x00\x00"))
                        continue
                    sql_text = body[1:].decode("utf-8")
                    captured["sql"].append(sql_text)
                    if "ERR1062" in sql_text:
                        err_pkt = b"\xff" + struct.pack("<H", 1062) + b"#23000Duplicate entry"
                        conn.sendall(mysql_pkt(1, err_pkt))
                    else:
                        conn.sendall(mysql_pkt(1, b"\x00\x00\x00"))

            with tcp_server(handle_conn, accept_count=2) as (endpoint, stats):
                source = r'''@main
#mysql
#database/sql/driver
#time
#os
#strings

fn run(ep string) int {
    // 1. caching_sha2_password fast auth
    c1 := mysql.open("mysql://u1:s3cr3t!@" + ep + "/db?tls=false")
    if c1.ping().len > 0 {
        println("fast auth ping failed: " + c1.ping())
        << 1
    }
    _ := c1.close()

    // 2. caching_sha2_password RSA-OAEP full auth + DATETIME + TX isolation + SQLSTATE
    c2 := mysql.open("mysql://u2:s3cr3t!@" + ep + "/db?tls=false")
    tm := time.unix(1700000000, 0)
    r1 := c2.exec("INSERT INTO ev VALUES (?)", [driver.NamedValue{name: "", ordinal: 1, value: tm}])
    if r1.err.len > 0 {
        println("datetime exec err: " + r1.err)
        << 2
    }

    tx := c2.begin_tx(2, false)
    _ := c2.exec("INSERT INTO ev VALUES ('x')", []driver.NamedValue{})
    if tx.commit().len > 0 {
        println("tx commit failed")
        << 3
    }

    bad_tx := c2.begin_tx(99, false)
    if bad_tx.commit().len == 0 || bad_tx.rollback().len == 0 {
        println("invalid iso tx did not fail")
        << 4
    }

    dup := c2.exec("ERR1062", []driver.NamedValue{})
    if !strings.contains(&dup.err, "1062") || !strings.contains(&dup.err, "23000") {
        println("missing sqlstate/code: " + dup.err)
        << 5
    }

    _ := c2.close()
    println("mysql_phase2a_ok")
    << 0
}

fn main() {
    rc := run(os.getenv("MYSQL_EP"))
    if rc != 0 { <<< rc }
}
'''
                out = self.build_and_run(source, ["mysql"], runtime_env={"MYSQL_EP": endpoint})
                self.assertIn("mysql_phase2a_ok", out)
            self.assertEqual(stats["connections"], 2)
            self.assertEqual(captured["decrypted_ok"], 1)
            # Check YYYY-MM-DD HH:MM:SS format (date-time without Unix integer)
            dt_sql = next(s for s in captured["sql"] if s.startswith("INSERT INTO ev VALUES ('2023-"))
            self.assertRegex(dt_sql, r"^INSERT INTO ev VALUES \('\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}'\)$")
            self.assertIn("SET TRANSACTION ISOLATION LEVEL READ COMMITTED", captured["sql"])
            self.assertIn("START TRANSACTION", captured["sql"])

    def test_vulkan_descriptor_free_and_cuda_parallel_launch_hooks(self):
        from tests.test_v118_gpu_backends import CUDA_MOCK_C, VULKAN_MOCK_C

        extra_vk = r'''
static int vk_live_dsets = 0;
static int vk_free_dset_calls = 0;
static int vk_free_cb_calls = 0;
static int vk_limit_hit = 0;
'''
        vk_src = VULKAN_MOCK_C
        # Inject strict pool limit & free tracking into VULKAN_MOCK_C
        vk_src = vk_src.replace(
            "typedef struct {\n    MockBuf *bufs[8];\n} MockDescSet;",
            "typedef struct {\n    MockBuf *bufs[8];\n} MockDescSet;\n" + extra_vk,
        )
        vk_src = vk_src.replace(
            "int vkAllocateDescriptorSets(void *dev, const void *ai, uint64_t *sets) {\n    (void)dev; (void)ai;\n    sets[0] = (uint64_t)(uintptr_t)calloc(1, sizeof(MockDescSet));\n    return 0;\n}",
            "int vkAllocateDescriptorSets(void *dev, const void *ai, uint64_t *sets) {\n"
            "    (void)dev; (void)ai;\n"
            "    if (vk_live_dsets >= 16) { vk_limit_hit = 1; return -1000069000; }\n"
            "    vk_live_dsets++;\n"
            "    sets[0] = (uint64_t)(uintptr_t)calloc(1, sizeof(MockDescSet));\n"
            "    return 0;\n"
            "}\n"
            "int vkFreeDescriptorSets(void *dev, uint64_t pool, uint32_t cnt, const uint64_t *sets) {\n"
            "    (void)dev; (void)pool;\n"
            "    for (uint32_t i = 0; i < cnt; ++i) { if (sets[i]) { free((void*)(uintptr_t)sets[i]); if (vk_live_dsets > 0) vk_live_dsets--; vk_free_dset_calls++; } }\n"
            "    return 0;\n"
            "}\n"
            "void vkFreeCommandBuffers(void *dev, uint64_t cp, uint32_t cnt, void **cmds) {\n"
            "    (void)dev; (void)cp;\n"
            "    for (uint32_t i = 0; i < cnt; ++i) { if (cmds[i]) { free(cmds[i]); vk_free_cb_calls++; } }\n"
            "}",
        )
        # Do NOT double-free cb/dset inside vkQueueSubmit since vkFreeDescriptorSets/vkFreeCommandBuffers handle it!
        vk_src = vk_src.replace("        free(cb->dset);\n        free(cb);\n", "")
        vk_src = vk_src.replace(
            "void vkDestroyInstance(void *inst, const void *al) { (void)al; free(inst); }",
            "static void dump_vk_stats(void) {\n"
            "    const char *p = getenv(\"VK_STATS_PATH\");\n"
            "    if (!p) return;\n"
            "    FILE *f = fopen(p, \"w\");\n"
            "    if (f) { fprintf(f, \"%d,%d,%d,%d\\n\", vk_free_dset_calls, vk_free_cb_calls, vk_live_dsets, vk_limit_hit); fclose(f); }\n"
            "}\n"
            "void vkDestroyInstance(void *inst, const void *al) { (void)al; dump_vk_stats(); free(inst); }",
        )

        cu_src = CUDA_MOCK_C.replace(
            "int cuInit(unsigned int flags) { (void)flags; return 0; }",
            "static int cu_seen_nopts = -1;\n"
            "static unsigned int cu_rmsnorm_bx = 0;\n"
            "static unsigned int cu_softmax_bx = 0;\n"
            "static unsigned int cu_custom_smem = 0;\n"
            "int cuInit(unsigned int flags) { (void)flags; return 0; }",
        )
        cu_src = cu_src.replace(
            "int nvrtcCompileProgram(void *prog, int nopts, const char **opts) {",
            "int nvrtcCompileProgram(void *prog, int nopts, const char **opts) {\n"
            "    if (nopts > cu_seen_nopts) cu_seen_nopts = nopts;\n",
        )
        cu_src = cu_src.replace(
            "    } else if (op == 4) { // rmsnorm",
            "    } else if (op == 4) { // rmsnorm\n        cu_rmsnorm_bx = bx; if (smem > cu_custom_smem) cu_custom_smem = smem;",
        )
        cu_src = cu_src.replace(
            "    } else if (op == 5) { // softmax",
            "    } else if (op == 5) { // softmax\n        cu_softmax_bx = bx;\n        if (smem > cu_custom_smem) cu_custom_smem = smem;",
        )
        cu_src = cu_src.replace(
            "    } else if (op == 3) { // scale\n",
            "    } else if (op == 3) { // scale\n        if (smem > cu_custom_smem) cu_custom_smem = smem;\n",
        )
        cu_src = cu_src.replace(
            "int cuCtxDestroy_v2(void *ctx) { free(ctx); return 0; }",
            "static void dump_cu_stats(void) {\n"
            "    const char *p = getenv(\"CU_STATS_PATH\");\n"
            "    if (!p) return;\n"
            "    FILE *f = fopen(p, \"w\");\n"
            "    if (f) { fprintf(f, \"%d,%u,%u,%u\\n\", cu_seen_nopts, cu_rmsnorm_bx, cu_softmax_bx, cu_custom_smem); fclose(f); }\n"
            "}\n"
            "int cuCtxDestroy_v2(void *ctx) { dump_cu_stats(); free(ctx); return 0; }",
        )

        with tempfile.TemporaryDirectory(prefix="xu-gpu-p2a-") as td:
            work = Path(td)
            vk_c = work / "vk_mock.c"
            vk_so = work / "libvk_mock.dylib"
            cu_c = work / "cu_mock.c"
            cu_so = work / "libcu_mock.dylib"
            vk_stats = work / "vk_stats.txt"
            cu_stats = work / "cu_stats.txt"
            vk_c.write_text(vk_src)
            cu_c.write_text(cu_src)
            subprocess.run(["clang", "-shared", "-fPIC", "-O2", str(vk_c), "-o", str(vk_so)], check=True)
            subprocess.run(["clang", "-shared", "-fPIC", "-O2", str(cu_c), "-o", str(cu_so), "-lm"], check=True)

            src = r'''@main
#math
vulkan #"github.com/xulang-org/packages/vulkan_native"
cuda #"github.com/xulang-org/packages/cuda_native"

fn run() int {
    $vd := vulkan.open(0) >>>
    $va := vd.create_f32_buffer(8) >>>
    $vb := vd.create_f32_buffer(8) >>>
    $vc := vd.create_f32_buffer(8) >>>
    $bits := []int{}
    for i in 0:8 { bits.push(math.float32_bits(f64(i + 1))) }
    _ := va.write_f32_bits(&bits) >>>
    _ := vb.write_f32_bits(&bits) >>>
    for _ in 0:100 {
        _ := vd.add_f32($&vc, &va, &vb, 8) >>>
    }
    got := vc.read_f32_bits() >>>
    if math.abs(math.float32_from_bits(got[0]) - 2.0) > 1.0e-5 { << 1 }
    _ := vc.close()
    _ := vb.close()
    _ := va.close()
    _ := vd.close()

    ptx := cuda.compile_ptx_opts(cuda.llm_kernels_source(), "custom.cu", &["--use_fast_math", "-arch=sm_89"]) >>>
    $cd := cuda.open(0) >>>
    $mod := cd.load_module_ptx(ptx) >>>
    fn_scale := mod.get_function("xu_scale_f32") >>>
    $ca := cd.alloc_f32(8) >>>
    $cb := cd.alloc_f32(8) >>>
    $cw := cd.alloc_f32(8) >>>
    _ := ca.write_f32_bits(&bits) >>>
    _ := cw.write_f32_bits(&bits) >>>
    _ := cd.rmsnorm_f32($&cb, &ca, &cw, 1, 8, 1.0e-5) >>>
    _ := cd.softmax_f32($&cb, &ca, 1, 8) >>>
    _ := cd.launch_kernel(&fn_scale, 1, 1, 1, 8, 1, 1, 1024, &[0, 0, 1, 1], &[int(ca.dptr), int(cb.dptr), 8, math.float32_bits(2.0)]) >>>
    _ := cb.close()
    _ := cw.close()
    _ := ca.close()
    _ := mod.close()
    _ := cd.close()
    println("gpu_phase2a_ok")
    << 0
}

fn main() {
    rc := run() >>> (err) {
        eprintln(err.msg())
        <<< 1
    }
    if rc != 0 { <<< rc }
}
'''
            out = self.build_and_run(
                src, [],
                runtime_env={
                    "XU_VULKAN_LIBRARY": str(vk_so),
                    "XU_CUDA_LIBRARY": str(cu_so),
                    "XU_NVRTC_LIBRARY": str(cu_so),
                    "XU_CUBLAS_LIBRARY": str(cu_so),
                    "VK_STATS_PATH": str(vk_stats),
                    "CU_STATS_PATH": str(cu_stats),
                },
            )
            self.assertIn("gpu_phase2a_ok", out)
            vk_vals = [int(x) for x in vk_stats.read_text().strip().split(",")]
            self.assertEqual(vk_vals, [100, 100, 0, 0], f"unexpected vulkan stats: {vk_vals}")
            cu_vals = [int(x) for x in cu_stats.read_text().strip().split(",")]
            self.assertEqual(cu_vals, [2, 256, 256, 1024], f"unexpected cuda stats: {cu_vals}")

    def test_cross_driver_pools_error_discard_kafka_retry_and_https_propagation(self):
        # 1. Redis: auth failure closes fd; dirty buf discards conn on put.
        redis_events = []

        def redis_peer(conn, idx):
            if idx == 0:
                conn.recv(4096)  # AUTH bad
                conn.sendall(b"-ERR invalid password\r\n")
                tail = conn.recv(4096)
                redis_events.append(("auth_eof", tail == b""))
            else:
                conn.recv(4096)  # PING or command
                conn.sendall(b"+PONG\r\n")
                # Wait briefly to see if socket closed after put(c) with c.buf != ""
                conn.settimeout(1.0)
                try:
                    t = conn.recv(4096)
                    redis_events.append(("dirty_closed", t == b""))
                except socket.timeout:
                    redis_events.append(("dirty_closed", False))

        with tcp_server(redis_peer, accept_count=3) as (redis_ep, redis_stats):
            # 2. Kafka: produce_key_value retries transient err code 6 and succeeds on attempt 2.
            kafka_calls = []

            def kafka_reply(corr_id: int, payload: bytes) -> bytes:
                pkt = struct.pack(">i", corr_id) + payload
                return struct.pack(">i", len(pkt)) + pkt

            def kafka_peer(conn, idx):
                produce_attempt = 0
                while True:
                    try:
                        hdr = exact(conn, 4)
                    except EOFError:
                        break
                    rlen = struct.unpack(">i", hdr)[0]
                    req = exact(conn, rlen)
                    api_key, _, corr_id = struct.unpack(">hhi", req[:8])
                    kafka_calls.append((idx, api_key))
                    if api_key == 3:  # Metadata
                        conn.sendall(kafka_reply(corr_id, b"\x00\x00\x00\x01ok"))
                    elif api_key == 0:  # Produce
                        produce_attempt += 1
                        if idx == 0 and produce_attempt == 1:
                            # err_code=6 (NotLeaderOrFollower) -> triggers retry (`->` instead of `<-`)
                            t = b"tp"
                            p = struct.pack(">ih", len(t), 0)  # wait: encode_string uses i16 len
                            body = (
                                struct.pack(">ih", 1, len(t)) + t
                                + struct.pack(">iihq", 1, 0, 6, 0)
                            )
                            conn.sendall(kafka_reply(corr_id, body))
                        elif idx == 0:
                            t = b"tp"
                            body = (
                                struct.pack(">ih", 1, len(t)) + t
                                + struct.pack(">iihq", 1, 0, 0, 77)
                            )
                            conn.sendall(kafka_reply(corr_id, body))
                        elif idx == 1:
                            # Broken socket on first pool produce -> pool discards socket
                            return
                        else:
                            t = b"tp"
                            body = (
                                struct.pack(">ih", 1, len(t)) + t
                                + struct.pack(">iihq", 1, 0, 0, 88)
                            )
                            conn.sendall(kafka_reply(corr_id, body))
                    else:
                        if idx == 1:
                            # Close cleanly on Fetch so kp.fetch fails immediately
                            return
                        return

            with tcp_server(kafka_peer, accept_count=4) as (kafka_ep, kafka_stats):
                # 3. NATS, MQTT, MongoDB, RabbitMQ pool error discard & retry
                def nats_peer(conn, idx):
                    conn.sendall(b'INFO {"server_id":"S1","version":"2.10"}\r\n')
                    buf = b""
                    while b"PING\r\n" not in buf:
                        c = conn.recv(4096)
                        if not c:
                            return
                        buf += c
                    if idx == 0:
                        # Fail handshake on idx 0, then succeed on idx 1
                        conn.sendall(b"-ERR 'bad'\r\n")
                        return
                    conn.sendall(b"PONG\r\n")
                    while b"\r\nmsg2\r\n" not in buf:
                        c = conn.recv(4096)
                        if not c:
                            return
                        buf += c

                def mqtt_peer(conn, idx):
                    conn.recv(4096)  # CONNECT
                    conn.sendall(b"\x20\x02\x00\x00")
                    if idx == 0:
                        conn.recv(4096)  # PUBLISH -> close without PUBACK -> error -> discard
                        return
                    pkt = conn.recv(4096)
                    # Fixed header(1) + varlen(1..4) + topic_len(2) + topic + pid(2)
                    pos = 1
                    while pos < len(pkt) and (pkt[pos] & 0x80) != 0:
                        pos += 1
                    pos += 1
                    tlen = struct.unpack(">H", pkt[pos:pos + 2])[0]
                    pid_bytes = pkt[pos + 2 + tlen:pos + 2 + tlen + 2]
                    conn.sendall(b"\x40\x02" + pid_bytes)

                def mongo_peer(conn, idx):
                    doc_body = b"\x01ok\x00" + struct.pack("<d", 1.0) + b"\x00"
                    doc = struct.pack("<i", 4 + len(doc_body)) + doc_body
                    while True:
                        try:
                            hdr = exact(conn, 16)
                        except EOFError:
                            break
                        mlen, req_id, _, _ = struct.unpack("<iiii", hdr)
                        exact(conn, mlen - 16)
                        if idx == 0:
                            return  # force EOF -> connect/hello error -> discard
                        section = b"\x00" + doc
                        payload = struct.pack("<i", 0) + section
                        reply_hdr = struct.pack("<iiii", 16 + len(payload), 99, req_id, 2013)
                        conn.sendall(reply_hdr + payload)

                def rmq_peer(conn, idx):
                    def amqp_frame(ftype, ch, payload):
                        return struct.pack(">BHI", ftype, ch, len(payload)) + payload + b"\xce"
                    exact(conn, 8)  # AMQP header
                    # Connection.Start (10, 10)
                    conn.sendall(amqp_frame(1, 0, struct.pack(">HH", 10, 10) + b"\x00\x09\x00\x00\x00\x00"))
                    # Connection.Start-Ok
                    hdr = exact(conn, 7)
                    sz = struct.unpack(">BHI", hdr)[2]
                    exact(conn, sz + 1)
                    # Connection.Tune (10, 30)
                    conn.sendall(amqp_frame(1, 0, struct.pack(">HHHIIH", 10, 30, 0, 131072, 60, 0)[:12]))
                    # Wait: unpack expects class(2)+method(2)+channel_max(2)+frame_max(4)+heartbeat(2) = 12 bytes!
                # Actually simplify rmq_peer by returning early on idx 0 after Tune!
                def rmq_peer2(conn, idx):
                    def amqp_frame(ftype, ch, payload):
                        return struct.pack(">BHI", ftype, ch, len(payload)) + payload + b"\xce"
                    def recv_frame():
                        hdr = exact(conn, 7)
                        sz = struct.unpack(">BHI", hdr)[2]
                        return exact(conn, sz + 1)
                    exact(conn, 8)
                    conn.sendall(amqp_frame(1, 0, struct.pack(">HH", 10, 10)))
                    recv_frame()  # Start-Ok
                    conn.sendall(amqp_frame(1, 0, struct.pack(">HHHIH", 10, 30, 8, 131072, 60)))
                    recv_frame()  # Tune-Ok
                    recv_frame()  # Connection.Open
                    conn.sendall(amqp_frame(1, 0, struct.pack(">HH", 10, 41)))
                    recv_frame()  # Channel.Open
                    conn.sendall(amqp_frame(1, 1, struct.pack(">HH", 20, 11)))
                    if idx == 0:
                        recv_frame()  # Queue.Declare
                        return  # close -> error -> discard!
                    recv_frame()  # Queue.Declare
                    conn.sendall(amqp_frame(1, 1, struct.pack(">HH", 50, 11)))

                with tcp_server(nats_peer, accept_count=2) as (nats_ep, nats_stats), \
                     tcp_server(mqtt_peer, accept_count=2) as (mqtt_ep, mqtt_stats), \
                     tcp_server(mongo_peer, accept_count=2) as (mongo_ep, mongo_stats), \
                     tcp_server(rmq_peer2, accept_count=2) as (rmq_ep, rmq_stats):
                    rmq_host, rmq_port = rmq_ep.split(":")
                    source = r'''@main
#redis
#kafka
#nats
#mqtt
#mongodb
#rabbitmq
#elasticsearch
#meilisearch
#qdrant
#milvus
#etcd
#consul
#nacos
#chroma
#influxdb
#os
#strconv

fn fail_redis_auth(ep string) bool {
    rp := redis.new_pool_auth(ep, "wrong", 1)
    _ := rp.get() >>> (_) {
        rp.close()
        << true
    }
    rp.close()
    << false
}

fn fail_kafka_fetch(kp &kafka.Pool) bool {
    _ := kp.fetch("tp", 0, 0) >>> (_) { << true }
    << false
}

fn fail_nats_pub(np &nats.Pool) bool {
    _ := np.publish("sub", "msg") >>> (_) { << true }
    << false
}

fn fail_mqtt_pub(mp &mqtt.Pool) bool {
    _ := mp.publish("topic", "p1", 1) >>> (_) { << true }
    << false
}

fn fail_rmq_decl(rmp &rabbitmq.Pool) bool {
    _ := rmp.declare_queue("q1", false) >>> (_) { << true }
    << false
}

fn fail_es_https() bool {
    p := elasticsearch.open_pool("https://127.0.0.1:1", 1)
    _ := p.search("idx", "{}") >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_ms_https() bool {
    p := meilisearch.open_pool("https://127.0.0.1:1", "k", 1)
    _ := p.search("idx", "q", 1) >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_qd_https() bool {
    p := qdrant.open_pool("https://127.0.0.1:1", "k", 1)
    _ := p.search("col", ["0.1"], 1) >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_mv_https() bool {
    p := milvus.open_pool_auth("https://127.0.0.1:1", "tok", 1)
    _ := p.search("col", ["0.1"], 1) >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_et_https() bool {
    p := etcd.open_pool("https://127.0.0.1:1", 1)
    _ := p.get_key("k") >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_cs_https() bool {
    p := consul.open_pool("https://127.0.0.1:1", "tok", 1)
    _ := p.get_kv("k") >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_nc_https() bool {
    p := nacos.open_pool("https://127.0.0.1:1", "ns", 1)
    _ := p.get_instances("svc", "") >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_ch_https() bool {
    p := chroma.open_pool("https://127.0.0.1:1", 1)
    _ := p.query("col", "[[0.1]]", 1) >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn fail_ix_https() bool {
    p := influxdb.open_pool("https://127.0.0.1:1", "t", "o", "b", 1)
    _ := p.query_flux("buckets()") >>> (_) {
        p.close()
        << true
    }
    p.close()
    << false
}

fn run() int {
    // 1. Redis pool auth failure close + dirty buf discard
    if !fail_redis_auth(os.getenv("REDIS_EP")) {
        println("redis auth should fail")
        << 1
    }

    rp := redis.new_pool(os.getenv("REDIS_EP"), 2)
    $rc1 := rp.get() >>>
    _ := rc1.ping() >>>
    rc1.buf = "stale-unread-bytes"
    rp.put(rc1)
    $rc2 := rp.get() >>> // Must dial fresh conn because rc1 had dirty buf
    _ := rc2.ping() >>>
    rp.put(rc2)
    rp.close()

    // 2. Kafka retry on produce_key_value + Pool error discard
    $kc := kafka.connect(os.getenv("KAFKA_EP"), "cid") >>>
    off := kc.produce_key_value("tp", 0, "k", "v") >>>
    if off != 77 {
        println("kafka retry wrong offset: " + str(off))
        << 2
    }
    kc.close()

    kp := kafka.open_pool(os.getenv("KAFKA_EP"), "cid", 1)
    if !fail_kafka_fetch(&kp) {
        println("kafka pool fetch should fail on broken peer")
        << 3
    }
    kp.close()

    // 3. NATS, MQTT, MongoDB, RabbitMQ pool error discard & fresh dial
    np := nats.open_pool(os.getenv("NATS_EP"), 1)
    if !fail_nats_pub(&np) { << 4 }
    _ := np.publish("sub", "msg2") >>>
    np.close()

    mp := mqtt.open_pool(os.getenv("MQTT_EP"), "mq", 1)
    if !fail_mqtt_pub(&mp) { << 5 }
    _ := mp.publish("topic", "p2", 1) >>>
    mp.close()

    mgp := mongodb.new_pool(os.getenv("MONGO_EP"), 1)
    if mgp.hello() { << 6 }
    if !mgp.hello() { << 7 }
    mgp.close()

    rport := strconv.atoi(&os.getenv("RMQ_PORT")) >>>
    rmp := rabbitmq.open_pool(os.getenv("RMQ_HOST"), rport, "guest", "guest", "/", 1)
    if !fail_rmq_decl(&rmp) { << 8 }
    _ := rmp.declare_queue("q1", false) >>>
    rmp.close()

    // 4. HTTPS error propagation checks across search/coord/vector DB pools (must NOT swallow into false/0)
    if !fail_es_https() { << 10 }
    if !fail_ms_https() { << 11 }
    if !fail_qd_https() { << 12 }
    if !fail_mv_https() { << 13 }
    if !fail_et_https() { << 14 }
    if !fail_cs_https() { << 15 }
    if !fail_nc_https() { << 16 }
    if !fail_ch_https() { << 17 }
    if !fail_ix_https() { << 18 }

    println("cross_pool_phase2a_ok")
    << 0
}

fn main() {
    rc := run() >>> (err) {
        eprintln(err.msg())
        <<< 1
    }
    if rc != 0 { <<< rc }
}
'''
                    out = self.build_and_run(
                        source,
                        ["redis", "kafka", "nats", "mqtt", "mongodb", "rabbitmq",
                         "elasticsearch", "meilisearch", "qdrant", "milvus", "etcd",
                         "consul", "nacos", "chroma", "influxdb"],
                        runtime_env={
                            "REDIS_EP": redis_ep,
                            "KAFKA_EP": kafka_ep,
                            "NATS_EP": nats_ep,
                            "MQTT_EP": mqtt_ep,
                            "MONGO_EP": mongo_ep,
                            "RMQ_HOST": rmq_host,
                            "RMQ_PORT": rmq_port,
                        },
                    )
                    self.assertIn("cross_pool_phase2a_ok", out)
                    self.assertEqual(redis_stats["connections"], 3)
                    self.assertIn(("auth_eof", True), redis_events)
                    self.assertIn(("dirty_closed", True), redis_events)
                    idx0_apis = [api for cid, api in kafka_calls if cid == 0]
                    self.assertGreaterEqual(idx0_apis.count(0), 2)
                    self.assertGreaterEqual(kafka_stats["connections"], 2)
                    self.assertEqual(nats_stats["connections"], 2)
                    self.assertEqual(mqtt_stats["connections"], 2)
                    self.assertEqual(mongo_stats["connections"], 2)
                    self.assertEqual(rmq_stats["connections"], 2)


if __name__ == "__main__":
    unittest.main()

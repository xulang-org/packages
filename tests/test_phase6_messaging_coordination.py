"""Phase 6 verification tests for messaging, RPC, and coordination drivers."""
import base64
import contextlib
import json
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
from urllib.parse import parse_qs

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


def read_http_req(conn, buf: bytes):
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            return None, b""
        buf += chunk
    head, rest = buf.split(b"\r\n\r\n", 1)
    lines = head.decode("latin1").split("\r\n")
    req_line = lines[0].split(" ")
    method, path = req_line[0], req_line[1]
    headers = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    clen = int(headers.get("content-length", "0"))
    while len(rest) < clen:
        chunk = conn.recv(4096)
        if not chunk:
            raise EOFError("truncated http request body")
        rest += chunk
    body, leftover = rest[:clen], rest[clen:]
    return (method, path, headers, body.decode("utf-8")), leftover


def http_resp(status: int, body: str, extra_headers=None, content_type: str = "application/json") -> bytes:
    b = body.encode("utf-8")
    hdrs = [
        f"HTTP/1.1 {status} OK",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(b)}",
        "Connection: keep-alive",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            hdrs.append(f"{k}: {v}")
    return ("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii") + b


@contextlib.contextmanager
def tcp_server(handler, accept_count: int = 1):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(max(accept_count, 8))
    listener.settimeout(0.2)
    stopped = threading.Event()
    errors = []
    stats = {"connections": 0}

    def serve():
        conn_threads = []
        try:
            with listener:
                while not stopped.is_set() and stats["connections"] < accept_count:
                    try:
                        peer, _ = listener.accept()
                    except socket.timeout:
                        continue
                    idx = stats["connections"]
                    stats["connections"] += 1

                    def handle_one(sock, conn_idx):
                        try:
                            with sock:
                                sock.settimeout(10)
                                handler(sock, conn_idx)
                        except Exception as err:
                            errors.append(err)

                    t = threading.Thread(target=handle_one, args=(peer, idx), daemon=True)
                    t.start()
                    conn_threads.append(t)
        except Exception as err:
            errors.append(err)
        finally:
            for t in conn_threads:
                t.join(5)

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


def make_self_signed_cert(td: Path):
    key = td / "key.pem"
    cert = td / "cert.pem"
    cfg = td / "openssl.cnf"
    cfg.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n"
        "[dn]\nCN=localhost\n[v3]\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n"
    )
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert), "-days", "1", "-config", str(cfg)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return cert, key


class Phase6MessagingCoordinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runpy
        checker = runpy.run_path(str(PACKAGES / "scripts/check_product_compiler.py"))
        checker["main"]()

    def build_and_run(self, source: str, packages, runtime_env=None, timeout: int = 30):
        with tempfile.TemporaryDirectory(prefix="xu-phase6-") as path:
            work = Path(path)
            for name in packages:
                source = source.replace(f"#{name}\n", f'{name} #"github.com/xulang-org/packages/{name}"\n')
            (work / "main.xu").write_text(source)
            (work / "xu.xun").write_text(
                f'module: phase6_test\nversion: !ver 0.1.0\nrequire:\n  "github.com/xulang-org/packages": file:{PACKAGES}\n'
            )
            exe = work / "probe"
            built = subprocess.run(
                [str(XU), "build", str(work / "main.xu"), "-o", str(exe)],
                cwd=work,
                env=compiler_env(work),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            proc = subprocess.Popen(
                [str(exe)],
                cwd=work,
                env=compiler_env(work, runtime_env),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                raise AssertionError(f"timed out after {timeout}s")
            self.assertEqual(proc.returncode, 0, stdout + stderr)
            return stdout

    def test_kafka_phase6_metadata_batch_headers_offsets_groups_topics_sasl_tls(self):
        def enc_str(s: str) -> bytes:
            b = s.encode()
            return struct.pack(">h", len(b)) + b

        def enc_zigzag(n: int) -> bytes:
            z = (n << 1) ^ (n >> 31)
            out = bytearray()
            while z >= 128:
                out.append((z & 127) | 128)
                z >>= 7
            out.append(z & 127)
            return bytes(out)

        def build_fetch_batch():
            def mk_rec(delta: int, key: bytes, val: bytes, hdrs):
                rb = bytearray(b"\x00")
                rb += enc_zigzag(delta * 5)
                rb += enc_zigzag(delta)
                rb += enc_zigzag(len(key)) + key
                rb += enc_zigzag(len(val)) + val
                rb += enc_zigzag(len(hdrs))
                for hk, hv in hdrs:
                    rb += enc_zigzag(len(hk)) + hk + enc_zigzag(len(hv)) + hv
                return enc_zigzag(len(rb)) + bytes(rb)

            recs = mk_rec(0, b"k1", b"v1", [(b"trace-id", b"abc")]) + mk_rec(1, b"k2", b"v2", [])
            payload = (
                struct.pack(">hiqqqhi", 0, 1, 1700000000000, 1700000000005, -1, -1, -1)
                + struct.pack(">i", 2)
                + recs
            )
            batch_hdr = struct.pack(">ibI", -1, 2, 0) + payload
            return struct.pack(">qi", 42, len(batch_hdr)) + batch_hdr

        def handle_kafka_conn(conn):
            while True:
                try:
                    hdr = exact(conn, 4)
                except EOFError:
                    break
                rlen = struct.unpack(">i", hdr)[0]
                req = exact(conn, rlen)
                api_key, _api_ver, corr_id = struct.unpack(">hhi", req[:8])
                if api_key == 18:  # ApiVersions
                    body = struct.pack(">hi", corr_id, 0)
                elif api_key == 17:  # SaslHandshake
                    body = struct.pack(">hhi", corr_id, 0, 1) + enc_str("PLAIN")
                elif api_key == 36:  # SaslAuthenticate
                    alen = struct.unpack(">i", req[-4 - len(b"\x00alice\x00s3cr3t"): -len(b"\x00alice\x00s3cr3t")])[0]
                    self.assertEqual(alen, len(b"\x00alice\x00s3cr3t"))
                    body = struct.pack(">ih", corr_id, 0) + struct.pack(">h", -1) + struct.pack(">i", 0)
                elif api_key == 3:  # Metadata
                    body = (
                        struct.pack(">ii", corr_id, 1)
                        + struct.pack(">i", 1) + enc_str("127.0.0.1") + struct.pack(">i", 9092)
                        + struct.pack(">i", 1)
                        + struct.pack(">h", 0) + enc_str("events")
                        + struct.pack(">i", 1)
                        + struct.pack(">hiiii", 0, 0, 1, 0, 0)
                    )
                elif api_key in (19, 20):  # CreateTopics / DeleteTopics
                    body = struct.pack(">ii", corr_id, 1) + enc_str("events2") + struct.pack(">h", 0)
                elif api_key == 0:  # Produce v3
                    body = struct.pack(">ii", corr_id, 1) + enc_str("events") + struct.pack(">iihq", 1, 0, 0, 42)
                elif api_key == 1:  # Fetch v4
                    rb = build_fetch_batch()
                    body = (
                        struct.pack(">iii", corr_id, 0, 1)
                        + enc_str("events")
                        + struct.pack(">iihqqii", 1, 0, 0, 44, 44, 0, len(rb))
                        + rb
                    )
                elif api_key == 2:  # ListOffsets v1
                    body = struct.pack(">ii", corr_id, 1) + enc_str("events") + struct.pack(">iihqq", 1, 0, 0, 1700000000000, 100)
                elif api_key == 10:  # FindCoordinator v0
                    body = struct.pack(">ihi", corr_id, 0, 1) + enc_str("127.0.0.1") + struct.pack(">i", 9092)
                elif api_key == 8:  # OffsetCommit v2
                    body = struct.pack(">ii", corr_id, 1) + enc_str("events") + struct.pack(">iih", 1, 0, 0)
                elif api_key == 9:  # OffsetFetch v1
                    body = struct.pack(">ii", corr_id, 1) + enc_str("events") + struct.pack(">iiqhh", 1, 0, 44, -1, 0)
                else:
                    raise AssertionError(f"unexpected kafka api_key {api_key}")
                conn.sendall(struct.pack(">i", len(body)) + body)

        with tempfile.TemporaryDirectory(prefix="xu-kafka-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)
            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)

            def serve_tls():
                with tls_listener:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        handle_kafka_conn(tconn)

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#kafka
#crypto/tls
#crypto/x509
#os
fn main() int {{
    $c := kafka.open_client(os.getenv("K_EP"), "xu-test") >>> (err) {{ << 1 }}
    ok_sasl := c.sasl_plain_auth("alice", "s3cr3t") >>> (err) {{ << 2 }}
    if !ok_sasl {{ << 2 }}
    md := c.fetch_metadata("events") >>> (err) {{ << 3 }}
    if md.brokers.len != 1 || md.topics.len != 1 || md.topics[0].partitions[0].leader != 1 {{ << 4 }}
    ct := c.create_topic("events2", 3, 1, 2000) >>> (err) {{ << 5 }}
    if !ct {{ << 5 }}
    dt := c.delete_topics(["events2"], 2000) >>> (err) {{ << 6 }}
    if !dt {{ << 6 }}
    fc := c.find_coordinator("g1") >>> (err) {{ << 7 }}
    if fc.node_id != 1 || fc.port != 9092 {{ << 8 }}
    c.close()

    p := kafka.open_pool_client(os.getenv("K_EP"), "xu-pool", 2)
    h1 := kafka.RecordHeader{{key: "trace-id", value: "abc"}}
    r1 := kafka.ProduceRecord{{key: "k1", value: "v1", headers: [h1]}}
    r2 := kafka.ProduceRecord{{key: "k2", value: "v2", headers: []kafka.RecordHeader{{}}}}
    recs := [r1, r2]
    off := p.produce_batch("events", 0, 1, recs) >>> (err) {{ << 9 }}
    if off != 42 {{ << 10 }}
    got := p.fetch_records("events", 0, 42) >>> (err) {{ << 11 }}
    if got.len != 2 || got[0].offset != 42 || got[0].headers.len != 1 || got[0].headers[0].value != "abc" || got[1].offset != 43 || got[1].value != "v2" {{
        << 12
    }}
    lo := p.list_offsets("events", 0, -1) >>> (err) {{ << 13 }}
    if lo != 100 {{ << 14 }}
    cm := p.commit_offset("g1", "events", 0, 44, "done") >>> (err) {{ << 15 }}
    if !cm {{ << 15 }}
    fo := p.fetch_offset("g1", "events", 0) >>> (err) {{ << 16 }}
    if fo != 44 {{ << 17 }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 18 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 19 }}
    $tc := kafka.tls_connect_config("localhost:{tls_port}", 9093, tcfg) >>> (err) {{ << 20 }}
    if !tc.ping("tls-c") {{ << 21 }}
    tsasl := tc.sasl_plain_auth("tls-c", "alice", "s3cr3t") >>> (err) {{ << 22 }}
    if !tsasl {{ << 22 }}
    toff := tc.produce_key_value("tls-c", "events", 0, "k1", "v1") >>> (err) {{ << 23 }}
    if toff != 42 {{ << 24 }}
    tgot := tc.fetch_records("tls-c", "events", 0, 42) >>> (err) {{ << 25 }}
    if tgot.len != 2 || tgot[0].value != "v1" {{ << 26 }}
    _ := tc.close() >>> (err) {{ << 27 }}
    println("kafka phase6 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_kafka_conn(conn), accept_count=4) as (ep, _):
                out = self.build_and_run(source, ["kafka"], runtime_env={"K_EP": ep})
                self.assertIn("kafka phase6 ok", out)
            t_thread.join(timeout=5)

    def test_rabbitmq_phase6_heartbeat_props_confirms_qos_consume_ack_nack_tls(self):
        def sstr(s: str) -> bytes:
            b = s.encode()
            return bytes([len(b)]) + b

        def send_f(conn, ftype: int, ch: int, payload: bytes):
            conn.sendall(struct.pack(">BHI", ftype, ch, len(payload)) + payload + b"\xce")

        def read_f(conn):
            hdr = exact(conn, 7)
            ft, ch, sz = struct.unpack(">BHI", hdr)
            pl = exact(conn, sz) if sz > 0 else b""
            end = exact(conn, 1)
            self.assertEqual(end, b"\xce")
            return ft, ch, pl

        def handle_amqp(conn, send_heartbeat_probe: bool):
            confirm_mode = False
            self.assertEqual(exact(conn, 8), b"AMQP\x00\x00\x09\x01")
            send_f(conn, 1, 0, struct.pack(">HH", 10, 10) + b"\x00\x09\x00\x00\x00\x00\x00\x00\x00\x05PLAIN\x00\x00\x00\x05en_US")
            ft, ch, pl = read_f(conn)  # Start-Ok
            self.assertEqual((ft, struct.unpack(">HH", pl[:4])), (1, (10, 11)))
            send_f(conn, 1, 0, struct.pack(">HHHih", 10, 30, 2047, 131072, 30))
            ft, ch, pl = read_f(conn)  # Tune-Ok
            self.assertEqual(struct.unpack(">HH", pl[:4]), (10, 31))
            ft, ch, pl = read_f(conn)  # Open
            self.assertEqual(struct.unpack(">HH", pl[:4]), (10, 40))
            send_f(conn, 1, 0, struct.pack(">HH", 10, 41) + sstr(""))
            ft, ch, pl = read_f(conn)  # Channel.Open
            self.assertEqual(struct.unpack(">HH", pl[:4]), (20, 10))
            send_f(conn, 1, ch, struct.pack(">HHI", 20, 11, 0))

            while True:
                try:
                    ft, ch, pl = read_f(conn)
                except EOFError:
                    break
                if ft != 1:
                    continue
                cid, mid = struct.unpack(">HH", pl[:4])
                if (cid, mid) == (50, 10):  # Queue.Declare
                    if send_heartbeat_probe:
                        send_f(conn, 8, 0, b"")
                        hb = read_f(conn)
                        self.assertEqual(hb[0], 8)
                    send_f(conn, 1, ch, struct.pack(">HH", 50, 11) + sstr("q1") + struct.pack(">II", 0, 0))
                elif (cid, mid) == (60, 10):  # Basic.Qos
                    send_f(conn, 1, ch, struct.pack(">HH", 60, 11))
                elif (cid, mid) == (85, 10):  # Confirm.Select
                    confirm_mode = True
                    send_f(conn, 1, ch, struct.pack(">HH", 85, 11))
                elif (cid, mid) == (60, 40):  # Basic.Publish
                    hft, _hch, _hpl = read_f(conn)
                    self.assertEqual(hft, 2)
                    body_len = struct.unpack(">Q", _hpl[4:12])[0]
                    got_body = 0
                    while got_body < body_len:
                        bft, _bch, bpl = read_f(conn)
                        self.assertEqual(bft, 3)
                        got_body += len(bpl)
                    if confirm_mode:
                        send_f(conn, 1, ch, struct.pack(">HHQB", 60, 80, 1, 0))
                elif (cid, mid) == (60, 70):  # Basic.Get
                    send_f(conn, 1, ch, struct.pack(">HHQB", 60, 71, 1, 0) + sstr("ex") + sstr("rk") + struct.pack(">I", 0))
                    tbl_kv = sstr("x-role") + b"S" + struct.pack(">I", 5) + b"admin"
                    tbl = struct.pack(">I", len(tbl_kv)) + tbl_kv
                    props = struct.pack(">H", 0x8000 | 0x2000 | 0x1000 | 0x0400) + sstr("application/json") + tbl + b"\x02" + sstr("corr-9")
                    send_f(conn, 2, ch, struct.pack(">HHQ", 60, 0, 9) + props)
                    send_f(conn, 3, ch, b"hello-rmq")
                elif (cid, mid) == (60, 20):  # Basic.Consume
                    send_f(conn, 1, ch, struct.pack(">HH", 60, 21) + sstr("ctag-1"))
                    send_f(conn, 1, ch, struct.pack(">HH", 60, 60) + sstr("ctag-1") + struct.pack(">QB", 2, 1) + sstr("ex") + sstr("rk"))
                    send_f(conn, 2, ch, struct.pack(">HHQH", 60, 0, 8, 0))
                    send_f(conn, 3, ch, b"streamed")
                elif (cid, mid) in ((60, 80), (60, 120), (60, 90)):
                    pass
                elif (cid, mid) == (60, 30):
                    send_f(conn, 1, ch, struct.pack(">HH", 60, 31) + sstr("ctag-1"))
                elif (cid, mid) == (50, 30):
                    send_f(conn, 1, ch, struct.pack(">HHI", 50, 31, 3))
                elif (cid, mid) == (50, 40):
                    send_f(conn, 1, ch, struct.pack(">HHI", 50, 41, 0))
                elif (cid, mid) == (20, 40):
                    send_f(conn, 1, ch, struct.pack(">HH", 20, 41))
                elif (cid, mid) == (10, 50):
                    send_f(conn, 1, 0, struct.pack(">HH", 10, 51))
                    break
                else:
                    raise AssertionError(f"unexpected AMQP method ({cid}, {mid})")

        with tempfile.TemporaryDirectory(prefix="xu-rmq-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)
            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)

            def serve_tls():
                with tls_listener:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        handle_amqp(tconn, False)

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#rabbitmq
#crypto/tls
#crypto/x509
#os
fn main() int {{
    rmq_port := parse_int(os.getenv("RMQ_P")) >>> (err) {{ println("RMQ_ERR1:" + err.msg())
        << 1 }}
    $c := rabbitmq.open(os.getenv("RMQ_H"), rmq_port, "guest", "guest", "/") >>> (err) {{ println("RMQ_ERR1b:" + err.msg())
        << 1 }}
    _ := c.declare_queue("q1", true) >>> (err) {{ << 2 }}
    _ := c.basic_qos(0, 10, false) >>> (err) {{ << 3 }}
    cs := c.confirm_select() >>> (err) {{ << 4 }}
    if !cs {{ << 4 }}
    $props := rabbitmq.default_publish_properties()
    props.content_type = "application/json"
    props.delivery_mode = 2
    props.correlation_id = "corr-9"
    $hdrs := map[string]string{{}}
    hdrs["x-role"] = "admin"
    props.headers = hdrs
    _ := c.publish_props("ex", "rk", "hello-rmq", props, false) >>> (err) {{ << 5 }}
    wc := c.wait_confirm() >>> (err) {{ << 6 }}
    if !wc {{ << 6 }}
    d := c.get_delivery("q1", false) >>> (err) {{ << 7 }}
    if !d.found || d.body != "hello-rmq" || d.content_type != "application/json" || d.correlation_id != "corr-9" || d.headers["x-role"] != "admin" {{
        << 8
    }}
    ctag := c.basic_consume("q1", "c1", false) >>> (err) {{ << 9 }}
    if ctag != "ctag-1" {{ << 10 }}
    d2 := c.next_delivery() >>> (err) {{ << 11 }}
    if !d2.found || d2.body != "streamed" || !d2.redelivered {{ << 12 }}
    _ := c.basic_ack(d2.delivery_tag, false) >>> (err) {{ << 13 }}
    _ := c.basic_nack(1, false, true) >>> (err) {{ << 14 }}
    _ := c.basic_reject(1, false) >>> (err) {{ << 15 }}
    _ := c.basic_cancel(ctag) >>> (err) {{ << 16 }}
    purged := c.purge_queue("q1") >>> (err) {{ << 17 }}
    deleted := c.delete_queue("q1", false, false) >>> (err) {{ << 18 }}
    if purged != 3 || deleted != 0 {{ << 19 }}
    c.close()

    pem := read_file("{cert}") >>> (err) {{ << 20 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 21 }}
    $tc := rabbitmq.tls_connect_config("localhost:{tls_port}", 5671, tcfg) >>> (err) {{ << 22 }}
    ch := tc.handshake("guest", "guest", "/", 1) >>> (err) {{ << 23 }}
    _ := tc.declare_queue(ch, "q1", true) >>> (err) {{ << 24 }}
    _ := tc.publish(ch, "ex", "rk", "hello-rmq") >>> (err) {{ << 25 }}
    tdel := tc.get_delivery(ch, "q1", true) >>> (err) {{ << 26 }}
    if !tdel.found || tdel.body != "hello-rmq" {{ << 27 }}
    _ := tc.close() >>> (err) {{ << 28 }}
    println("rabbitmq phase6 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_amqp(conn, True), accept_count=2) as (ep, _):
                host, port = ep.split(":")
                out = self.build_and_run(source, ["rabbitmq"], runtime_env={"RMQ_H": host, "RMQ_P": port})
                self.assertIn("rabbitmq phase6 ok", out)
            t_thread.join(timeout=5)

    def test_nats_phase6_auth_headers_hpub_hmsg_jetstream_pool_tls(self):
        seen_connects = []

        def handle_nats(conn):
            conn.sendall(b'INFO {"server_id":"N1","headers":true}\r\n')
            buf = b""
            inbox_map = {}
            ping_count = 0

            def rline():
                nonlocal buf
                while b"\r\n" not in buf:
                    ch = conn.recv(4096)
                    if not ch:
                        return None
                    buf += ch
                ln, buf = buf.split(b"\r\n", 1)
                return ln.decode()

            def rbytes(n: int):
                nonlocal buf
                while len(buf) < n:
                    ch = conn.recv(4096)
                    if not ch:
                        raise EOFError("eof")
                    buf += ch
                out, buf = buf[:n], buf[n:]
                return out

            while True:
                line = rline()
                if line is None:
                    break
                if line.startswith("CONNECT "):
                    seen_connects.append(json.loads(line[8:]))
                elif line == "PING":
                    ping_count += 1
                    if ping_count == 2:
                        conn.sendall(b"PING\r\n")
                        self.assertEqual(rline(), "PONG")
                    conn.sendall(b"PONG\r\n")
                elif line.startswith("SUB "):
                    parts = line.split(" ")
                    inbox_map[parts[1]] = parts[-1]
                elif line.startswith("UNSUB "):
                    pass
                elif line.startswith("HPUB "):
                    parts = line.split(" ")
                    subj = parts[1]
                    total = int(parts[-1])
                    raw = rbytes(total)
                    _ = rbytes(2)
                    if subj == "events.h" and "sub.h" in inbox_map:
                        sep_idx = raw.find(b"\r\n\r\n")
                        hdr_len = (sep_idx + 4) if sep_idx >= 0 else len(raw)
                        reply_part = (parts[2] + " ") if len(parts) == 5 else ""
                        conn.sendall(f"HMSG events.h {inbox_map['sub.h']} {reply_part}{hdr_len} {len(raw)}\r\n".encode() + raw + b"\r\n")
                elif line.startswith("PUB "):
                    parts = line.split(" ")
                    subj = parts[1]
                    reply = parts[2] if len(parts) == 4 else ""
                    sz = int(parts[-1])
                    payload = rbytes(sz)
                    _ = rbytes(2)
                    if subj == "events.raw" and "events.raw" in inbox_map:
                        conn.sendall(f"MSG events.raw {inbox_map['events.raw']} {len(payload)}\r\n".encode() + payload + b"\r\n")
                    elif subj == "$JS.API.STREAM.CREATE.ORDERS" and reply:
                        resp = b'{"config":{"name":"ORDERS"}}'
                        conn.sendall(f"MSG {reply} {inbox_map[reply]} {len(resp)}\r\n".encode() + resp + b"\r\n")
                    elif subj == "$JS.API.CONSUMER.DURABLE.CREATE.ORDERS.c1" and reply:
                        resp = b'{"name":"c1"}'
                        conn.sendall(f"MSG {reply} {inbox_map[reply]} {len(resp)}\r\n".encode() + resp + b"\r\n")
                    elif subj == "orders.new" and reply:
                        resp = b'{"stream":"ORDERS","seq":7,"duplicate":false}'
                        conn.sendall(f"MSG {reply} {inbox_map[reply]} {len(resp)}\r\n".encode() + resp + b"\r\n")
                    elif subj == "$JS.API.CONSUMER.MSG.NEXT.ORDERS.c1" and reply:
                        sid = inbox_map[reply]
                        m1_hdr = b"NATS/1.0\r\nX-Trace: t1\r\n\r\n"
                        m1 = m1_hdr + b"item-1"
                        m2 = b"NATS/1.0 404 No Messages\r\n\r\n"
                        conn.sendall(f"HMSG {reply} {sid} js.ack.7 {len(m1_hdr)} {len(m1)}\r\n".encode() + m1 + b"\r\n")
                        conn.sendall(f"HMSG {reply} {sid} {len(m2)} {len(m2)}\r\n".encode() + m2 + b"\r\n")

        with tempfile.TemporaryDirectory(prefix="xu-nats-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)
            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)

            def serve_tls():
                with tls_listener:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        tconn.sendall(b'INFO {"server_id":"NTLS","headers":true}\r\n')
                        buf = b""
                        def rl():
                            nonlocal buf
                            while b"\r\n" not in buf:
                                ch = tconn.recv(4096)
                                if not ch:
                                    return None
                                buf += ch
                            ln, buf = buf.split(b"\r\n", 1)
                            return ln.decode()
                        while True:
                            ln = rl()
                            if ln is None:
                                break
                            if ln == "PING":
                                tconn.sendall(b"PONG\r\n")
                            elif ln.startswith("SUB "):
                                parts = ln.split(" ")
                                sid = parts[-1]
                            elif ln.startswith("HPUB "):
                                parts = ln.split(" ")
                                total = int(parts[-1])
                                hlen = int(parts[-2])
                                while len(buf) < total + 2:
                                    buf += tconn.recv(4096)
                                raw, buf = buf[:total], buf[total + 2:]
                                tconn.sendall(f"HMSG tls.subj {sid} {hlen} {len(raw)}\r\n".encode() + raw + b"\r\n")

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#nats
#crypto/tls
#crypto/x509
#os
fn main() int {{
    $opts := nats.default_connect_options()
    opts.token = "tok\\"1"
    opts.no_echo = true
    $c := nats.connect_options(os.getenv("N_EP"), opts) >>> (err) {{ << 1 }}
    fl := c.flush() >>> (err) {{ << 2 }}
    if !fl {{ << 2 }}
    sub := c.subscribe("sub.h") >>> (err) {{ << 3 }}
    _ := c.unsubscribe_after(sub, 1) >>> (err) {{ << 4 }}
    $hdrs := map[string]string{{}}
    hdrs["X-Env"] = "prod"
    _ := c.publish_headers("events.h", "reply.1", hdrs, "hello-hdr") >>> (err) {{ << 5 }}
    hm := c.next_header_msg() >>> (err) {{ << 6 }}
    if hm.headers["X-Env"] != "prod" || hm.data != "hello-hdr" {{ << 7 }}

    _ := c.js_create_stream("ORDERS", ["orders.*"]) >>> (err) {{ << 8 }}
    _ := c.js_create_consumer("ORDERS", "c1", "orders.new") >>> (err) {{ << 9 }}
    pa := c.js_publish("orders.new", "order-1") >>> (err) {{ << 10 }}
    if pa.stream != "ORDERS" || pa.seq != 7 || pa.duplicate {{ << 11 }}
    msgs := c.js_fetch_next("ORDERS", "c1", 3) >>> (err) {{ << 12 }}
    if msgs.len != 1 || msgs[0].data != "item-1" || msgs[0].headers["X-Trace"] != "t1" || msgs[0].reply_to != "js.ack.7" {{
        << 13
    }}
    _ := c.js_ack(msgs[0].reply_to) >>> (err) {{ << 14 }}
    _ := c.close() >>> (err) {{ << 15 }}

    p := nats.open_pool_auth(os.getenv("N_EP"), "u1", "p1", 2)
    if !p.ping() {{ << 16 }}
    _ := p.publish("events.raw", "ok") >>> (err) {{ << 17 }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 18 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 19 }}
    $topts := nats.default_connect_options()
    topts.token = "tlstok"
    $tc := nats.tls_connect_nats("localhost:{tls_port}", topts, tcfg) >>> (err) {{ << 20 }}
    if !tc.ping() {{ << 21 }}
    _ := tc.subscribe("tls.subj") >>> (err) {{ << 22 }}
    $th := map[string]string{{}}
    th["X-TLS"] = "yes"
    _ := tc.publish_headers("tls.subj", "", th, "tls-payload") >>> (err) {{ << 23 }}
    thm := tc.next_header_msg() >>> (err) {{ << 24 }}
    if thm.headers["X-TLS"] != "yes" || thm.data != "tls-payload" {{ << 25 }}
    _ := tc.close() >>> (err) {{ << 26 }}
    println("nats phase6 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_nats(conn), accept_count=4) as (ep, _):
                out = self.build_and_run(source, ["nats"], runtime_env={"N_EP": ep})
                self.assertIn("nats phase6 ok", out)
            t_thread.join(timeout=5)
            self.assertEqual(seen_connects[0]["auth_token"], 'tok"1')
            self.assertTrue(seen_connects[0]["headers"])
            self.assertFalse(seen_connects[0]["echo"])

    def test_mqtt_phase6_lwt_qos2_retain_multi_sub_unsub_tls(self):
        def read_pkt(conn):
            b0 = exact(conn, 1)[0]
            rlen, mult = 0, 1
            while True:
                b = exact(conn, 1)[0]
                rlen += (b & 127) * mult
                if (b & 128) == 0:
                    break
                mult *= 128
            body = exact(conn, rlen) if rlen > 0 else b""
            return b0, body

        def handle_mqtt(conn, check_will: bool):
            while True:
                try:
                    b0, body = read_pkt(conn)
                except EOFError:
                    break
                ptype = b0 >> 4
                if ptype == 1:  # CONNECT
                    if check_will:
                        flags = body[9]
                        self.assertEqual(flags & 0x04, 0x04)
                        self.assertEqual(flags & 0x20, 0x20)
                        self.assertIn(b"devices/1/status", body)
                        self.assertIn(b"offline", body)
                    conn.sendall(b"\x20\x02\x00\x00")
                elif ptype == 12:  # PINGREQ
                    conn.sendall(b"\xd0\x00")
                elif ptype == 3:  # PUBLISH
                    qos = (b0 >> 1) & 3
                    retain = b0 & 1
                    self.assertEqual(retain, 1)
                    tlen = struct.unpack(">H", body[:2])[0]
                    pid = struct.unpack(">H", body[2 + tlen: 4 + tlen])[0]
                    if qos == 1:
                        conn.sendall(b"\x40\x02" + struct.pack(">H", pid))
                    elif qos == 2:
                        conn.sendall(b"\x50\x02" + struct.pack(">H", pid))
                elif ptype == 6:  # PUBREL
                    pid = struct.unpack(">H", body[:2])[0]
                    conn.sendall(b"\x70\x02" + struct.pack(">H", pid))
                elif ptype == 8:  # SUBSCRIBE
                    pid = struct.unpack(">H", body[:2])[0]
                    if b"denied/#" in body:
                        conn.sendall(b"\x90\x03" + struct.pack(">HB", pid, 0x80))
                    else:
                        conn.sendall(b"\x90\x04" + struct.pack(">HBB", pid, 1, 2))
                elif ptype == 10:  # UNSUBSCRIBE
                    pid = struct.unpack(">H", body[:2])[0]
                    conn.sendall(b"\xb0\x02" + struct.pack(">H", pid))
                    # Push incoming QoS 2 retained PUBLISH
                    t = b"a/1"
                    vh = struct.pack(">H", len(t)) + t + struct.pack(">H", 77)
                    pl = vh + b"q2-msg"
                    conn.sendall(bytes([0x35, len(pl)]) + pl)
                    rb0, rbody = read_pkt(conn)
                    self.assertEqual(rb0 >> 4, 5)  # PUBREC
                    conn.sendall(b"\x62\x02" + rbody[:2])  # PUBREL
                    cb0, _cbody = read_pkt(conn)
                    self.assertEqual(cb0 >> 4, 7)  # PUBCOMP
                elif ptype == 14:  # DISCONNECT
                    break

        with tempfile.TemporaryDirectory(prefix="xu-mqtt-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)
            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)

            def serve_tls():
                with tls_listener:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        handle_mqtt(tconn, False)

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#mqtt
#crypto/tls
#crypto/x509
#os
fn try_bad_sub(c $&mqtt.Client) bool {{
    _ := c.subscribe_multi(["denied/#"], [1]) >>> (err) {{ << false }}
    << true
}}
fn main() int {{
    $opts := mqtt.default_connect_options("dev-1")
    opts.will_topic = "devices/1/status"
    opts.will_message = "offline"
    opts.will_qos = 1
    opts.will_retain = true
    $c := mqtt.connect_with_options(os.getenv("M_EP"), opts) >>> (err) {{ << 1 }}
    _ := c.publish_opts("a/1", "qos2-hi", 2, true) >>> (err) {{ << 2 }}
    grants := c.subscribe_multi(["a/#", "b/+"], [1, 2]) >>> (err) {{ << 3 }}
    if grants.len != 2 || grants[0] != 1 || grants[1] != 2 {{ << 4 }}
    if try_bad_sub($&c) {{ << 5 }}
    _ := c.unsubscribe(["b/+"]) >>> (err) {{ << 6 }}
    rm := c.read_rich_message() >>> (err) {{ << 7 }}
    if rm.topic != "a/1" || rm.payload != "q2-msg" || rm.qos != 2 || !rm.retain || rm.packet_id != 77 {{
        << 8
    }}
    _ := c.disconnect() >>> (err) {{ << 9 }}

    p := mqtt.open_pool(os.getenv("M_EP"), "mp", 2)
    if !p.ping() {{ << 10 }}
    _ := p.publish_retain("a/2", "retained", 1, true) >>> (err) {{ << 11 }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 12 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 13 }}
    $topts := mqtt.default_connect_options("tls-dev")
    $tc := mqtt.tls_connect_mqtt("localhost:{tls_port}", topts, tcfg) >>> (err) {{ << 14 }}
    if !tc.ping() {{ << 15 }}
    _ := tc.publish_opts("a/3", "tls-q2", 2, true) >>> (err) {{ << 16 }}
    _ := tc.disconnect() >>> (err) {{ << 17 }}
    println("mqtt phase6 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_mqtt(conn, _idx == 0), accept_count=4) as (ep, _):
                out = self.build_and_run(source, ["mqtt"], runtime_env={"M_EP": ep})
                self.assertIn("mqtt phase6 ok", out)
            t_thread.join(timeout=5)

    def test_grpc_phase6_metadata_timeout_streaming_proto_health_tls(self):
        def mk_frame(kind: int, flags: int, data: bytes = b"") -> bytes:
            stream = 1 if kind in (0, 1, 9) else 0
            return len(data).to_bytes(3, "big") + bytes([kind, flags]) + struct.pack(">I", stream) + data

        def enc_hdr(name: bytes, val: bytes) -> bytes:
            return b"\x00" + bytes([len(name)]) + name + bytes([len(val)]) + val

        def handle_grpc(conn):
            self.assertEqual(exact(conn, 24), b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n")
            _h = exact(conn, 9)
            _s = exact(conn, int.from_bytes(_h[:3], "big"))
            conn.sendall(mk_frame(4, 0))
            hdrs = b""
            req_data = b""
            while True:
                h = exact(conn, 9)
                pl = exact(conn, int.from_bytes(h[:3], "big"))
                if h[3] in (1, 9):
                    hdrs += pl
                elif h[3] == 0:
                    req_data += pl
                    if h[4] & 1:
                        break
            if b"/grpc.health.v1.Health/Check" in hdrs:
                msg = b"\x08\x01"  # status = 1 (SERVING)
                conn.sendall(
                    mk_frame(1, 4, b"\x88\x0f\x10\x10application/grpc")
                    + mk_frame(0, 0, b"\x00" + struct.pack(">I", len(msg)) + msg)
                    + mk_frame(1, 5, b"\x00\x0bgrpc-status\x010")
                )
            elif b"/test.Svc/ServerStream" in hdrs:
                m1 = b"\x00" + struct.pack(">I", 2) + b"s1"
                m2 = b"\x00" + struct.pack(">I", 2) + b"s2"
                conn.sendall(
                    mk_frame(1, 4, b"\x88\x0f\x10\x10application/grpc")
                    + mk_frame(0, 0, m1 + m2)
                    + mk_frame(1, 5, b"\x00\x0bgrpc-status\x010")
                )
            elif b"/test.Svc/ClientStream" in hdrs:
                conn.sendall(
                    mk_frame(1, 4, b"\x88\x0f\x10\x10application/grpc")
                    + mk_frame(0, 0, b"\x00" + struct.pack(">I", 4) + b"c-ok")
                    + mk_frame(1, 5, b"\x00\x0bgrpc-status\x010")
                )
            elif b"/test.Svc/Bidi" in hdrs:
                conn.sendall(
                    mk_frame(1, 4, b"\x88\x0f\x10\x10application/grpc")
                    + mk_frame(0, 0, req_data)
                    + mk_frame(1, 5, b"\x00\x0bgrpc-status\x010")
                )
            else:  # Unary with options
                self.assertIn(b"x-tenant", hdrs)
                self.assertIn(b"1500m", hdrs)
                rh = b"\x88\x0f\x10\x10application/grpc" + enc_hdr(b"x-req-id", b"r-1")
                rt = enc_hdr(b"grpc-status", b"0") + enc_hdr(b"x-cost", b"5")
                conn.sendall(
                    mk_frame(1, 4, rh)
                    + mk_frame(0, 0, b"\x00" + struct.pack(">I", 4) + b"u-ok")
                    + mk_frame(1, 5, rt)
                )
            try:
                while conn.recv(4096):
                    pass
            except Exception:
                pass

        with tempfile.TemporaryDirectory(prefix="xu-grpc-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)
            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)

            def serve_tls():
                with tls_listener:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        handle_grpc(tconn)

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#grpc
#os
fn main() int {{
    $wire := grpc.encode_bool_field(1, true)
    wire = wire + grpc.encode_sint_field(2, -42)
    wire = wire + grpc.encode_fixed32_field(3, 123456)
    wire = wire + grpc.encode_fixed64_field(4, 9876543210)
    wire = wire + grpc.encode_message_field(5, grpc.encode_string_field(1, "nested"))
    wire = wire + grpc.encode_string_field(6, "x")
    wire = wire + grpc.encode_string_field(6, "y")
    wire = wire + grpc.encode_int_field(7, 10)
    wire = wire + grpc.encode_int_field(7, 20)
    if !grpc.get_bool_field(wire + "", 1) || grpc.get_sint_field(wire + "", 2) != -42 || grpc.get_fixed32_field(wire + "", 3) != 123456 || grpc.get_fixed64_field(wire + "", 4) != 9876543210 {{
        << 1
    }}
    sub := grpc.get_message_field(wire + "", 5)
    if grpc.get_string_field(sub, 1) != "nested" {{ << 2 }}
    rs := grpc.get_repeated_string_field(wire + "", 6)
    ri := grpc.get_repeated_int_field(wire + "", 7)
    if rs.len != 2 || rs[1] != "y" || ri.len != 2 || ri[1] != 20 {{ << 3 }}

    p := grpc.open_pool(os.getenv("G_EP"), 2)
    $opts := grpc.default_call_options()
    $md := map[string]string{{}}
    md["x-tenant"] = "acme"
    opts.metadata = md
    opts.timeout_ms = 1500
    ur := p.call_unary_with_options("/test.Svc/Unary", "ping", opts) >>> (err) {{ << 4 }}
    if ur.status != 0 || ur.payload != "u-ok" || ur.headers["x-req-id"] != "r-1" || ur.trailers["x-cost"] != "5" {{
        << 5
    }}
    sr := p.call_server_stream("/test.Svc/ServerStream", "go", grpc.default_call_options()) >>> (err) {{ << 6 }}
    if sr.messages.len != 2 || sr.messages[0] != "s1" || sr.messages[1] != "s2" {{ << 7 }}
    cr := p.call_client_stream("/test.Svc/ClientStream", ["a", "b"], grpc.default_call_options()) >>> (err) {{ << 8 }}
    if cr.payload != "c-ok" {{ << 9 }}
    br := p.call_bidi_stream("/test.Svc/Bidi", ["b1", "b2"], grpc.default_call_options()) >>> (err) {{ << 10 }}
    if br.messages.len != 2 || br.messages[0] != "b1" || br.messages[1] != "b2" {{ << 11 }}
    hs := p.health_check("svc") >>> (err) {{ << 12 }}
    if hs != 1 {{ << 13 }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 14 }}
    tc := grpc.new_client("grpcs://127.0.0.1:{tls_port}")
    $topts := grpc.default_call_options()
    topts.root_ca_pem = pem
    topts.server_name = "localhost"
    $md2 := map[string]string{{}}
    md2["x-tenant"] = "acme"
    topts.metadata = md2
    topts.timeout_ms = 1500
    tr := tc.call_unary_with_options("/test.Svc/Unary", "ping", topts) >>> (err) {{ << 15 }}
    if tr.payload != "u-ok" || tr.headers["x-req-id"] != "r-1" {{ << 16 }}
    println("grpc phase6 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_grpc(conn), accept_count=6) as (ep, _):
                out = self.build_and_run(source, ["grpc"], runtime_env={"G_EP": ep})
                self.assertIn("grpc phase6 ok", out)
            t_thread.join(timeout=5)

    def test_etcd_phase6_auth_prefix_range_txn_cas_lock_lease_ttl(self):
        cas_calls = [0]

        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                _m, path, headers, body = req
                if path == "/v3/auth/authenticate":
                    conn.sendall(http_resp(200, '{"token":"etok-1"}'))
                    continue
                self.assertEqual(headers.get("authorization"), "etok-1")
                obj = json.loads(body)
                if path == "/v3/kv/range":
                    self.assertEqual(base64.b64decode(obj["key"]), b"app/")
                    self.assertEqual(base64.b64decode(obj["range_end"]), b"app0")
                    k1 = base64.b64encode(b"app/a").decode()
                    v1 = base64.b64encode(b"1").decode()
                    conn.sendall(http_resp(200, json.dumps({"header": {"revision": "9"}, "kvs": [{"key": k1, "value": v1, "mod_revision": "9"}], "count": "1", "more": False})))
                elif path == "/v3/kv/deleterange":
                    conn.sendall(http_resp(200, '{"deleted":"2"}'))
                elif path == "/v3/kv/txn":
                    cas_calls[0] += 1
                    if obj["compare"][0]["target"] == "CREATE":
                        conn.sendall(http_resp(200, '{"succeeded":true}'))
                    else:
                        ok = cas_calls[0] == 1
                        conn.sendall(http_resp(200, json.dumps({"succeeded": ok})))
                elif path == "/v3/lease/grant":
                    conn.sendall(http_resp(200, '{"ID":"77","TTL":"60"}'))
                elif path == "/v3/lease/timetolive":
                    conn.sendall(http_resp(200, '{"TTL":"55"}'))
                elif path == "/v3/lease/keepalive":
                    conn.sendall(http_resp(200, '{"result":{"ID":"77"}}'))
                elif path == "/v3/lease/revoke":
                    conn.sendall(http_resp(200, '{}'))
                elif path == "/v3/cluster/member/list":
                    conn.sendall(http_resp(200, '{"members":[{"name":"m1"}]}'))
                elif path == "/v3/maintenance/status":
                    conn.sendall(http_resp(200, '{"version":"3.5.0"}'))
                elif path == "/v3/kv/compaction":
                    conn.sendall(http_resp(200, '{}'))
                else:
                    raise AssertionError(f"unexpected etcd path: {path}")

        source = '''@main
#etcd
#os
#strings
fn main() int {
    $c := etcd.open(os.getenv("E_EP"))
    tok := c.authenticate("root", "pw") >>> (err) { << 1 }
    if tok != "etok-1" { << 2 }
    ml := c.member_list() >>> (err) { << 3 }
    st := c.status() >>> (err) { << 4 }
    if !strings.contains(&ml, "m1") || !strings.contains(&st, "3.5.0") { << 5 }
    if !c.compact(9) { << 6 }

    p := etcd.open_pool_token(os.getenv("E_EP"), tok, 2)
    rr := p.get_prefix("app/", 10) >>> (err) { << 7 }
    if rr.kvs.len != 1 || rr.kvs[0].key != "app/a" || rr.kvs[0].value != "1" || rr.revision != 9 { << 8 }
    cas1 := p.compare_and_swap("app/a", "1", "2") >>> (err) { << 9 }
    cas2 := p.compare_and_swap("app/a", "1", "3") >>> (err) { << 10 }
    if !cas1 || cas2 { << 11 }
    lid := p.lease_grant(60) >>> (err) { << 12 }
    ttl := p.lease_ttl(lid) >>> (err) { << 13 }
    if lid != 77 || ttl != 55 { << 14 }
    pia := p.put_if_absent("app/lock", "owner", lid) >>> (err) { << 15 }
    if !pia { << 15 }
    _ := p.lease_keepalive(lid) >>> (err) { << 16 }
    _ := p.lease_revoke(lid) >>> (err) { << 17 }
    del := p.delete_prefix("app/") >>> (err) { << 18 }
    if del != 2 { << 19 }
    p.close()
    println("etcd phase6 ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=6) as (ep, _):
            out = self.build_and_run(source, ["etcd"], runtime_env={"E_EP": ep})
            self.assertIn("etcd phase6 ok", out)

    def test_consul_phase6_kv_cas_recurse_sessions_locks_checks_healthy(self):
        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                self.assertEqual(headers.get("x-consul-token"), "ctok")
                v_b64 = base64.b64encode(b"db-host").decode()
                if path == "/v1/kv/cfg/db" and method == "GET":
                    conn.sendall(http_resp(200, json.dumps([{"Key": "cfg/db", "Value": v_b64, "CreateIndex": 1, "ModifyIndex": 12, "LockIndex": 0, "Flags": 0, "Session": ""}])))
                elif path == "/v1/kv/cfg/?recurse" and method == "GET":
                    conn.sendall(http_resp(200, json.dumps([{"Key": "cfg/db", "Value": v_b64, "CreateIndex": 1, "ModifyIndex": 12}])))
                elif path == "/v1/kv/cfg/db?cas=12":
                    conn.sendall(http_resp(200, "true"))
                elif path == "/v1/kv/cfg/db?cas=9":
                    conn.sendall(http_resp(200, "false"))
                elif path == "/v1/kv/cfg/db?index=12&wait=5s":
                    conn.sendall(http_resp(200, json.dumps([{"Key": "cfg/db", "Value": v_b64, "ModifyIndex": 13}])))
                elif path == "/v1/session/create":
                    conn.sendall(http_resp(200, '{"ID":"sid-9"}'))
                elif path == "/v1/session/renew/sid-9":
                    conn.sendall(http_resp(200, '[{"ID":"sid-9"}]'))
                elif path == "/v1/kv/locks/l1?acquire=sid-9":
                    conn.sendall(http_resp(200, "true"))
                elif path == "/v1/kv/locks/l1?release=sid-9":
                    conn.sendall(http_resp(200, "true"))
                elif path == "/v1/session/destroy/sid-9":
                    conn.sendall(http_resp(200, "true"))
                elif path == "/v1/kv/cfg/?recurse" and method == "DELETE":
                    conn.sendall(http_resp(200, "true"))
                elif path == "/v1/agent/service/register":
                    obj = json.loads(body)
                    self.assertEqual(obj["Tags"], ["v2"])
                    conn.sendall(http_resp(200, ""))
                elif path.startswith("/v1/agent/check/pass/service:api-1") or path.startswith("/v1/agent/check/fail/service:api-1"):
                    conn.sendall(http_resp(200, ""))
                elif path == "/v1/health/service/api?passing=true&tag=v2":
                    conn.sendall(http_resp(200, '[{"Service":{"ID":"api-1","Service":"api","Address":"10.0.0.1","Port":8080,"Tags":["v2"]},"Checks":[{"Status":"passing"}]}]'))
                else:
                    raise AssertionError(f"unexpected consul req: {method} {path}")

        source = '''@main
#consul
#os
fn main() int {
    p := consul.open_pool(os.getenv("CON_EP"), "ctok", 2)
    kv := p.get_kv_pair("cfg/db") >>> (err) { << 1 }
    if kv.value != "db-host" || kv.modify_index != 12 { << 2 }
    lst := p.list_kv("cfg/") >>> (err) { << 3 }
    if lst.len != 1 || lst[0].key != "cfg/db" { << 4 }
    if !p.put_kv_cas("cfg/db", "next", 12) || p.put_kv_cas("cfg/db", "stale", 9) { << 5 }
    sid := p.create_session("leader", "30s", "release") >>> (err) { << 6 }
    if sid != "sid-9" || !p.renew_session(sid + "") { << 7 }
    if !p.acquire_kv_lock("locks/l1", "n1", sid + "") || !p.release_kv_lock("locks/l1", "n1", sid + "") { << 8 }
    if !p.destroy_session(sid + "") { << 9 }
    if !p.delete_kv_prefix("cfg/") { << 10 }
    if !p.register_service_with_check("api-1", "api", "10.0.0.1", 8080, ["v2"], "", "", "15s") { << 11 }
    hs := p.healthy_services("api", "v2") >>> (err) { << 12 }
    if hs.len != 1 || hs[0].port != 8080 || !hs[0].passing { << 13 }
    p.close()

    $c := consul.open_auth(os.getenv("CON_EP"), "ctok")
    if !c.pass_ttl_check("service:api-1", "ok") || !c.fail_ttl_check("service:api-1", "err") { << 14 }
    wk := c.watch_kv("cfg/db", 12, "5s") >>> (err) { << 15 }
    if wk.modify_index != 13 { << 16 }
    println("consul phase6 ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=4) as (ep, _):
            out = self.build_and_run(source, ["consul"], runtime_env={"CON_EP": ep})
            self.assertIn("consul phase6 ok", out)

    def test_nacos_phase6_login_namespace_encoding_listener_beat_discovery(self):
        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                if path == "/nacos/v1/auth/login":
                    conn.sendall(http_resp(200, '{"accessToken":"ntok-1"}'))
                elif path == "/nacos/v1/cs/configs" and method == "POST":
                    form = parse_qs(body)
                    self.assertEqual(form["dataId"], ["app&1"])
                    self.assertEqual(form["group"], ["grp=a"])
                    self.assertEqual(form["content"], ["k=a+b&c=1"])
                    self.assertEqual(form["type"], ["yaml"])
                    self.assertEqual(form["tenant"], ["ns prod"])
                    self.assertEqual(form["accessToken"], ["ntok-1"])
                    conn.sendall(http_resp(200, "true"))
                elif path.startswith("/nacos/v1/cs/configs?") and method == "GET":
                    conn.sendall(http_resp(200, "k=a+b&c=1"))
                elif path.startswith("/nacos/v1/cs/configs/listener"):
                    self.assertEqual(headers.get("long-pulling-timeout"), "5000")
                    conn.sendall(http_resp(200, "app%261%02grp%3Da%01"))
                elif path.startswith("/nacos/v1/ns/instance/beat"):
                    self.assertIn("accessToken=ntok-1", path)
                    conn.sendall(http_resp(200, '{"clientBeatInterval":5000}'))
                elif path.startswith("/nacos/v1/ns/instance/list"):
                    self.assertIn("healthyOnly=true", path)
                    conn.sendall(http_resp(200, '{"hosts":[{"ip":"10.0.1.2","port":9001,"weight":2.0,"healthy":true,"enabled":true,"ephemeral":true,"clusterName":"DEFAULT","metadata":{"v":"1"}}]}'))
                else:
                    raise AssertionError(f"unexpected nacos req: {method} {path}")

        source = '''@main
#nacos
#os
fn main() int {
    c := nacos.open(os.getenv("NA_EP"), "ns prod")
    tok := c.login("nacos", "nacos") >>> (err) { << 1 }
    if tok != "ntok-1" { << 2 }

    p := nacos.open_pool_token(os.getenv("NA_EP"), "ns prod", tok, 2)
    if !p.publish_config_typed("app&1", "grp=a", "k=a+b&c=1", "yaml") { << 3 }
    cfg := p.get_config("app&1", "grp=a") >>> (err) { << 4 }
    if cfg != "k=a+b&c=1" { << 5 }
    ch := p.listen_config("app&1", "grp=a", "md5old", 5000) >>> (err) { << 6 }
    if !ch { << 6 }
    if !p.send_beat("orders", "10.0.1.2", 9001, "DEFAULT_GROUP", "2.0") { << 7 }
    insts := p.list_instances("orders", "DEFAULT_GROUP", true) >>> (err) { << 8 }
    if insts.len != 1 || insts[0].ip != "10.0.1.2" || insts[0].port != 9001 || !insts[0].healthy { << 9 }
    best := p.select_healthy_instance("orders", "DEFAULT_GROUP") >>> (err) { << 10 }
    if best.ip != "10.0.1.2" { << 11 }
    p.close()
    println("nacos phase6 ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=4) as (ep, _):
            out = self.build_and_run(source, ["nacos"], runtime_env={"NA_EP": ep})
            self.assertIn("nacos phase6 ok", out)


if __name__ == "__main__":
    unittest.main()

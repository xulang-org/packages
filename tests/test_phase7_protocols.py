"""Phase 7-A verification tests for dns, smtp, websocket, and zookeeper."""
import base64
import contextlib
import hashlib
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


class Phase7ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runpy
        checker = runpy.run_path(str(PACKAGES / "scripts/check_product_compiler.py"))
        checker["main"]()

    def build_and_run(self, source: str, packages, runtime_env=None, timeout: int = 30):
        with tempfile.TemporaryDirectory(prefix="xu-phase7-") as path:
            work = Path(path)
            for name in packages:
                source = source.replace(f"#{name}\n", f'{name} #"github.com/xulang-org/packages/{name}"\n')
            (work / "main.xu").write_text(source)
            (work / "xu.xun").write_text(
                f'module: phase7_test\nversion: !ver 0.1.0\nrequire:\n  "github.com/xulang-org/packages": file:{PACKAGES}\n'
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

    def test_dns_phase7_multi_rr_compression_txid_pool_and_dot(self):
        def enc_name(domain: str) -> bytes:
            out = b""
            for part in domain.split("."):
                b = part.encode()
                out += bytes([len(b)]) + b
            return out + b"\x00"

        def dec_qname(pkt: bytes, off: int):
            parts = []
            while off < len(pkt):
                n = pkt[off]
                off += 1
                if n == 0:
                    break
                parts.append(pkt[off:off + n].decode())
                off += n
            return ".".join(parts), off

        def handle_dns(conn):
            while True:
                try:
                    lhdr = exact(conn, 2)
                except EOFError:
                    break
                qlen = struct.unpack(">H", lhdr)[0]
                qpkt = exact(conn, qlen)
                tx_id = struct.unpack(">H", qpkt[:2])[0]
                qname, qend = dec_qname(qpkt, 12)
                qtype, qclass = struct.unpack(">HH", qpkt[qend:qend + 4])
                question = qpkt[12:qend + 4]

                if qname == "badtx.example":
                    resp_pkt = struct.pack(">HHHHHH", tx_id ^ 1, 0x8180, 1, 0, 0, 0) + question
                elif qname == "missing.example":
                    resp_pkt = struct.pack(">HHHHHH", tx_id, 0x8183, 1, 0, 0, 0) + question
                else:
                    if qtype == 1:  # A
                        rdata = socket.inet_aton("93.184.216.34")
                    elif qtype == 28:  # AAAA
                        rdata = socket.inet_pton(socket.AF_INET6, "2001:db8::1")
                    elif qtype == 5:  # CNAME
                        rdata = enc_name("edge.example.com")
                    elif qtype == 2:  # NS
                        rdata = enc_name("ns1.example.com")
                    elif qtype == 12:  # PTR
                        rdata = enc_name("host.example.com")
                    elif qtype == 16:  # TXT
                        s1, s2 = b"v=spf1 ", b"~all"
                        rdata = bytes([len(s1)]) + s1 + bytes([len(s2)]) + s2
                    elif qtype == 15:  # MX
                        rdata = struct.pack(">H", 10) + enc_name("mail.example.com")
                    elif qtype == 33:  # SRV
                        rdata = struct.pack(">HHH", 5, 20, 8443) + enc_name("svc.example.com")
                    else:
                        rdata = b""
                    ans = b"\xc0\x0c" + struct.pack(">HHIH", qtype, qclass, 300, len(rdata)) + rdata
                    resp_pkt = struct.pack(">HHHHHH", tx_id, 0x8580, 1, 1, 0, 0) + question + ans
                conn.sendall(struct.pack(">H", len(resp_pkt)) + resp_pkt)

        with tempfile.TemporaryDirectory(prefix="xu-dns-tls-") as td:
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
                        handle_dns(tconn)

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#dns
#crypto/tls
#crypto/x509
#os
fn try_bad_tx(ep string) bool {{
    c := dns.client(ep)
    _ := c.query("badtx.example", dns.TYPE_A) >>> (err) {{ << false }}
    << true
}}
fn main() int {{
    ep := os.getenv("D_EP")
    if try_bad_tx(ep) {{ << 1 }}
    c := dns.client(ep)
    nx := c.resolve_aaaa("missing.example") >>> (err) {{ << 2 }}
    if nx.len != 0 {{ << 3 }}
    ns := c.resolve_ns("example.com") >>> (err) {{ << 4 }}
    if ns.len != 1 || ns[0] != "ns1.example.com" {{ << 5 }}
    ptr := c.resolve_ptr("34.216.184.93.in-addr.arpa") >>> (err) {{ << 6 }}
    if ptr.len != 1 || ptr[0] != "host.example.com" {{ << 7 }}

    p := dns.pool(os.getenv("D_EP"), 2)
    a4 := p.resolve_a("example.com") >>> (err) {{ << 8 }}
    a6 := p.resolve_aaaa("example.com") >>> (err) {{ << 9 }}
    cn := p.resolve_cname("www.example.com") >>> (err) {{ << 10 }}
    tx := p.resolve_txt("example.com") >>> (err) {{ << 11 }}
    mx := p.resolve_mx("example.com") >>> (err) {{ << 12 }}
    sv := p.resolve_srv("_https._tcp.example.com") >>> (err) {{ << 13 }}
    if a4.len != 1 || a4[0] != "93.184.216.34" {{ << 14 }}
    if a6.len != 1 || a6[0] != "2001:0db8:0000:0000:0000:0000:0000:0001" {{ << 15 }}
    if cn.len != 1 || cn[0] != "edge.example.com" {{ << 16 }}
    if tx.len != 1 || tx[0] != "v=spf1 ~all" {{ << 17 }}
    if mx.len != 1 || mx[0].priority != 10 || mx[0].host != "mail.example.com" {{ << 18 }}
    if sv.len != 1 || sv[0].priority != 5 || sv[0].weight != 20 || sv[0].port != 8443 || sv[0].target != "svc.example.com" {{
        << 19
    }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 20 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 21 }}
    $tc := dns.tls_connect_config("localhost:{tls_port}", 853, tcfg) >>> (err) {{ << 22 }}
    ta4 := tc.resolve_a("example.com") >>> (err) {{ << 23 }}
    ta6 := tc.resolve_aaaa("example.com") >>> (err) {{ << 24 }}
    tmx := tc.resolve_mx("example.com") >>> (err) {{ << 25 }}
    if ta4.len != 1 || ta4[0] != "93.184.216.34" || ta6.len != 1 || tmx[0].host != "mail.example.com" {{
        << 26
    }}
    _ := tc.close() >>> (err) {{ << 27 }}
    println("dns phase7 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_dns(conn), accept_count=6) as (ep, _):
                out = self.build_and_run(source, ["dns"], runtime_env={"D_EP": ep})
                self.assertIn("dns phase7 ok", out)
            t_thread.join(timeout=5)

    def test_smtp_phase7_dot_stuffing_mime_attachments_auth_plain_starttls_and_smtps(self):
        plain_rcpts = []
        plain_datas = []
        starttls_datas = []
        smtps_datas = []

        def rline(conn):
            buf = bytearray()
            while True:
                ch = conn.recv(1)
                if not ch:
                    return None
                buf += ch
                if buf.endswith(b"\r\n"):
                    return bytes(buf).decode()

        def rdata_block(conn):
            lines = []
            while True:
                ln = rline(conn)
                if ln is None:
                    raise EOFError("eof in DATA")
                if ln == ".\r\n":
                    break
                if ln.startswith(".."):
                    ln = ln[1:]
                lines.append(ln)
            return "".join(lines)

        def run_smtp_session(conn, starttls_ctx, rcpt_out, data_out, is_tls=False):
            conn.sendall(b"220 mock.smtp ESMTP\r\n")
            while True:
                line = rline(conn)
                if line is None:
                    break
                cmd = line.strip()
                up = cmd.upper()
                if up.startswith("EHLO "):
                    caps = ["250-mock.smtp", "250-AUTH PLAIN"]
                    if starttls_ctx is not None and not is_tls:
                        caps.append("250 STARTTLS")
                    else:
                        caps.append("250 SIZE 10485760")
                    conn.sendall(("\r\n".join(caps) + "\r\n").encode())
                elif up == "STARTTLS":
                    conn.sendall(b"220 Ready to start TLS\r\n")
                    tconn = starttls_ctx.wrap_socket(conn, server_side=True)
                    conn = tconn
                    is_tls = True
                elif up.startswith("AUTH PLAIN "):
                    token = cmd[11:]
                    self.assertEqual(base64.b64decode(token), b"\x00alice\x00s3cr3t")
                    conn.sendall(b"235 Authentication successful\r\n")
                elif up.startswith("MAIL FROM:"):
                    conn.sendall(b"250 OK\r\n")
                elif up.startswith("RCPT TO:"):
                    rcpt_out.append(cmd[8:])
                    conn.sendall(b"250 OK\r\n")
                elif up == "DATA":
                    conn.sendall(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                    data_out.append(rdata_block(conn))
                    conn.sendall(b"250 Queued\r\n")
                elif up in ("NOOP", "RSET"):
                    conn.sendall(b"250 OK\r\n")
                elif up == "QUIT":
                    conn.sendall(b"221 Bye\r\n")
                    break
                else:
                    raise AssertionError(f"unexpected SMTP cmd: {cmd}")
            return conn

        with tempfile.TemporaryDirectory(prefix="xu-smtp-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)

            stls_listener = socket.socket()
            stls_listener.bind(("127.0.0.1", 0))
            stls_port = stls_listener.getsockname()[1]
            stls_listener.listen(2)

            smtps_listener = socket.socket()
            smtps_listener.bind(("127.0.0.1", 0))
            smtps_port = smtps_listener.getsockname()[1]
            smtps_listener.listen(2)

            def serve_starttls():
                with stls_listener:
                    raw, _ = stls_listener.accept()
                    wrapped = run_smtp_session(raw, ssl_ctx, [], starttls_datas, is_tls=False)
                    wrapped.close()

            def serve_smtps():
                with smtps_listener:
                    raw, _ = smtps_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        run_smtp_session(tconn, None, [], smtps_datas, is_tls=True)

            t1 = threading.Thread(target=serve_starttls, daemon=True)
            t2 = threading.Thread(target=serve_smtps, daemon=True)
            t1.start()
            t2.start()

            source = f'''@main
#smtp
#crypto/tls
#crypto/x509
#os
fn try_crlf_inject(c smtp.SmtpClient) bool {{
    bad := smtp.Message{{from: "a@x.com", to: "b@x.com", subject: "hi\\r\\nBcc: evil@x.com", body: "test"}}
    _ := c.send_mail(bad) >>> (err) {{ << false }}
    << true
}}
fn main() int {{
    c := smtp.client_auth(os.getenv("SM_EP"), "alice", "s3cr3t")
    if try_crlf_inject(c) {{ << 1 }}

    p := smtp.open_pool_auth(os.getenv("SM_EP"), "alice", "s3cr3t", 2)
    if !p.ping() {{ << 2 }}
    $rm := smtp.default_rich_message("alice@x.com", ["to@x.com"], "Report", "Line 1\\n.leading dot\\nLine 3")
    rm.cc = ["cc@x.com"]
    rm.bcc = ["secret@x.com"]
    rm.reply_to = "reply@x.com"
    rm.html_body = "<p>Hi</p>"
    $hdrs := map[string]string{{}}
    hdrs["X-Mailer"] = "XuSMTP"
    rm.headers = hdrs
    att := smtp.Attachment{{filename: "note.txt", content_type: "text/plain", data: "hello att"}}
    rm.attachments = [att]
    srm := p.send_rich_mail(rm) >>> (err) {{ << 3 }}
    if !srm {{ << 4 }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 5 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 6 }}
    $tc := smtp.connect_starttls("localhost:{stls_port}", "xu.test", "alice", "s3cr3t", tcfg) >>> (err) {{
        println(err.msg())
        << 7
    }}
    ok1 := tc.send_mail(smtp.Message{{from: "a@x.com", to: "b@x.com", subject: "STARTTLS", body: ".dotline"}}) >>> (err) {{ << 8 }}
    np := tc.noop() >>> (err) {{ << 9 }}
    if !ok1 || !np {{ << 9 }}
    _ := tc.quit()

    $tcfg2 := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg2.root_cas, &pem) >>> (err) {{ << 10 }}
    $sc := smtp.tls_connect_config("localhost:{smtps_port}", 465, tcfg2) >>> (err) {{ << 11 }}
    hs := sc.handshake("xu.test", "alice", "s3cr3t") >>> (err) {{ << 12 }}
    if !hs {{ << 13 }}
    ok2 := sc.send_mail(smtp.Message{{from: "a@x.com", to: "b@x.com", subject: "SMTPS", body: "secure ok"}}) >>> (err) {{ << 14 }}
    if !ok2 {{ << 15 }}
    _ := sc.quit()
    println("smtp phase7 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: run_smtp_session(conn, None, plain_rcpts, plain_datas), accept_count=2) as (ep, _):
                out = self.build_and_run(source, ["smtp"], runtime_env={"SM_EP": ep})
                self.assertIn("smtp phase7 ok", out)
            t1.join(timeout=5)
            t2.join(timeout=5)

            self.assertEqual(plain_rcpts, ["<to@x.com>", "<cc@x.com>", "<secret@x.com>"])
            self.assertIn("\r\n.leading dot\r\n", plain_datas[0])
            self.assertNotIn("secret@x.com", plain_datas[0])
            self.assertIn("multipart/mixed", plain_datas[0])
            self.assertIn("multipart/alternative", plain_datas[0])
            self.assertIn(base64.b64encode(b"hello att").decode(), plain_datas[0])
            self.assertIn(".dotline", starttls_datas[0])
            self.assertIn("secure ok", smtps_datas[0])

    def test_websocket_phase7_random_mask_fragmentation_headers_subprotocol_close_and_wss(self):
        seen_masks = []
        seen_headers = []

        def read_ws_frame(conn):
            b0, b1 = exact(conn, 2)
            fin = (b0 & 128) != 0
            opcode = b0 & 15
            masked = (b1 & 128) != 0
            ln = b1 & 127
            if ln == 126:
                ln = struct.unpack(">H", exact(conn, 2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", exact(conn, 8))[0]
            mask = exact(conn, 4) if masked else b""
            if masked:
                seen_masks.append(mask)
            raw = exact(conn, ln) if ln > 0 else b""
            if masked:
                raw = bytes(b ^ mask[i % 4] for i, b in enumerate(raw))
            return fin, opcode, raw

        def mk_ws_frame(opcode: int, payload: bytes, fin: bool = True) -> bytes:
            b0 = (0x80 if fin else 0) | (opcode & 0x0F)
            n = len(payload)
            if n <= 125:
                hdr = bytes([b0, n])
            elif n <= 65535:
                hdr = bytes([b0, 126]) + struct.pack(">H", n)
            else:
                hdr = bytes([b0, 127]) + struct.pack(">Q", n)
            return hdr + payload

        def do_ws_handshake(conn, push_welcome: bool):
            req = b""
            while b"\r\n\r\n" not in req:
                ch = conn.recv(4096)
                if not ch:
                    return False
                req += ch
            hdr_map = {}
            for ln in req.decode().split("\r\n")[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    hdr_map[k.strip().lower()] = v.strip()
            seen_headers.append(hdr_map)
            sec_key = hdr_map["sec-websocket-key"]
            acc = base64.b64encode(hashlib.sha1((sec_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
            extra = "Sec-WebSocket-Protocol: chat.v2\r\nX-Server: xu-ws\r\n" if "x-auth" in hdr_map else ""
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {acc}\r\n"
                f"{extra}\r\n"
            ).encode()
            if push_welcome:
                resp += mk_ws_frame(1, b"welcome", True)
            conn.sendall(resp)
            return True

        def handle_plain_ws(conn, idx):
            if not do_ws_handshake(conn, push_welcome=(idx == 0)):
                return
            if idx == 0:
                # 1. Read fragmented text "hello-" + "world" from client
                fin1, op1, p1 = read_ws_frame(conn)
                fin2, op2, p2 = read_ws_frame(conn)
                self.assertEqual((fin1, op1, p1), (False, 1, b"hello-"))
                self.assertEqual((fin2, op2, p2), (True, 0, b"world"))
                # 2. Send fragmented response with interleaved PING in middle
                conn.sendall(mk_ws_frame(1, b"part1-", False))
                conn.sendall(mk_ws_frame(9, b"hb", True))
                fin_p, op_p, pp = read_ws_frame(conn)
                self.assertEqual((fin_p, op_p, pp), (True, 10, b"hb"))
                conn.sendall(mk_ws_frame(0, b"part2", True))
                # 3. Send CLOSE frame (code=1000, reason="bye")
                conn.sendall(mk_ws_frame(8, struct.pack(">H", 1000) + b"bye", True))
                fin_c, op_c, cp = read_ws_frame(conn)
                self.assertEqual((fin_c, op_c, cp), (True, 8, struct.pack(">H", 1000) + b"bye"))
            else:
                # Pool loop: ping + echo_binary
                while True:
                    try:
                        _fin, op, pl = read_ws_frame(conn)
                    except EOFError:
                        break
                    if op == 9:
                        conn.sendall(mk_ws_frame(10, pl, True))
                    elif op == 2:
                        conn.sendall(mk_ws_frame(2, pl, True))
                    elif op == 8:
                        break

        with tempfile.TemporaryDirectory(prefix="xu-ws-tls-") as td:
            cert, key = make_self_signed_cert(Path(td))
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert, keyfile=key)
            tls_listener = socket.socket()
            tls_listener.bind(("127.0.0.1", 0))
            tls_port = tls_listener.getsockname()[1]
            tls_listener.listen(2)

            def serve_wss():
                with tls_listener:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as tconn:
                        do_ws_handshake(tconn, push_welcome=False)
                        _f1, op1, p1 = read_ws_frame(tconn)
                        self.assertEqual((op1, p1), (1, b"wss-hello"))
                        tconn.sendall(mk_ws_frame(1, b"wss-reply", True))
                        _f2, op2, _p2 = read_ws_frame(tconn)
                        self.assertEqual(op2, 8)

            t_thread = threading.Thread(target=serve_wss, daemon=True)
            t_thread.start()

            source = f'''@main
#websocket
#crypto/tls
#crypto/x509
#os
fn main() int {{
    c := websocket.new_client("ws://" + os.getenv("W_EP") + "/chat")
    $opts := websocket.default_dial_options()
    $hdrs := map[string]string{{}}
    hdrs["X-Auth"] = "secret"
    opts.headers = hdrs
    opts.origin = "https://app.test"
    opts.subprotocols = ["chat.v2"]
    dr := c.connect_with_options(opts) >>> (err) {{ << 1 }}
    if dr.protocol != "chat.v2" || dr.headers["x-server"] != "xu-ws" {{ << 2 }}
    w1 := c.read_message(dr.fd) >>> (err) {{ << 3 }}
    if w1.opcode != websocket.OPCODE_TEXT || w1.payload != "welcome" {{ << 4 }}
    _ := c.send_fragmented_text(dr.fd, ["hello-", "world"]) >>> (err) {{ << 5 }}
    m2 := c.read_message(dr.fd) >>> (err) {{ << 6 }}
    if m2.opcode != websocket.OPCODE_TEXT || m2.payload != "part1-part2" {{ << 7 }}
    m3 := c.read_message(dr.fd) >>> (err) {{ << 8 }}
    if m3.opcode != websocket.OPCODE_CLOSE || m3.close_code != 1000 || m3.close_reason != "bye" {{ << 9 }}
    c.close_conn(dr.fd)

    p := websocket.open_pool("ws://" + os.getenv("W_EP") + "/chat", 2)
    if !p.ping() {{ << 10 }}
    eb := p.echo_binary("bin-ok") >>> (err) {{ << 11 }}
    if eb != "bin-ok" {{ << 12 }}
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 13 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 14 }}
    wc := websocket.new_client("wss://localhost:{tls_port}/wss")
    $sres := wc.connect_secure_config(tcfg, websocket.default_dial_options()) >>> (err) {{ << 15 }}
    if !wc.send_text_secure($&sres.conn, "wss-hello") {{ << 16 }}
    wtxt := wc.read_text_secure($&sres.conn) >>> (err) {{ << 17 }}
    if wtxt != "wss-reply" {{ << 18 }}
    _ := wc.send_close_secure($&sres.conn, websocket.CLOSE_NORMAL, "done")
    wc.close_secure($&sres.conn)
    println("websocket phase7 ok")
    << 0
}}
'''
            with tcp_server(handle_plain_ws, accept_count=3) as (ep, _):
                out = self.build_and_run(source, ["websocket"], runtime_env={"W_EP": ep})
                self.assertIn("websocket phase7 ok", out)
            t_thread.join(timeout=5)
            self.assertEqual(seen_headers[0]["origin"], "https://app.test")
            self.assertGreaterEqual(len(seen_masks), 4)
            self.assertTrue(any(m != b"\x4a\x8b\x2c\x6e" for m in seen_masks))

    def test_zookeeper_phase7_jute_session_crud_watches_sequential_4lw_and_tls(self):
        def zstr(s: bytes) -> bytes:
            return struct.pack(">i", len(s)) + s

        def zstat(version: int, dlen: int, nchild: int) -> bytes:
            return struct.pack(">qqqqiiiqiiq", 1, 2, 100, 200, version, 0, 0, 0, dlen, nchild, 2)

        def send_zk(conn, payload: bytes):
            conn.sendall(struct.pack(">i", len(payload)) + payload)

        def handle_zk(conn):
            peek = exact(conn, 4)
            if peek in (b"ruok", b"conf", b"envi", b"isro", b"stat", b"mntr"):
                rest = conn.recv(64)
                cmd = (peek + rest).decode().strip()
                if cmd == "ruok":
                    conn.sendall(b"imok")
                elif cmd == "conf":
                    conn.sendall(b"clientPort=2181\n")
                elif cmd == "envi":
                    conn.sendall(b"Environment:\nos.name=Darwin\n")
                elif cmd == "isro":
                    conn.sendall(b"rw")
                elif cmd == "stat":
                    conn.sendall(b"Mode: standalone\n")
                return

            creq_len = struct.unpack(">i", peek)[0]
            self.assertEqual(creq_len, 45)
            _creq = exact(conn, creq_len)
            send_zk(conn, struct.pack(">iiq", 0, 10000, 0x1234) + zstr(b"0123456789abcdef"))

            while True:
                try:
                    lh = exact(conn, 4)
                except EOFError:
                    break
                rlen = struct.unpack(">i", lh)[0]
                req = exact(conn, rlen)
                xid, opcode = struct.unpack(">ii", req[:8])
                body = req[8:]

                if opcode == 11:  # PING
                    send_zk(conn, struct.pack(">iqi", xid, 10, 0))
                elif opcode == -11:  # CLOSE
                    break
                elif opcode == 1:  # CREATE
                    plen = struct.unpack(">i", body[:4])[0]
                    path = body[4:4 + plen]
                    created = path + b"0000000001" if b"/seq-" in path else path
                    send_zk(conn, struct.pack(">iqi", xid, 11, 0) + zstr(created))
                elif opcode == 4:  # GET_DATA -> inject watch notification BEFORE reply!
                    send_zk(conn, struct.pack(">iqi", -1, -1, 0) + struct.pack(">ii", 3, 3) + zstr(b"/nodes/a"))
                    val = b"payload-v1"
                    send_zk(conn, struct.pack(">iqi", xid, 12, 0) + zstr(val) + zstat(1, len(val), 0))
                elif opcode == 5:  # SET_DATA
                    plen = struct.unpack(">i", body[:4])[0]
                    pos = 4 + plen
                    dlen = struct.unpack(">i", body[pos:pos + 4])[0]
                    ver = struct.unpack(">i", body[pos + 4 + dlen: pos + 8 + dlen])[0]
                    if ver == 99:
                        send_zk(conn, struct.pack(">iqi", xid, 13, -103))
                    else:
                        send_zk(conn, struct.pack(">iqi", xid, 13, 0) + zstat(ver + 1, dlen, 0))
                elif opcode == 3:  # EXISTS
                    plen = struct.unpack(">i", body[:4])[0]
                    path = body[4:4 + plen]
                    if path == b"/missing":
                        send_zk(conn, struct.pack(">iqi", xid, 14, -101))
                    else:
                        send_zk(conn, struct.pack(">iqi", xid, 14, 0) + zstat(2, 10, 1))
                elif opcode == 8:  # GET_CHILDREN
                    send_zk(conn, struct.pack(">iqi", xid, 15, 0) + struct.pack(">i", 2) + zstr(b"c1") + zstr(b"c2"))
                elif opcode == 9:  # SYNC
                    send_zk(conn, struct.pack(">iqi", xid, 16, 0) + zstr(b"/nodes"))
                elif opcode == 2:  # DELETE
                    send_zk(conn, struct.pack(">iqi", xid, 17, 0))
                    send_zk(conn, struct.pack(">iqi", -1, -1, 0) + struct.pack(">ii", 2, 3) + zstr(b"/nodes/a"))
                else:
                    raise AssertionError(f"unexpected zk opcode {opcode}")

        with tempfile.TemporaryDirectory(prefix="xu-zk-tls-") as td:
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
                        handle_zk(tconn)

            t_thread = threading.Thread(target=serve_tls, daemon=True)
            t_thread.start()

            source = f'''@main
#zookeeper
#crypto/tls
#crypto/x509
#os
#strings
fn try_bad_ver(s $&zookeeper.Session) bool {{
    _ := s.set_data("/nodes/a", "x", 99) >>> (err) {{ << false }}
    << true
}}
fn main() int {{
    p := zookeeper.open_pool(os.getenv("Z_EP"), 2)
    cf := p.conf() >>> (err) {{ << 1 }}
    ev := p.envi() >>> (err) {{ << 2 }}
    ro := p.isro() >>> (err) {{ << 3 }}
    if !strings.contains(&cf, "clientPort") || !strings.contains(&ev, "Environment") || ro != "rw" {{
        << 4
    }}
    $s := p.open_session(10000) >>> (err) {{ << 5 }}
    if s.session_id == 0 || !s.ping() {{ << 6 }}
    cpath := s.create("/nodes/seq-", "v0", zookeeper.MODE_EPHEMERAL_SEQUENTIAL) >>> (err) {{ << 7 }}
    if cpath != "/nodes/seq-0000000001" {{ << 8 }}
    nd := s.get_data("/nodes/a", true) >>> (err) {{ << 9 }}
    if nd.data != "payload-v1" || nd.stat.version != 1 {{ << 10 }}
    evs := s.drain_events()
    if evs.len != 1 || evs[0].event_type != zookeeper.EVENT_NODE_DATA_CHANGED || evs[0].path != "/nodes/a" {{
        << 11
    }}
    if try_bad_ver($&s) {{ << 12 }}
    st := s.set_data("/nodes/a", "v2", 1) >>> (err) {{ << 13 }}
    if st.version != 2 {{ << 14 }}
    ex1 := s.exists("/missing", false) >>> (err) {{ << 15 }}
    ex2 := s.exists("/nodes/a", false) >>> (err) {{ << 16 }}
    if ex1 || !ex2 {{ << 17 }}
    ch := s.get_children("/nodes", false) >>> (err) {{ << 18 }}
    if ch.len != 2 || ch[1] != "c2" {{ << 19 }}
    sy := s.sync("/nodes") >>> (err) {{ << 20 }}
    if sy != "/nodes" {{ << 21 }}
    del := s.delete("/nodes/a", 2) >>> (err) {{ << 22 }}
    if !del {{ << 23 }}
    wev := s.wait_event() >>> (err) {{ << 24 }}
    if wev.event_type != zookeeper.EVENT_NODE_DELETED || wev.path != "/nodes/a" {{ << 25 }}
    _ := s.close()
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 26 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 27 }}
    $tc := zookeeper.tls_connect_config("localhost:{tls_port}", 2281, tcfg) >>> (err) {{ << 28 }}
    if !tc.ruok() {{ << 29 }}
    _ := tc.close() >>> (err) {{ << 30 }}
    println("zookeeper phase7 ok")
    << 0
}}
'''
            with tcp_server(lambda conn, _idx: handle_zk(conn), accept_count=5) as (ep, _):
                out = self.build_and_run(source, ["zookeeper"], runtime_env={"Z_EP": ep})
                self.assertIn("zookeeper phase7 ok", out)
            t_thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()

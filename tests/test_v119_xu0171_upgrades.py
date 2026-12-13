import gzip
import http.server
import json
import os
import shutil
import socket
import socketserver
import ssl
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("XU_ROOT", str(ROOT.parent / "xu"))).resolve()
XU = Path(os.environ.get("XU", str(REPO / "bin" / "xu"))).resolve()


def _xu_env(work: Path) -> dict:
    env = dict(
        os.environ,
        XUPATH="",
        XU_ROOT=str(REPO),
        XU_STDLIB_ROOT=str(REPO / "src"),
        XU_PACKAGES_ROOT=str(ROOT),
        XU_CACHE=str(work / "cache"),
        XU_TASK_POLL="0",
    )
    for key in ("XUOS", "XUARCH", "XU_HEAP_STATS"):
        env.pop(key, None)
    return env


def _build_xu(work: Path, name: str, source: str) -> Path:
    proj = work / name
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "xu.xun").write_text(
        f'module: {name}\nversion: !ver 0.1.0\nxu: !ver 0.17.1\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n'
    )
    (proj / "main.xu").write_text(source)
    exe = work / (name + "_bin")
    res = subprocess.run(
        [str(XU), "build", str(proj / "main.xu"), "-o", str(exe)],
        cwd=proj,
        env=_xu_env(work),
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode != 0:
        raise AssertionError(res.stdout + res.stderr)
    if os.uname().sysname == "Darwin":
        subprocess.run(["codesign", "--force", "--sign", "-", str(exe)], check=True, capture_output=True)
    return exe


class _KeepAliveHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Xu0171PackagesUpgradeTests(unittest.TestCase):
    def test_module_file_size_budget_under_2000_lines(self):
        offenders = []
        for xu_file in sorted(ROOT.glob("*/*.xu")):
            n_lines = len(xu_file.read_text(encoding="utf-8").splitlines())
            if n_lines >= 2000:
                offenders.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(offenders, [], f"Files exceeding 2000-line budget: {offenders}")

    def test_p0_p1_sql_context_ffi_gpu_yaml_and_rag_compact(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v119_core_"))
        try:
            exe = _build_xu(
                work,
                "v119_core_check",
                rf'''@main
#compress/brotli
#compress/gzip
#compress/zstd
#context
#database/sql
#database/sql/driver
#errors
#ffi
#strings
agent #"github.com/xulang-org/packages/agent"
gpu #"github.com/xulang-org/packages/gpu"
rag #"github.com/xulang-org/packages/rag"
sqlite #"github.com/xulang-org/packages/sqlite"
transport #"github.com/xulang-org/packages/transport"

fn run() int {{
    // 1. P0: sqlite driver exec_context / query_context / last_error + FFI slot coexistence
    unsafe {{
        pbuf := ffi.malloc(16)
        if ffi.is_null(pbuf) {{ >> errors.new("ffi.malloc failed") }}
        ffi.memset(pbuf, 42, 16)
        ffi.free(pbuf)
    }}

    db_path := "{work}/p0_ctx.db"
    conn := sqlite.open(db_path + "")
    bg := context.background()
    r1 := conn.exec_context(&bg, "CREATE TABLE t_ctx (id INTEGER PRIMARY KEY, name TEXT)", []driver.NamedValue{{}})
    if r1.err.len > 0 {{ >> errors.new("exec_context create failed: " + r1.err) }}
    r2 := conn.exec_context(&bg, "INSERT INTO t_ctx (id, name) VALUES (?, ?)", [
        driver.NamedValue{{name: "", ordinal: 1, value: 7}},
        driver.NamedValue{{name: "", ordinal: 2, value: "xu0171"}}
    ])
    if r2.err.len > 0 || r2.rows_affected != 1 {{ >> errors.new("exec_context insert failed") }}
    q1 := conn.query_context(&bg, "SELECT name FROM t_ctx WHERE id = ?", [
        driver.NamedValue{{name: "", ordinal: 1, value: 7}}
    ])
    if q1.err.len > 0 || q1.cells.len != 1 || !strings.contains(&q1.cells[0], "xu0171") {{
        >> errors.new("query_context mismatch")
    }}
    $cxl := context.with_cancel()
    cxl.cancel()
    q_cxl := conn.query_context(&cxl.ctx, "SELECT name FROM t_ctx", []driver.NamedValue{{}})
    stmt_cxl := conn.prepare_context(&cxl.ctx, "SELECT name FROM t_ctx")
    if q_cxl.err.len == 0 || stmt_cxl.last_error().len == 0 {{
        >> errors.new("canceled context did not populate error")
    }}
    _ := stmt_cxl.close()
    _ := conn.close()

    // Verify database/sql pool over upgraded driver
    $sdb := sql.open(sqlite.driver(), db_path) >>>
    $rows := sdb.query_context(&bg, "SELECT id, name FROM t_ctx WHERE id = ?", 7) >>>
    if !rows.next() {{ >> errors.new("sql.DB query_context empty") }}
    rows.close()
    _ := sdb.close() >>>

    // 2. P1: transport Content-Encoding decompression (gzip / zstd / brotli) + ByteView header_value
    pat1 := "Xu-0.17.1-HTTP-Compression-Payload!"
    sample := strings.repeat(&pat1, 40)
    gz_b := gzip.compress(&sample) >>>
    zs_b := zstd.compress(&sample) >>>
    br_b := brotli.compress(&sample) >>>
    if (transport.decompress_body(&"gzip", &gz_b, 65536) >>>) != sample {{ >> errors.new("gzip decompress_body mismatch") }}
    if (transport.decompress_body(&"zstd", &zs_b, 65536) >>>) != sample {{ >> errors.new("zstd decompress_body mismatch") }}
    if (transport.decompress_body(&"br", &br_b, 65536) >>>) != sample {{ >> errors.new("brotli decompress_body mismatch") }}
    raw_hdrs := "HTTP/1.1 200 OK\r\nContent-Encoding: zstd\r\nX-Custom-Token:  abc-123 \r\nRetry-After: 2"
    if transport.header_value(&raw_hdrs, "x-custom-token") != "abc-123" {{
        >> errors.new("ByteView header_value mismatch")
    }}

    // 3. P1: gpu.F32Matrix zero-boxing write_f32 / copy_f32 / to_f32 / write_u8
    $gdev := gpu.open_backend("cpu") >>>
    $gm := gdev.matrix_f32(2, 3) >>>
    in_f32 := [f32(1.5), f32(-2.25), f32(3.0), f32(4.5), f32(0.0), f32(8.125)]
    _ := gm.write_f32(&in_f32) >>>
    out_f32 := gm.to_f32() >>>
    if out_f32.len != 6 || out_f32[0] != f32(1.5) || out_f32[1] != f32(-2.25) || out_f32[5] != f32(8.125) {{
        >> errors.new("gpu.F32Matrix CPU write_f32/to_f32 mismatch")
    }}
    _ := gm.close() >>>
    _ := gdev.close() >>>

    bks := gpu.detect_backends()
    if bks.len > 0 && bks[0] == "metal" {{
        $mdev := gpu.open_backend("metal") >>>
        $mm := mdev.matrix_f32(2, 3) >>>
        _ := mm.write_f32(&in_f32) >>>
        mout := mm.to_f32() >>>
        if mout.len != 6 || mout[0] != f32(1.5) || mout[1] != f32(-2.25) || mout[5] != f32(8.125) {{
            >> errors.new("gpu.F32Matrix Metal write_f32/to_f32 mismatch")
        }}
        _ := mm.close() >>>
        _ := mdev.close() >>>
    }}

    // 4. P1/P3: agent SKILL.md YAML frontmatter (multiline |, tags seq, allowed-tools, metadata map)
    skill_md := "---\nname: k8s-diagnostics\ndescription: |\n  Multi-line Kubernetes cluster\n  troubleshooting workflow.\ntags:\n  - kubernetes\n  - sre\nallowed-tools: [kubectl_get, kubectl_logs]\nmetadata:\n  owner: platform-team\n  tier: prod\n---\n# Instructions\nRun pod checks first."
    sm := agent.parse_skill_markdown_meta(&skill_md, "/skills/k8s/SKILL.md")
    sk := agent.parse_skill_markdown(&skill_md, "/skills/k8s/SKILL.md")
    if sk.name != "k8s-diagnostics" || !strings.contains(&sk.description, "Multi-line Kubernetes cluster\ntroubleshooting workflow.") {{
        >> errors.new("YAML multiline skill description mismatch: " + sk.description)
    }}
    if sm.tags.len != 2 || sm.tags[0] != "kubernetes" || sm.allowed_tools.len != 2 || sm.allowed_tools[1] != "kubectl_logs" {{
        >> errors.new("YAML skill tags/allowed-tools mismatch")
    }}
    if sm.metadata.get_or("owner", "") != "platform-team" || sm.body != "# Instructions\nRun pod checks first." {{
        >> errors.new("YAML skill metadata/body mismatch")
    }}

    // 5. P3: rag.MemoryStore.compact_vectors() frees per-chunk duplicate vectors while preserving search
    $st := rag.new_store(3)
    _ := st.add_chunk("c1", "d1", "xu compiler simd", "s1", "{{}}", &[1.0, 0.0, 0.0]) >>>
    _ := st.add_chunk("c2", "d2", "kafka zstd batch", "s2", "{{}}", &[0.0, 1.0, 0.0]) >>>
    freed := st.compact_vectors()
    if freed != 6 || st.chunks[0].embedding.len != 0 {{
        >> errors.new("rag compact_vectors did not release duplicate slice")
    }}
    hits := st.search(&[1.0, 0.0, 0.0], 1, "") >>>
    if hits.len != 1 || hits[0].chunk.id != "c1" {{
        >> errors.new("rag search after compact_vectors failed")
    }}

    println("V119_CORE_OK")
    << 0
}}

fn main() int {{
    << run() >>> (err) {{
        eprintln("ERR: " + err.msg())
        << 1
    }}
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=_xu_env(work), timeout=45)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V119_CORE_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_p2_inproc_kafka_compression_grpc_codec_oidc_otel_a2a(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v119_inproc_"))
        try:
            exe = _build_xu(
                work,
                "v119_inproc_check",
                r'''@main
#crypto/ed25519
jwt #crypto/jwt
#encoding/base64
#encoding/json
#errors
#strings
a2a #"github.com/xulang-org/packages/a2a"
grpc #"github.com/xulang-org/packages/grpc"
kafka #"github.com/xulang-org/packages/kafka"
oa #"github.com/xulang-org/packages/oauth2"
otel #"github.com/xulang-org/packages/otel"

fn build_mock_kafka_fetch_resp(batch string) string {
    $r := kafka.encode_i32(1) + kafka.encode_i32(0)
    r = r + kafka.encode_i32(1) + kafka.encode_string("t")
    r = r + kafka.encode_i32(1) + kafka.encode_i32(0) + kafka.encode_i16(0)
    r = r + kafka.encode_i64(10) + kafka.encode_i64(10) + kafka.encode_i32(0)
    r = r + kafka.encode_i32(batch.len) + batch
    << r
}

fn check_untagged_grpc_compressed_fails() bool {
    bad := string_from_byte(1) + string_from_byte(0) + string_from_byte(0) + string_from_byte(0) + string_from_byte(3) + "abc"
    _ := grpc.decode_grpc_message(bad) >>> (err) {
        emsg := err.msg()
        << strings.contains(&emsg, "compressed")
    }
    << false
}

fn otel_worker(tr otel.Tracer, mt otel.Meter, lg otel.Logger, wid int, done chan int) {
    for i in 0:10 {
        $sp := tr.start_span("work_" + str(wid), otel.SPAN_KIND_INTERNAL)
        sp.set_int("iter", i)
        sc := sp.context()
        tr.finish_span($&sp)
        attrs := [otel.attr_int("worker", wid)]
        mt.record_counter("jobs.total", "1", 1.0, &attrs)
        lg.info("job done", &sc, &attrs)
    }
    done <- 1
}

fn a2a_echo_handler(tid &string, inp &string) string {
    << (*tid) + ":" + (*inp)
}

fn a2a_rpc_worker(srv a2a.Server, wid int, done chan int) {
    for i in 0:5 {
        tid := "w" + str(wid) + "_" + str(i)
        req := "{\"jsonrpc\":\"2.0\",\"id\":\"1\",\"method\":\"tasks/send\",\"params\":{\"id\":" + json.quote(&tid) + ",\"text\":\"hi\"}}"
        resp := srv.handle_rpc(&req)
        if !strings.contains(&resp, "\"completed\"") {
            done <- 0
            <<
        }
    }
    done <- 1
}

fn run() int {
    // 1. Kafka Gzip & Zstd RecordBatch v2 round-trip
    recs := [
        kafka.ProduceRecord{key: "k1", value: "alpha-payload-12345", headers: [kafka.RecordHeader{key: "h", value: "v1"}]},
        kafka.ProduceRecord{key: "k2", value: "beta-payload-67890", headers: []kafka.RecordHeader{}}
    ]
    for ci in 0:2 {
        $codec := kafka.COMPRESSION_GZIP
        if ci == 1 { codec = kafka.COMPRESSION_ZSTD }
        batch := kafka.build_record_batch_multi_compressed(&recs, codec) >>>
        fresp := build_mock_kafka_fetch_resp(batch)
        parsed_vals := kafka.parse_fetch_response(fresp + "") >>>
        parsed_recs := kafka.parse_fetch_records(fresp + "") >>>
        if parsed_vals.len != 2 || parsed_vals[0] != "alpha-payload-12345" || parsed_vals[1] != "beta-payload-67890" {
            >> errors.new("kafka parse_fetch_response compressed mismatch for codec " + str(codec))
        }
        if parsed_recs.len != 2 || parsed_recs[0].key != "k1" || parsed_recs[0].headers.len != 1 || parsed_recs[0].headers[0].value != "v1" {
            >> errors.new("kafka parse_fetch_records compressed mismatch for codec " + str(codec))
        }
    }

    // 2. gRPC gzip frame codec + untagged compressed rejection
    if !check_untagged_grpc_compressed_fails() {
        >> errors.new("untagged compressed gRPC frame did not fail with compressed error")
    }
    pat2 := "grpc-gzip-frame-test!"
    proto_msg := grpc.encode_string_field(1, strings.repeat(&pat2, 20))
    gz_frame := grpc.build_grpc_message_gzip(proto_msg + "") >>>
    if (gz_frame[0] & 255) != 1 { >> errors.new("expected compressed flag 1") }
    unpacked := grpc.decode_grpc_message_encoding(gz_frame + "", "gzip") >>>
    if unpacked != proto_msg { >> errors.new("gRPC gzip frame round-trip mismatch") }
    multi := grpc.decode_grpc_messages_encoding(gz_frame + gz_frame, "gzip") >>>
    if multi.len != 2 || multi[1] != proto_msg { >> errors.new("gRPC gzip stream frame round-trip mismatch") }

    // 3. OAuth2 OIDC id_token verification (HS256 + EdDSA JWKS)
    claims_str := "{\"iss\":\"https://idp.example.test\",\"sub\":\"user-99\",\"aud\":\"app-client\",\"email\":\"u99@example.test\",\"iat\":1700000000,\"exp\":1700003600}"
    hs_secret := "super-secret-oidc-hmac-key-32bytes!"
    hs_tok := jwt.sign_hs256(&hs_secret, claims_str + "") >>>
    hs_claims := oa.verify_id_token_hs256(hs_tok, &hs_secret, "https://idp.example.test", "app-client", 1700000100, 30) >>>
    if hs_claims.sub != "user-99" || hs_claims.email != "u99@example.test" {
        >> errors.new("OIDC HS256 verify mismatch")
    }

    seed := "0123456789abcdef0123456789abcdef"
    priv_ed := ed25519.new_key_from_seed(seed + "") >>>
    pub_ed := ed25519.public(&priv_ed) >>>
    ed_tok := jwt.sign_eddsa(&priv_ed, "ed-k1", claims_str + "") >>>
    x_b64 := base64.encode_raw_url(pub_ed)
    jwks_doc := "{\"keys\":[{\"kty\":\"OKP\",\"crv\":\"Ed25519\",\"kid\":\"ed-k1\",\"alg\":\"EdDSA\",\"use\":\"sig\",\"x\":" + json.quote(&x_b64) + "}]}"
    ed_claims := oa.verify_id_token_jwks(ed_tok, &jwks_doc, "https://idp.example.test", "app-client", 1700000100, 30) >>>
    if ed_claims.sub != "user-99" || ed_claims.aud != "app-client" {
        >> errors.new("OIDC EdDSA JWKS verify mismatch")
    }

    // 4. Concurrent OTel Tracer/Meter/Logger + Concurrent A2A Server state
    tr := otel.new_tracer("concurrent-svc", "1.0.0")
    mt := otel.new_meter("concurrent-svc", "1.0.0")
    lg := otel.new_logger("concurrent-svc", "1.0.0")
    done_ch := chan int{cap: 4}
    for w in 0:4 {
        xu otel_worker(tr.dup(), mt.dup(), lg.dup(), w, done_ch)
    }
    for _ in 0:4 { _ := <-done_ch }
    if tr.pending_count() != 40 || mt.pending_count() != 40 || lg.pending_count() != 40 {
        >> errors.new("OTel concurrent count mismatch: " + str(tr.pending_count()) + "/" + str(mt.pending_count()) + "/" + str(lg.pending_count()))
    }

    card := a2a.new_agent_card("conc-a2a", "desc", "http://127.0.0.1", "1.0.0")
    asrv := a2a.new_server(card, a2a_echo_handler)
    adone := chan int{cap: 4}
    for w in 0:4 {
        xu a2a_rpc_worker(asrv.dup(), w, adone)
    }
    for _ in 0:4 {
        ok := <-adone
        if ok != 1 { >> errors.new("A2A concurrent worker failed") }
    }
    list_resp := asrv.handle_rpc(&"{\"jsonrpc\":\"2.0\",\"id\":\"9\",\"method\":\"tasks/list\",\"params\":{}}")
    if !strings.contains(&list_resp, "w3_4") || !strings.contains(&list_resp, "w0_0") {
        >> errors.new("A2A concurrent tasks/list missing expected tasks")
    }

    println("V119_INPROC_OK")
    << 0
}

fn main() int {
    << run() >>> (err) {
        eprintln("ERR: " + err.msg())
        << 1
    }
}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=_xu_env(work), timeout=45)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V119_INPROC_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_p2_loopback_conn_pool_and_grpc_http2_gzip(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v119_net_"))
        pool_stats = {"http_conns": 0, "http_reqs": 0, "tls_conns": 0, "tls_reqs": 0}
        stats_lock = threading.Lock()

        key_pem = work / "key.pem"
        cert_pem = work / "cert.pem"
        cnf = work / "openssl.cnf"
        cnf.write_text(
            "[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n[dn]\nCN=localhost\n[v3]\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n"
        )
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(key_pem), "-out", str(cert_pem), "-days", "1", "-config", str(cnf),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        class KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def handle(self):
                is_tls = isinstance(self.connection, ssl.SSLSocket)
                with stats_lock:
                    if is_tls:
                        pool_stats["tls_conns"] += 1
                    else:
                        pool_stats["http_conns"] += 1
                super().handle()

            def do_GET(self):
                is_tls = isinstance(self.connection, ssl.SSLSocket)
                with stats_lock:
                    if is_tls:
                        pool_stats["tls_reqs"] += 1
                    else:
                        pool_stats["http_reqs"] += 1
                if self.path == "/gzip":
                    raw = gzip.compress(b"auto-decoded-gzip-response")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = b"pooled-ok"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(raw)

        try:
            http_srv = _KeepAliveHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
            tls_srv = _KeepAliveHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
        except PermissionError as exc:
            shutil.rmtree(work, ignore_errors=True)
            self.skipTest(f"loopback socket bind blocked by sandbox: {exc}")
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile=str(cert_pem), keyfile=str(key_pem))
        tls_srv.socket = ssl_ctx.wrap_socket(tls_srv.socket, server_side=True)

        threading.Thread(target=http_srv.serve_forever, daemon=True).start()
        threading.Thread(target=tls_srv.serve_forever, daemon=True).start()

        grpc_sock = socket.socket()
        grpc_sock.bind(("127.0.0.1", 0))
        grpc_port = grpc_sock.getsockname()[1]
        grpc_sock.listen(2)
        grpc_seen = {"compressed_flag": -1, "decompressed_req": b""}

        def _h2_frame(ftype: int, flags: int, sid: int, payload: bytes) -> bytes:
            ln = len(payload)
            return bytes([(ln >> 16) & 255, (ln >> 8) & 255, ln & 255, ftype, flags]) + struct.pack("!I", sid & 0x7FFFFFFF) + payload

        def _hpack_lit(name: bytes, val: bytes) -> bytes:
            return b"\x00" + bytes([len(name)]) + name + bytes([len(val)]) + val

        def _grpc_serve():
            conn, _ = grpc_sock.accept()
            try:
                preface = b""
                while len(preface) < 24:
                    preface += conn.recv(24 - len(preface))
                conn.sendall(_h2_frame(4, 0, 0, b""))
                data_buf = bytearray()
                while True:
                    hdr = b""
                    while len(hdr) < 9:
                        c = conn.recv(9 - len(hdr))
                        if not c:
                            return
                        hdr += c
                    flen = (hdr[0] << 16) | (hdr[1] << 8) | hdr[2]
                    ftype, flags = hdr[3], hdr[4]
                    sid = struct.unpack("!I", hdr[5:9])[0] & 0x7FFFFFFF
                    pl = b""
                    while len(pl) < flen:
                        pl += conn.recv(flen - len(pl))
                    if ftype == 4 and (flags & 1) == 0:
                        conn.sendall(_h2_frame(4, 1, 0, b""))
                    elif ftype == 0 and sid == 1:
                        data_buf.extend(pl)
                        if (flags & 1) != 0:
                            break
                grpc_seen["compressed_flag"] = data_buf[0]
                mlen = struct.unpack("!I", bytes(data_buf[1:5]))[0]
                grpc_seen["decompressed_req"] = gzip.decompress(bytes(data_buf[5 : 5 + mlen]))
                resp_hdrs = (
                    b"\x88"
                    + _hpack_lit(b"content-type", b"application/grpc")
                    + _hpack_lit(b"grpc-encoding", b"gzip")
                )
                reply_proto = b"\x0a\x09gzip-pong"
                gz_reply = gzip.compress(reply_proto)
                grpc_frame = b"\x01" + struct.pack("!I", len(gz_reply)) + gz_reply
                trailers = _hpack_lit(b"grpc-status", b"0")
                conn.sendall(_h2_frame(1, 4, 1, resp_hdrs))
                conn.sendall(_h2_frame(0, 0, 1, grpc_frame))
                conn.sendall(_h2_frame(1, 5, 1, trailers))
            finally:
                conn.close()
                grpc_sock.close()

        threading.Thread(target=_grpc_serve, daemon=True).start()

        try:
            http_port = http_srv.server_address[1]
            tls_port = tls_srv.server_address[1]
            exe = _build_xu(
                work,
                "v119_net_check",
                rf'''@main
#crypto/tls
#crypto/x509
#errors
#os
grpc #"github.com/xulang-org/packages/grpc"
transport #"github.com/xulang-org/packages/transport"

fn run() int {{
    hpool := transport.new_url_pool("http://127.0.0.1:{http_port}", 80, 4) >>>
    req_plain := "GET / HTTP/1.1\r\nHost: 127.0.0.1:{http_port}\r\nConnection: keep-alive\r\n\r\n"
    req_gz := "GET /gzip HTTP/1.1\r\nHost: 127.0.0.1:{http_port}\r\nAccept-Encoding: gzip\r\nConnection: keep-alive\r\n\r\n"
    r1 := hpool.request(req_plain + "", "GET") >>>
    r2 := hpool.request(req_gz + "", "GET") >>>
    r3 := hpool.request(req_plain + "", "GET") >>>
    if r1.body != "pooled-ok" || r2.body != "auto-decoded-gzip-response" || r3.body != "pooled-ok" || hpool.idle_count() != 1 {{
        >> errors.new("HTTP ConnPool reuse or gzip decode failed: idle=" + str(hpool.idle_count()) + " b2=" + r2.body)
    }}
    _ := hpool.close()

    cert_raw := os.read("{cert_pem}") >>>
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &cert_raw) >>>
    tep := transport.parse_endpoint("https://localhost:{tls_port}", 443) >>>
    tpool := transport.new_conn_pool(tep, tcfg, 4, transport.DEFAULT_TIMEOUT_NS)
    treq := "GET / HTTP/1.1\r\nHost: localhost:{tls_port}\r\nConnection: keep-alive\r\n\r\n"
    tr1 := tpool.request(treq + "", "GET") >>>
    tr2 := tpool.request(treq + "", "GET") >>>
    if tr1.body != "pooled-ok" || tr2.body != "pooled-ok" || tpool.idle_count() != 1 {{
        >> errors.new("TLS ConnPool reuse failed")
    }}
    _ := tpool.close()

    gcli := grpc.new_client("127.0.0.1:{grpc_port}")
    $gopts := grpc.default_call_options()
    gopts.compress_gzip = true
    greq := grpc.encode_string_field(1, "gzip-ping-payload")
    gresp := gcli.call_unary_with_options("/test.Echo/Ping", greq, gopts) >>>
    if gresp.status != 0 || grpc.get_string_field(gresp.payload, 1) != "gzip-pong" {{
        >> errors.new("gRPC gzip unary call mismatch")
    }}

    println("V119_NET_OK")
    << 0
}}

fn main() int {{
    << run() >>> (err) {{
        eprintln("ERR: " + err.msg())
        << 1
    }}
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=_xu_env(work), timeout=45)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V119_NET_OK", res.stdout)
            self.assertEqual(pool_stats["http_conns"], 1)
            self.assertEqual(pool_stats["http_reqs"], 3)
            self.assertEqual(pool_stats["tls_conns"], 1)
            self.assertEqual(pool_stats["tls_reqs"], 2)
            self.assertEqual(grpc_seen["compressed_flag"], 1)
            self.assertIn(b"gzip-ping-payload", grpc_seen["decompressed_req"])
        finally:
            http_srv.shutdown()
            http_srv.server_close()
            tls_srv.shutdown()
            tls_srv.server_close()
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

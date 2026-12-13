import gzip
import http.server
import json
import os
import shutil
import socketserver
import ssl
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
        f'module: {name}\nversion: !ver 0.1.0\nxu: !ver 0.18.0\nrequire:\n  "github.com/xulang-org/packages": file:{ROOT}\n'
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
    return exe


def _gen_mtls_certs(work: Path):
    ca_key = work / "ca.key"
    ca_crt = work / "ca.pem"
    srv_key = work / "srv.key"
    srv_csr = work / "srv.csr"
    srv_crt = work / "srv.pem"
    cli_key = work / "cli.key"
    cli_csr = work / "cli.csr"
    cli_crt = work / "cli.pem"
    openssl_cnf = work / "openssl_v3.cnf"
    openssl_cnf.write_text(
        "[req]\n"
        "distinguished_name = dn\n"
        "x509_extensions = v3_ca\n"
        "prompt = no\n"
        "[dn]\n"
        "CN = XuTestRootCA\n"
        "[v3_ca]\n"
        "basicConstraints = critical,CA:TRUE\n"
        "keyUsage = critical,keyCertSign,cRLSign\n"
        "subjectKeyIdentifier = hash\n"
        "[v3_server]\n"
        "basicConstraints = critical,CA:FALSE\n"
        "keyUsage = critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage = serverAuth\n"
        "subjectAltName = DNS:localhost,IP:127.0.0.1\n"
        "[v3_client]\n"
        "basicConstraints = critical,CA:FALSE\n"
        "keyUsage = critical,digitalSignature\n"
        "extendedKeyUsage = clientAuth\n"
    )
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(ca_key), "-out", str(ca_crt), "-days", "1",
            "-config", str(openssl_cnf), "-extensions", "v3_ca",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(srv_key), "-out", str(srv_csr), "-subj", "/CN=localhost"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "openssl", "x509", "-req", "-in", str(srv_csr),
            "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial",
            "-out", str(srv_crt), "-days", "1",
            "-extfile", str(openssl_cnf), "-extensions", "v3_server",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(cli_key), "-out", str(cli_csr), "-subj", "/CN=xu-mtls-client"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "openssl", "x509", "-req", "-in", str(cli_csr),
            "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial",
            "-out", str(cli_crt), "-days", "1",
            "-extfile", str(openssl_cnf), "-extensions", "v3_client",
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return ca_crt, srv_crt, srv_key, cli_crt, cli_key


class _KeepAliveServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class V120ConnPoolEcosystemTests(unittest.TestCase):
    def test_all_packages_under_1500_lines_and_manifest_v120(self):
        import re
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 20, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))

        packages = sorted([p for p in ROOT.iterdir() if (p / "mod.xu").is_file()])
        self.assertGreaterEqual(len(packages), 54)
        offenders = []
        for pkg in packages:
            for xu_file in sorted(pkg.glob("*.xu")):
                text = xu_file.read_text(encoding="utf-8")
                self.assertTrue(
                    text.startswith(f'@"github.com/xulang-org/packages/{pkg.name}"'),
                    f"{xu_file} missing canonical package header",
                )
                n_lines = len(text.splitlines())
                if n_lines >= 1500:
                    offenders.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(offenders, [], f"Files exceeding 1500-line budget: {offenders}")

    def test_inproc_mtls_pipe_connpool_zstd_and_upgraded_ecosystem(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v120_inproc_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)

        try:
            exe = _build_xu(
                work,
                "v120_inproc_mtls",
                rf'''@main
#compress/gzip
#compress/zstd
#crypto/tls
#crypto/x509
#errors
#net
#os
#strings
a2a #"github.com/xulang-org/packages/a2a"
agent #"github.com/xulang-org/packages/agent"
anthropic #"github.com/xulang-org/packages/anthropic"
cohere #"github.com/xulang-org/packages/cohere"
gemini #"github.com/xulang-org/packages/gemini"
graphql #"github.com/xulang-org/packages/graphql"
mcp #"github.com/xulang-org/packages/mcp"
oa #"github.com/xulang-org/packages/oauth2"
openai #"github.com/xulang-org/packages/openai"
otel #"github.com/xulang-org/packages/otel"
qdrant #"github.com/xulang-org/packages/qdrant"
rag #"github.com/xulang-org/packages/rag"
s3 #"github.com/xulang-org/packages/s3"
transport #"github.com/xulang-org/packages/transport"

fn mtls_pipe_server(pc net.PipeConn, srv_cert string, srv_key string, ca_pem string, done chan int) {{
    $scfg := tls.new_config("localhost")
    scfg.cert_pem = srv_cert
    scfg.key_pem = srv_key
    scfg.client_auth = tls.REQUIRE_AND_VERIFY_CLIENT_CERT
    _ := x509.append_certificates($&scfg.client_cas, &ca_pem) >>> (_) {{
        done <- 0
        <<
    }}
    $sconn := tls.server_pipe(pc, &scfg) >>> (_) {{
        done <- 0
        <<
    }}
    // Serve 3 Keep-Alive HTTP/1.1 requests over this single mTLS 1.3 session (plain, gzip, zstd)
    for step in 0:3 {{
        $req_buf := ""
        while !strings.contains(&req_buf, "\r\n\r\n") {{
            chunk := sconn.read(4096) >>> (_) {{
                done <- 0
                <<
            }}
            if chunk.len == 0 {{
                done <- 0
                <<
            }}
            req_buf = req_buf + chunk
        }}
        $resp := ""
        if step == 0 {{
            body0 := "mtls-plain-1"
            resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: " + str(body0.len) + "\r\nConnection: keep-alive\r\n\r\n" + body0
        }} else if step == 1 {{
            raw1 := "mtls-gzip-decoded-payload-2"
            gz1 := gzip.compress(&raw1) >>> (_) {{
                done <- 0
                <<
            }}
            resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: gzip\r\nContent-Length: " + str(gz1.len) + "\r\nConnection: keep-alive\r\n\r\n" + gz1
        }} else {{
            raw2 := "mtls-zstd-decoded-payload-3"
            zs2 := zstd.compress(&raw2) >>> (_) {{
                done <- 0
                <<
            }}
            resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: zstd\r\nContent-Length: " + str(zs2.len) + "\r\nConnection: keep-alive\r\n\r\n" + zs2
        }}
        _ := sconn.write(&resp) >>> (_) {{
            done <- 0
            <<
        }}
    }}
    done <- 1
}}

fn a2a_echo(tid &string, inp &string) string {{
    << (*tid) + "=" + (*inp)
}}

fn mcp_echo_tool(args &string) mcp.ToolResult {{
    << mcp.text_result("ok:" + (*args))
}}

fn run() int {{
    ca_pem := os.read("{ca_crt}") >>>
    srv_cert := os.read("{srv_crt}") >>>
    srv_key := os.read("{srv_key}") >>>
    cli_cert := os.read("{cli_crt}") >>>
    cli_key := os.read("{cli_key}") >>>

    // 1. transport.new_conn_pool_pem + dup() mTLS/RootCA preservation + Keep-Alive zstd/gzip reuse over TLS 1.3 pipe
    ep := transport.parse_endpoint("https://localhost:8443", 443) >>>
    $pool := transport.new_conn_pool_pem(ep, "localhost", ca_pem + "", cli_cert + "", cli_key + "", false, 4, transport.DEFAULT_TIMEOUT_NS) >>>
    pool.set_timeout_ns(15000000000)
    pool_dup := pool.dup()
    if pool_dup.tls_cfg.cert_pem.len == 0 || pool_dup.tls_cfg.key_pem.len == 0 || pool_dup.timeout_ns != 15000000000 {{
        >> errors.new("ConnPool.dup() dropped mTLS cert/key or timeout_ns")
    }}

    // Also verify PoolCache hit, shared dup(), and key-rotation draining in-process!
    pcache := transport.new_pool_cache(4)
    pcache_dup := pcache.dup()
    key_a := "https://localhost:8443"
    $pcfg0 := tls.new_config("localhost")
    pcfg0.cert_pem = cli_cert + ""
    pcfg0.key_pem = cli_key + ""
    _ := x509.append_certificates($&pcfg0.root_cas, &ca_pem) >>>
    cp_a1 := pcache.get_pool(&key_a, transport.parse_endpoint("https://localhost:8443", 443) >>>, pcfg0, 15000000000)

    pp := net.pipe()
    srv_done := chan int{{cap: 1}}
    xu mtls_pipe_server(pp.c2, srv_cert + "", srv_key + "", ca_pem + "", srv_done)

    cconn := tls.client_pipe(pp.c1, &cp_a1.tls_cfg) >>>
    tconn := transport.Conn{{fd: -1, tls_conn: cconn, secure: true, closed: false, eof: false, buf: ""}}
    cp_a1.release(tconn, true)
    if pcache_dup.idle_count() != 1 {{
        >> errors.new("expected 1 seeded mTLS connection in shared PoolCache")
    }}

    req := "GET / HTTP/1.1\r\nHost: localhost:8443\r\nAccept-Encoding: gzip, zstd\r\nConnection: keep-alive\r\n\r\n"
    r0 := pcache.request_timeout(&key_a, transport.parse_endpoint("https://localhost:8443", 443) >>>, tls.new_config("localhost"), req + "", "GET", 15000000000) >>>
    r1 := pcache_dup.request_timeout(&key_a, transport.parse_endpoint("https://localhost:8443", 443) >>>, tls.new_config("localhost"), req + "", "GET", 15000000000) >>>
    r2 := pcache.request_timeout(&key_a, transport.parse_endpoint("https://localhost:8443", 443) >>>, tls.new_config("localhost"), req + "", "GET", 15000000000) >>>
    if r0.body != "mtls-plain-1" || r1.body != "mtls-gzip-decoded-payload-2" || r2.body != "mtls-zstd-decoded-payload-3" {{
        >> errors.new("mTLS PoolCache Keep-Alive / compression mismatch: " + r0.body + " | " + r1.body + " | " + r2.body)
    }}
    if pcache.idle_count() != 1 || (<-srv_done) != 1 {{
        >> errors.new("mTLS PoolCache did not keep single TLS 1.3 connection alive")
    }}

    // Rotating PoolCache key must drain & close the old pool's idle mTLS connection
    ep_b := transport.parse_endpoint("https://localhost:9443", 443) >>>
    key_b := "https://localhost:9443"
    _ := pcache.get_pool(&key_b, ep_b, tls.new_config("localhost"), 15000000000)
    if cp_a1.idle_count() != 0 || pcache_dup.idle_count() != 0 {{
        >> errors.new("PoolCache key rotation did not drain previous pool")
    }}
    _ := pcache.close()
    _ := pool.close()

    // 2. transport.has_header_line case-insensitive check
    hdrs := ["X-Trace: 1", "Accept-Encoding: br", "Connection: close"]
    if !transport.has_header_line(&hdrs, "accept-encoding") || !transport.has_header_line(&hdrs, "connection") || transport.has_header_line(&hdrs, "authorization") {{
        >> errors.new("transport.has_header_line mismatch")
    }}

    // 3. Exercise all upgraded Client / Pool / Agent / RAG split modules & PoolCache lifecycle
    oai := openai.new_client("https://api.openai.com", "k")
    oai2 := oai.clone_client()
    rreq := openai.new_responses_request("gpt-4o-mini", "ping")
    ri := openai.responses_input_text_item("user", "hello")
    if oai2.idle_connections() != 0 || rreq.model != "gpt-4o-mini" || !strings.contains(&ri, "input_text") {{
        >> errors.new("openai split module mismatch")
    }}
    _ := oai.close()

    ant := anthropic.new_client("ak")
    ant2 := ant.clone_client()
    gem := gemini.new_client("gk")
    gem2 := gem.clone_client()
    $coh := cohere.new_client("ck")
    coh.base_url = "https://custom.cohere.local"
    coh2 := coh.clone_client()
    exp := otel.new_exporter("https://otel.local")
    exp2 := exp.dup()
    $gql := graphql.new_client("https://gql.local/graphql")
    gql.set_root_ca_pem(ca_pem + "")
    gql2 := gql.clone_client()
    ocfg := oa.new_config("id", "sec", "https://idp.local/token")
    ots := oa.new_client_credentials_source(ocfg, 10)
    ots2 := ots.dup()
    acli := a2a.new_client("https://a2a.local")
    acli2 := acli.clone_client()
    $mc := mcp.new_http_client("https://mcp.local/mcp")
    mc.set_timeout_ns(10000000000)
    mc2 := mc.clone_client()
    $sp := s3.new_pool("https://s3.local:9000", "ak", "sk", "us-east-1", 4)
    sp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    sp2 := sp.dup()
    $qp := qdrant.new_pool("https://qdrant.local:6333", "qk", 4)
    qp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    qp2 := qp.dup()

    if ant2.idle_connections() != 0 || gem2.idle_connections() != 0 || coh2.base_url != "https://custom.cohere.local" ||
       exp2.idle_connections() != 0 || gql2.root_ca_pem.len == 0 || acli2.idle_connections() != 0 ||
       mc2.timeout_ns != 10000000000 || sp2.tls_idle_count() != 0 || qp2.tls_idle_count() != 0 {{
        >> errors.new("client/pool clone or TLS field preservation mismatch")
    }}
    _ := ant.close()
    _ := gem.close()
    _ := coh.close()
    _ := exp.close()
    _ := gql.close()
    _ := ots2.close()
    _ := acli.close()
    _ := mc.close()
    sp.close()
    qp.close()

    // Verify split agent (AnthropicAgent, GeminiAgent, ResponsesAgent) + split mcp Server + split rag pipeline
    _ := agent.new_anthropic_agent(ant2, "claude-sonnet-4-5")
    _ := agent.new_gemini_agent(gem2, "gemini-2.5-pro")
    $rag_resp_ag := agent.new_responses_agent(oai2, "gpt-4o-mini")
    rag_resp_ag.set_instructions("be concise")
    $rsess := agent.new_responses_session(rag_resp_ag)
    rsess.clear()

    $msrv := mcp.new_server("split-mcp", "1.20.0")
    msrv.add_tool("echo", "echo tool", "{{\"type\":\"object\"}}", mcp_echo_tool)
    mreply := msrv.handle_json_line(&"{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"echo\",\"arguments\":{{\"k\":1}}}}}}")
    if !strings.contains(&mreply, "ok:") {{
        >> errors.new("split mcp.Server tools/call failed: " + mreply)
    }}

    asrv := a2a.new_server(a2a.new_agent_card("a", "d", "http://localhost", "1.20.0"), a2a_echo)
    areply := asrv.handle_rpc(&"{{\"jsonrpc\":\"2.0\",\"id\":\"1\",\"method\":\"tasks/send\",\"params\":{{\"id\":\"t9\",\"text\":\"hi\"}}}}")
    if !strings.contains(&areply, "t9=hi") {{
        >> errors.new("a2a handle_rpc failed: " + areply)
    }}

    pcd := rag.chunk_parent_child("doc1", "guide.md", "Alpha sentence one. Beta sentence two! Gamma sentence three?", 40, 20, 0)
    if pcd.parents.len == 0 || pcd.children.len == 0 {{
        >> errors.new("split rag.chunk_parent_child empty")
    }}
    $st := rag.new_store(2)
    _ := st.add_chunk(pcd.children[0].id + "", "doc1", "Alpha sentence one. Beta sentence two. Gamma sentence three.", "guide.md", pcd.children[0].metadata_json + "", &[1.0, 0.0]) >>>
    hits := st.search(&[1.0, 0.0], 1, "") >>>
    reranked := rag.rerank_hits(&hits, &[0.99], 1)
    expanded := rag.expand_to_parents(&reranked, &pcd.parents)
    compressed := rag.compress_context(&"Beta", &expanded, 1)
    cited := rag.format_context_cited(&compressed)
    if st.compact_vectors() != 2 || !strings.contains(&cited, "[1]") {{
        >> errors.new("split rag pipeline mismatch: " + cited)
    }}

    println("V120_INPROC_OK")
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
            self.assertIn("V120_INPROC_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_ai_otel_mcp_a2a_oauth2_keepalive_and_gzip(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v120_ka_"))
        lock = threading.Lock()
        stats = {
            "primary_conns": 0,
            "rotated_conns": 0,
            "gzip_responses": 0,
            "mcp_reqs": 0,
            "otel_reqs": 0,
            "oauth_reqs": 0,
        }

        def _make_handler(server_tag: str):
            class Handler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, fmt, *args):
                    pass

                def handle(self):
                    with lock:
                        stats[f"{server_tag}_conns"] += 1
                    super().handle()

                def _read_body(self) -> bytes:
                    clen = int(self.headers.get("Content-Length", "0") or "0")
                    return self.rfile.read(clen) if clen > 0 else b""

                def _reply_json(self, obj, status=200, extra_headers=None):
                    raw = json.dumps(obj).encode("utf-8")
                    ae = (self.headers.get("Accept-Encoding") or "").lower()
                    use_gz = "gzip" in ae
                    if use_gz:
                        raw = gzip.compress(raw)
                        with lock:
                            stats["gzip_responses"] += 1
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    if use_gz:
                        self.send_header("Content-Encoding", "gzip")
                    if extra_headers:
                        for k, v in extra_headers.items():
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self):
                    _ = self._read_body()
                    if self.path.startswith("/v1/files"):
                        self._reply_json(
                            {
                                "object": "list",
                                "data": [
                                    {
                                        "id": "file-ka-1",
                                        "object": "file",
                                        "bytes": 42,
                                        "created_at": 1700000000,
                                        "filename": "ka.jsonl",
                                        "purpose": "batch",
                                        "status": "processed",
                                    }
                                ],
                            }
                        )
                        return
                    self._reply_json({"ok": True})

                def do_DELETE(self):
                    _ = self._read_body()
                    if self.path.startswith("/mcp"):
                        with lock:
                            stats["mcp_reqs"] += 1
                        self.send_response(200)
                        self.send_header("Content-Length", "0")
                        self.send_header("Connection", "keep-alive")
                        self.end_headers()
                        return
                    self._reply_json({"deleted": True})

                def do_POST(self):
                    body = self._read_body()
                    # OpenAI endpoints
                    if self.path == "/v1/chat/completions":
                        self._reply_json(
                            {
                                "id": "chatcmpl-ka",
                                "model": "gpt-4o-mini",
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": f"oai-{server_tag}"},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                            }
                        )
                        return
                    if self.path == "/v1/responses":
                        self._reply_json(
                            {
                                "id": "resp-ka-1",
                                "model": "gpt-4o-mini",
                                "status": "completed",
                                "output_text": "responses-pooled",
                                "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
                            }
                        )
                        return
                    if self.path == "/v1/embeddings":
                        self._reply_json(
                            {
                                "model": "text-embedding-3-small",
                                "data": [{"index": 0, "embedding": [0.25, 0.75]}],
                                "usage": {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2},
                            }
                        )
                        return
                    # Anthropic
                    if self.path == "/v1/messages":
                        self._reply_json(
                            {
                                "id": "msg-ka",
                                "model": "claude-sonnet-4-5",
                                "role": "assistant",
                                "stop_reason": "end_turn",
                                "content": [{"type": "text", "text": "anth-pooled"}],
                                "usage": {"input_tokens": 5, "output_tokens": 4},
                            }
                        )
                        return
                    # Gemini
                    if ":generateContent" in self.path:
                        self._reply_json(
                            {
                                "candidates": [
                                    {
                                        "content": {"role": "model", "parts": [{"text": "gem-pooled"}]},
                                        "finishReason": "STOP",
                                    }
                                ],
                                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6},
                            }
                        )
                        return
                    if ":embedContent" in self.path:
                        self._reply_json({"embedding": {"values": [0.5, -0.5]}})
                        return
                    # Cohere
                    if self.path.endswith("/v2/chat"):
                        self._reply_json(
                            {
                                "id": "coh-1",
                                "finish_reason": "COMPLETE",
                                "message": {"role": "assistant", "content": [{"type": "text", "text": f"coh-{server_tag}"}]},
                                "usage": {"tokens": {"input_tokens": 3, "output_tokens": 2}},
                            }
                        )
                        return
                    if self.path.endswith("/v2/rerank"):
                        self._reply_json(
                            {"results": [{"index": 0, "relevance_score": 0.95, "document": {"text": "doc0"}}]}
                        )
                        return
                    # OTel
                    if self.path in ("/v1/traces", "/v1/metrics", "/v1/logs"):
                        with lock:
                            stats["otel_reqs"] += 1
                        self._reply_json({"partialSuccess": {}})
                        return
                    # MCP Streamable HTTP
                    if self.path == "/mcp":
                        with lock:
                            stats["mcp_reqs"] += 1
                        req = json.loads(body.decode("utf-8"))
                        m = req.get("method", "")
                        if "id" not in req:
                            self.send_response(202)
                            self.send_header("Content-Length", "0")
                            self.send_header("Connection", "keep-alive")
                            self.end_headers()
                            return
                        rid = req["id"]
                        if m == "initialize":
                            self._reply_json(
                                {
                                    "jsonrpc": "2.0",
                                    "id": rid,
                                    "result": {
                                        "protocolVersion": "2025-03-26",
                                        "capabilities": {},
                                        "serverInfo": {"name": "ka-mcp", "version": "1.20.0"},
                                    },
                                },
                                extra_headers={"Mcp-Session-Id": "sid-ka-99"},
                            )
                            return
                        if m == "tools/list":
                            self._reply_json(
                                {
                                    "jsonrpc": "2.0",
                                    "id": rid,
                                    "result": {
                                        "tools": [
                                            {"name": "echo", "description": "echo", "inputSchema": {"type": "object"}}
                                        ]
                                    },
                                }
                            )
                            return
                        if m == "tools/call":
                            self._reply_json(
                                {
                                    "jsonrpc": "2.0",
                                    "id": rid,
                                    "result": {"content": [{"type": "text", "text": "mcp-pooled-tool"}]},
                                }
                            )
                            return
                    # OAuth2 Token endpoint
                    if self.path == "/oauth/token":
                        with lock:
                            n = stats["oauth_reqs"] + 1
                            stats["oauth_reqs"] = n
                        self._reply_json(
                            {"access_token": f"at-{n}", "token_type": "Bearer", "expires_in": 3600}
                        )
                        return
                    self._reply_json({"error": "unhandled"}, status=404)

            return Handler

        try:
            srv1 = _KeepAliveServer(("127.0.0.1", 0), _make_handler("primary"))
        except PermissionError as exc:
            shutil.rmtree(work, ignore_errors=True)
            self.skipTest(f"loopback socket bind blocked by sandbox: {exc}")
        srv2 = _KeepAliveServer(("127.0.0.1", 0), _make_handler("rotated"))
        threading.Thread(target=srv1.serve_forever, daemon=True).start()
        threading.Thread(target=srv2.serve_forever, daemon=True).start()

        try:
            p1 = srv1.server_address[1]
            p2 = srv2.server_address[1]
            exe = _build_xu(
                work,
                "v120_ka_suite",
                rf'''@main
#errors
#net/http
a2a #"github.com/xulang-org/packages/a2a"
anthropic #"github.com/xulang-org/packages/anthropic"
cohere #"github.com/xulang-org/packages/cohere"
gemini #"github.com/xulang-org/packages/gemini"
mcp #"github.com/xulang-org/packages/mcp"
oa #"github.com/xulang-org/packages/oauth2"
openai #"github.com/xulang-org/packages/openai"
otel #"github.com/xulang-org/packages/otel"

fn a2a_handler(tid &string, inp &string) string {{
    << (*tid) + ":" + (*inp)
}}

fn run_a2a_bg(s a2a.Server, h http.Server) {{
    $ms := s
    $mh := h
    _ := ms.serve_http_server($&mh) >>> (_) {{ << }}
}}

fn run() int {{
    u1 := "http://127.0.0.1:{p1}"
    u2 := "http://127.0.0.1:{p2}"

    // 1. OpenAI Keep-Alive + Responses + Files (split module) + clone_client sharing
    oai := openai.new_client(u1, "sk-test")
    oai_clone := oai.clone_client()
    creq := openai.chat_request("gpt-4o-mini", [openai.message("user", "hi")])
    c1 := oai.chat(&creq) >>>
    rreq := openai.new_responses_request("gpt-4o-mini", "hello")
    r1 := oai_clone.responses(&rreq) >>>
    ereq := openai.embed_request("text-embedding-3-small", ["vec"])
    e1 := oai.embeddings(&ereq) >>>
    flist := oai_clone.list_files("batch") >>>
    if c1.content != "oai-primary" || r1.output_text != "responses-pooled" || e1.embeddings.len != 1 || flist.len != 1 {{
        >> errors.new("openai responses mismatch")
    }}
    if oai.idle_connections() != 1 || oai_clone.idle_connections() != 1 {{
        >> errors.new("openai expected 1 shared idle connection, got " + str(oai.idle_connections()))
    }}
    _ := oai.close()
    if oai.idle_connections() != 0 {{ >> errors.new("openai close did not drain pool") }}

    // 2. Anthropic Keep-Alive + gzip
    ant := anthropic.new_client_with_base(u1, "ak-test")
    mreq := anthropic.messages_request("claude-sonnet-4-5", [anthropic.message("user", "yo")], 64)
    a1 := ant.messages(&mreq) >>>
    a2 := ant.messages(&mreq) >>>
    if a1.content != "anth-pooled" || a2.content != "anth-pooled" || ant.idle_connections() != 1 {{
        >> errors.new("anthropic pool mismatch: idle=" + str(ant.idle_connections()))
    }}
    _ := ant.close()

    // 3. Gemini Keep-Alive + gzip
    gem := gemini.new_client_with_base(u1, "gk-test")
    greq := gemini.generate_request("gemini-2.5-flash", [gemini.user_text("ping")])
    g1 := gem.generate(&greq) >>>
    gv := gem.embed("text-embedding-004", "hello") >>>
    if g1.text != "gem-pooled" || gv.len != 2 || gem.idle_connections() != 1 {{
        >> errors.new("gemini pool mismatch: idle=" + str(gem.idle_connections()))
    }}
    _ := gem.close()

    // 4. Cohere post-init base_url mutation + live URL rotation
    $coh := cohere.new_client("ck-test")
    coh.base_url = u1 + "/cohere"
    ch_msgs := [cohere.message("user", "hi")]
    cr1 := coh.chat("command-r", &ch_msgs, 32, 0.1) >>>
    docs := ["doc0"]
    rr1 := coh.rerank("rerank-v3.5", "q", &docs, 1) >>>
    if cr1.text != "coh-primary" || rr1.len != 1 || coh.idle_connections() != 1 {{
        >> errors.new("cohere primary pool mismatch")
    }}
    coh.base_url = u2 + "/cohere"
    cr2 := coh.chat("command-r", &ch_msgs, 32, 0.1) >>>
    if cr2.text != "coh-rotated" || coh.idle_connections() != 1 {{
        >> errors.new("cohere rotated pool mismatch: " + cr2.text)
    }}
    _ := coh.close()

    // 5. OTel OtlpExporter Keep-Alive across traces + metrics + logs
    exp := otel.new_exporter(u1)
    exp2 := exp.dup()
    $tr := otel.new_tracer("ka-svc", "1.20.0")
    $sp := tr.start_span("op", otel.SPAN_KIND_INTERNAL)
    sc := sp.context()
    tr.finish_span($&sp)
    $mt := otel.new_meter("ka-svc", "1.20.0")
    attrs := [otel.attr_str("env", "test")]
    mt.record_counter("req.count", "1", 1.0, &attrs)
    $lg := otel.new_logger("ka-svc", "1.20.0")
    lg.info("ready", &sc, &attrs)
    _ := exp.export_traces($&tr) >>>
    _ := exp2.export_metrics($&mt) >>>
    _ := exp.export_logs($&lg) >>>
    if exp.idle_connections() != 1 {{
        >> errors.new("otel exporter expected 1 idle conn, got " + str(exp.idle_connections()))
    }}
    _ := exp.close()

    // 6. MCP Streamable HTTP Client Keep-Alive (initialize + list_tools + call_tool + close_session)
    $mc := mcp.new_http_client(u1 + "/mcp")
    _ := mc.initialize() >>>
    mtools := mc.list_tools() >>>
    mres := mc.call_tool("echo", "{{}}") >>>
    _ := mc.close_session() >>>
    if mtools.len != 1 || mres.content.len != 1 || mres.content[0].text != "mcp-pooled-tool" || mc.idle_connections() != 1 {{
        >> errors.new("mcp client pool mismatch: idle=" + str(mc.idle_connections()))
    }}
    _ := mc.close()

    // 7. OAuth2 Config / TokenSource Keep-Alive
    ocfg := oa.new_config("cid", "csec", u1 + "/oauth/token")
    ts := oa.new_client_credentials_source(ocfg, 10)
    t1 := ts.token() >>>
    t2 := ts.force_refresh() >>>
    if t1.access_token != "at-1" || t2.access_token != "at-2" {{
        >> errors.new("oauth2 TokenSource mismatch: " + t1.access_token + "/" + t2.access_token)
    }}
    _ := ts.close()

    // 8. A2A Client <-> A2A Server end-to-end Keep-Alive reuse
    $hsrv := http.new_server()
    _ := hsrv.listen("127.0.0.1:0") >>>
    a2a_addr := "http://" + hsrv.addr()
    card := a2a.new_agent_card("ka-agent", "pooled", a2a_addr, "1.20.0")
    asrv := a2a.new_server(card, a2a_handler)
    xu run_a2a_bg(asrv.dup(), hsrv)

    acli := a2a.new_client(a2a_addr)
    dcard := acli.discover() >>>
    tk1 := acli.send_task("t1", "alpha") >>>
    tk2 := acli.get_task("t1") >>>
    tlist := acli.list_tasks() >>>
    if dcard.name != "ka-agent" || tk1.output != "t1:alpha" || tk2.state != "completed" || tlist.len != 1 {{
        >> errors.new("a2a roundtrip mismatch")
    }}
    if acli.idle_connections() != 1 {{
        >> errors.new("a2a client expected 1 idle Keep-Alive conn, got " + str(acli.idle_connections()))
    }}
    _ := acli.close()
    _ := hsrv.close()

    println("V120_KA_OK")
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
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=_xu_env(work), timeout=60)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V120_KA_OK", res.stdout)
            # 7 clients hit srv1 sequentially, each reusing 1 Keep-Alive connection = 7 total TCP accepts!
            self.assertEqual(stats["primary_conns"], 7, f"Expected 7 pooled connections on srv1, got {stats}")
            self.assertEqual(stats["rotated_conns"], 1, f"Expected 1 connection on rotated srv2, got {stats}")
            self.assertGreaterEqual(stats["gzip_responses"], 12)
            self.assertEqual(stats["mcp_reqs"], 5)  # init + notif + list_tools + call_tool + DELETE
            self.assertEqual(stats["otel_reqs"], 3)
            self.assertEqual(stats["oauth_reqs"], 2)
        finally:
            srv1.shutdown()
            srv1.server_close()
            srv2.shutdown()
            srv2.server_close()
            shutil.rmtree(work, ignore_errors=True)

    def test_https_tls_mtls_connpool_graphql_s3_qdrant(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v120_mtls_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)

        lock = threading.Lock()
        tls_stats = {"handshakes": 0, "gql_reqs": 0, "s3_reqs": 0, "qdrant_reqs": 0}
        s3_store = {}

        class MtlsHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def handle(self):
                with lock:
                    tls_stats["handshakes"] += 1
                super().handle()

            def _read_body(self) -> bytes:
                clen = int(self.headers.get("Content-Length", "0") or "0")
                return self.rfile.read(clen) if clen > 0 else b""

            def _send_bytes(self, raw: bytes, ctype="application/json", status=200, extra=None, allow_gzip=True):
                ae = (self.headers.get("Accept-Encoding") or "").lower()
                gz = allow_gzip and ("gzip" in ae)
                if gz:
                    raw = gzip.compress(raw)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                if gz:
                    self.send_header("Content-Encoding", "gzip")
                if extra:
                    for k, v in extra.items():
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(raw)

            def do_HEAD(self):
                _ = self._read_body()
                with lock:
                    tls_stats["s3_reqs"] += 1
                    val = s3_store.get(self.path, b"")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(val)))
                self.send_header("ETag", '"etag-mtls-1"')
                self.send_header("Connection", "keep-alive")
                self.end_headers()

            def do_PUT(self):
                body = self._read_body()
                if self.path.startswith("/collections/"):
                    with lock:
                        tls_stats["qdrant_reqs"] += 1
                    self._send_bytes(b'{"result":true,"status":"ok"}')
                    return
                with lock:
                    tls_stats["s3_reqs"] += 1
                    s3_store[self.path] = body
                self._send_bytes(b"", ctype="application/xml", status=200, extra={"ETag": '"etag-mtls-1"'}, allow_gzip=False)

            def do_GET(self):
                _ = self._read_body()
                if self.path.startswith("/graphql"):
                    with lock:
                        tls_stats["gql_reqs"] += 1
                    self._send_bytes(b'{"data":{"ping":"pong-get"}}')
                    return
                if self.path == "/healthz":
                    with lock:
                        tls_stats["qdrant_reqs"] += 1
                    self._send_bytes(b'{"title":"qdrant"}')
                    return
                with lock:
                    tls_stats["s3_reqs"] += 1
                    val = s3_store.get(self.path, b"missing")
                self._send_bytes(val, ctype="text/plain", allow_gzip=False)

            def do_POST(self):
                body = self._read_body()
                if self.path.startswith("/graphql"):
                    with lock:
                        tls_stats["gql_reqs"] += 1
                    parsed = json.loads(body.decode("utf-8"))
                    if isinstance(parsed, list):
                        self._send_bytes(b'[{"data":{"a":1}},{"data":{"b":2}}]')
                    else:
                        self._send_bytes(b'{"data":{"viewer":"mtls-ok"}}')
                    return
                if self.path.endswith("/points/search"):
                    with lock:
                        tls_stats["qdrant_reqs"] += 1
                    self._send_bytes(b'{"result":[{"id":7,"score":0.99,"payload":{"tag":"tls"}}],"status":"ok"}')
                    return
                self._send_bytes(b'{"ok":true}')

        try:
            tls_srv = _KeepAliveServer(("127.0.0.1", 0), MtlsHandler)
        except PermissionError as exc:
            shutil.rmtree(work, ignore_errors=True)
            self.skipTest(f"loopback socket bind blocked by sandbox: {exc}")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(srv_crt), keyfile=str(srv_key))
        ctx.load_verify_locations(cafile=str(ca_crt))
        ctx.verify_mode = ssl.CERT_REQUIRED
        tls_srv.socket = ctx.wrap_socket(tls_srv.socket, server_side=True)
        threading.Thread(target=tls_srv.serve_forever, daemon=True).start()

        try:
            port = tls_srv.server_address[1]
            exe = _build_xu(
                work,
                "v120_mtls_check",
                rf'''@main
#crypto/tls
#errors
#os
#strings
graphql #"github.com/xulang-org/packages/graphql"
qdrant #"github.com/xulang-org/packages/qdrant"
s3 #"github.com/xulang-org/packages/s3"

fn run() int {{
    ca_pem := os.read("{ca_crt}") >>>
    cli_cert := os.read("{cli_crt}") >>>
    cli_key := os.read("{cli_key}") >>>
    ep_url := "https://localhost:{port}"

    // 1. GraphQL over mTLS + Root CA + clone_client sharing
    $gql := graphql.new_client(ep_url + "/graphql")
    gql.set_root_ca_pem(ca_pem + "")
    $tcfg := tls.new_config("localhost")
    tcfg.cert_pem = cli_cert + ""
    tcfg.key_pem = cli_key + ""
    gql.set_tls_config(tcfg)
    gql2 := gql.clone_client()
    r1 := gql.query("{{ viewer }}", "") >>>
    r2 := gql2.query_get(&graphql.new_request("{{ ping }}")) >>>
    breqs := [graphql.new_request("{{ a }}"), graphql.new_request("{{ b }}")]
    r3 := gql.batch_execute(&breqs) >>>
    if !strings.contains(&r1.data_json, "mtls-ok") || !strings.contains(&r2.data_json, "pong-get") || r3.len != 2 {{
        >> errors.new("graphql mTLS response mismatch")
    }}
    if gql.idle_connections() != 1 {{
        >> errors.new("graphql expected 1 pooled mTLS conn, got " + str(gql.idle_connections()))
    }}
    _ := gql.close()

    // 2. S3 Pool over HTTPS mTLS Keep-Alive
    $sp := s3.new_pool(ep_url, "AKIA_TEST", "SECRET_TEST", "us-east-1", 4)
    sp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    sp2 := sp.dup()
    _ := sp.make_bucket("bkt") >>>
    _ := sp2.put_object("bkt", "hello.txt", "https-s3-pooled-payload", "text/plain") >>>
    info := sp.head_object("bkt", "hello.txt") >>>
    got := sp2.get_object("bkt", "hello.txt") >>>
    if got != "https-s3-pooled-payload" || info.size != 23 || sp.tls_idle_count() != 1 {{
        >> errors.new("s3 HTTPS pool mismatch: got=" + got + " idle=" + str(sp.tls_idle_count()))
    }}
    sp.close()

    // 3. Qdrant Pool over HTTPS mTLS Keep-Alive + gzip JSON decode
    $qp := qdrant.new_pool(ep_url, "qd-secret", 4)
    qp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    qp2 := qp.dup()
    if !qp.ping() {{ >> errors.new("qdrant HTTPS ping failed") }}
    if !qp2.create_collection("vecs", 2, "Cosine") {{ >> errors.new("qdrant HTTPS create_collection failed") }}
    if !qp.upsert_point("vecs", 7, ["0.1", "0.9"], "{{\"tag\":\"tls\"}}") {{ >> errors.new("qdrant HTTPS upsert failed") }}
    hits := qp2.search("vecs", ["0.1", "0.9"], 1) >>>
    if hits.len != 1 || hits[0].id != 7 || qp.tls_idle_count() != 1 {{
        >> errors.new("qdrant HTTPS pool mismatch: idle=" + str(qp.tls_idle_count()))
    }}
    qp.close()

    println("V120_MTLS_OK")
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
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=_xu_env(work), timeout=60)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("V120_MTLS_OK", res.stdout)
            # 3 pools (graphql, s3.Pool, qdrant.Pool) x 1 mTLS handshake each = 3 handshakes for 11 HTTPS requests!
            self.assertEqual(tls_stats["handshakes"], 3, f"Expected 3 mTLS handshakes across 11 requests, got {tls_stats}")
            self.assertEqual(tls_stats["gql_reqs"], 3)
            self.assertEqual(tls_stats["s3_reqs"], 4)
            self.assertEqual(tls_stats["qdrant_reqs"], 4)
        finally:
            tls_srv.shutdown()
            tls_srv.server_close()
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

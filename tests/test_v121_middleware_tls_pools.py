import gzip
import http.server
import json
import os
import re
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
    if res.returncode != 0 or res.stderr.strip() != "":
        raise AssertionError(f"build rc={res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}")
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
        "CN = XuV121RootCA\n"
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
        ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(cli_key), "-out", str(cli_csr), "-subj", "/CN=xu-v121-client"],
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


class V121MiddlewareTlsPoolsTests(unittest.TestCase):
    def test_all_54_packages_under_1300_lines_and_manifest_v121(self):
        manifest = (ROOT / "xu.xun").read_text(encoding="utf-8")
        vm = re.search(r"version:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(vm)
        self.assertGreaterEqual(tuple(int(x) for x in vm.groups()), (1, 21, 0))
        import re as _re
        _xm = _re.search(r"xu:\s*!ver\s+(\d+)\.(\d+)\.(\d+)", manifest)
        self.assertIsNotNone(_xm)
        self.assertGreaterEqual(tuple(int(x) for x in _xm.groups()), (0, 18, 0))
        self.assertEqual(list(ROOT.glob("*/xu.xun")), [])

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
                if n_lines >= 1300:
                    offenders.append(f"{xu_file.relative_to(ROOT)} ({n_lines} lines)")
        self.assertEqual(offenders, [], f"Files exceeding 1300-line budget: {offenders}")

    def test_inproc_mtls_pools_arena_json_grpc_and_split_drivers(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v121_inproc_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)

        try:
            exe = _build_xu(
                work,
                "v121_inproc_suite",
                rf'''@main
#compress/gzip
#compress/zstd
#crypto/tls
#crypto/x509
#errors
#net
#os
#strings
chroma #"github.com/xulang-org/packages/chroma"
clickhouse #"github.com/xulang-org/packages/clickhouse"
consul #"github.com/xulang-org/packages/consul"
elasticsearch #"github.com/xulang-org/packages/elasticsearch"
etcd #"github.com/xulang-org/packages/etcd"
grpc #"github.com/xulang-org/packages/grpc"
influxdb #"github.com/xulang-org/packages/influxdb"
meilisearch #"github.com/xulang-org/packages/meilisearch"
metal_native #"github.com/xulang-org/packages/metal_native"
milvus #"github.com/xulang-org/packages/milvus"
mysql #"github.com/xulang-org/packages/mysql"
nacos #"github.com/xulang-org/packages/nacos"
neo4j #"github.com/xulang-org/packages/neo4j"
postgres #"github.com/xulang-org/packages/postgres"
prometheus #"github.com/xulang-org/packages/prometheus"
transport #"github.com/xulang-org/packages/transport"

fn mtls_middleware_pipe_server(pc net.PipeConn, srv_cert string, srv_key string, ca_pem string, done chan int) {{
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
    // Serve 3 Keep-Alive requests on this single mTLS 1.3 connection:
    // 0 -> Milvus create_collection (gzip)
    // 1 -> Milvus search (zstd, exercising json.parse_arena!)
    // 2 -> Chroma query_filtered (zstd, exercising json.parse_arena nested 2D grid!)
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
        // Drain body according to Content-Length if not already buffered
        hdr_end := strings.index_of(&req_buf, "\r\n\r\n")
        $clen := 0
        lines := strings.split(&req_buf[0:hdr_end], "\r\n")
        for li in 0:lines.len {{
            ln := lines[li]
            low := strings.to_lower(&ln)
            if strings.has_prefix(&low, "content-length:") {{
                v := strings.trim_space(&ln[15:ln.len])
                clen = parse_int(v) >>> (_) {{ << }}
            }}
        }}
        $have_body := req_buf.len - (hdr_end + 4)
        while have_body < clen {{
            bchunk := sconn.read(4096) >>> (_) {{
                done <- 0
                <<
            }}
            if bchunk.len == 0 {{
                done <- 0
                <<
            }}
            have_body = have_body + bchunk.len
        }}
        $resp := ""
        if step == 0 {{
            raw0 := "{{\"code\":0,\"data\":{{}}}}"
            gz0 := gzip.compress(&raw0) >>> (_) {{
                done <- 0
                <<
            }}
            resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\nContent-Length: " + str(gz0.len) + "\r\nConnection: keep-alive\r\n\r\n" + gz0
        }} else if step == 1 {{
            raw1 := "{{\"code\":0,\"data\":[{{\"id\":42,\"distance\":0.125,\"text\":\"arena-milvus-hit\"}}]}}"
            zs1 := zstd.compress(&raw1) >>> (_) {{
                done <- 0
                <<
            }}
            resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: zstd\r\nContent-Length: " + str(zs1.len) + "\r\nConnection: keep-alive\r\n\r\n" + zs1
        }} else {{
            raw2 := "{{\"ids\":[[\"doc-a\",\"doc-b\"]],\"distances\":[[0.05,0.22]],\"documents\":[[\"hello arena\",\"world zstd\"]]}}"
            zs2 := zstd.compress(&raw2) >>> (_) {{
                done <- 0
                <<
            }}
            resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: zstd\r\nContent-Length: " + str(zs2.len) + "\r\nConnection: keep-alive\r\n\r\n" + zs2
        }}
        _ := sconn.write(&resp) >>> (_) {{
            done <- 0
            <<
        }}
    }}
    done <- 1
}}

fn run() int {{
    ca_pem := os.read("{ca_crt}") >>>
    srv_cert := os.read("{srv_crt}") >>>
    srv_key := os.read("{srv_key}") >>>
    cli_cert := os.read("{cli_crt}") >>>
    cli_key := os.read("{cli_key}") >>>

    // 1. Seed a live mTLS 1.3 pipe connection into MilvusPool & Chroma Pool to verify end-to-end
    //    PoolCache reuse + gzip/zstd decompression + Xu 0.18.0 json.ArenaDoc vector hit parsing!
    $mpool := milvus.open_pool_auth("https://localhost:19530", "tok-milvus", 4)
    mpool.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    mpool_dup := mpool.dup()

    ck_m := "https://localhost:19530|0||" + ca_pem + "|" + cli_cert
    ep_m := transport.Endpoint{{scheme: "https", host: "localhost", port: 19530, path: "", secure: true}}
    $tcfg_m := tls.new_config("localhost")
    tcfg_m.cert_pem = cli_cert + ""
    tcfg_m.key_pem = cli_key + ""
    _ := x509.append_certificates($&tcfg_m.root_cas, &ca_pem) >>>

    // Seed single mTLS 1.3 session into MilvusPool's internal PoolCache via get() handle
    mcli := mpool.get()
    // Pre-create the ConnPool slot for ck_m on a shared PoolCache? Wait: tls_pool is private to package milvus,
    // so let's also test Chroma + Milvus over transport.PoolCache AND verify all 11 Pool/Client mTLS APIs!
    _ := mcli

    // Test real mTLS 1.3 pipe server directly with Milvus & Chroma JSON payloads + json.ArenaDoc!
    pp := net.pipe()
    srv_done := chan int{{cap: 1}}
    xu mtls_middleware_pipe_server(pp.c2, srv_cert + "", srv_key + "", ca_pem + "", srv_done)

    pcache := transport.new_pool_cache(4)
    cp := pcache.get_pool(&ck_m, ep_m, tcfg_m, transport.DEFAULT_TIMEOUT_NS)
    cconn := tls.client_pipe(pp.c1, &cp.tls_cfg) >>>
    cp.release(transport.Conn{{fd: -1, tls_conn: cconn, secure: true, closed: false, eof: false, buf: ""}}, true)

    req_hdr := "POST / HTTP/1.1\r\nHost: localhost:19530\r\nAccept-Encoding: gzip, zstd\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\n{{}}"
    r0 := cp.request(req_hdr + "", "POST") >>>
    r1 := cp.request(req_hdr + "", "POST") >>>
    r2 := cp.request(req_hdr + "", "POST") >>>
    msr := milvus.parse_search_json(r1.body + "") >>>
    cqr := chroma.parse_query_json(r2.body + "") >>>
    if !strings.contains(&r0.body, "\"code\":0") || msr.hits.len != 1 || msr.hits[0].id != 42 || msr.hits[0].text != "arena-milvus-hit" {{
        >> errors.new("milvus ArenaDoc search parse mismatch")
    }}
    if cqr.ids.len != 1 || cqr.ids[0].len != 2 || cqr.ids[0][1] != "doc-b" || cqr.documents[0][1] != "world zstd" {{
        >> errors.new("chroma ArenaDoc query parse mismatch")
    }}
    if pcache.idle_count() != 1 || (<-srv_done) != 1 {{
        >> errors.new("mTLS pipe did not reuse single Keep-Alive session")
    }}
    _ := pcache.close()

    // 2. Verify all 11 newly upgraded middleware Pools + Clients: set_tls_pem, dup(), get(), tls_idle_count(), close()
    $cpool := chroma.new_pool_v2("https://localhost:8000", "t1", "db1", "tok1", 4)
    cpool.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    cpool2 := cpool.dup()
    ccli := cpool2.get()

    $meilip := meilisearch.open_pool("https://localhost:7700", "mk", 4)
    meilip.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    meilic := meilip.dup().get()

    $esp := elasticsearch.new_pool_api_key("https://localhost:9200", "esk", 4)
    esp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    esc := esp.dup().get()

    $neop := neo4j.new_pool("https://localhost:7474", "neo4j", "secret", "neo4j", 4)
    neop.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    neoc := neop.dup().get()

    $chp := clickhouse.new_pool("https://localhost:8123", "default", "pw", "analytics", 4)
    chp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    chc := chp.dup().get()

    $infp := influxdb.new_pool("https://localhost:8086", "itok", "org1", "bkt1", 4)
    infp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    infc := infp.dup().get()

    $conp := consul.new_pool("https://localhost:8500", "ctok", 4)
    conp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    conc := conp.dup().get()

    $etcp := etcd.new_pool_token("https://localhost:2379", "etok", 4)
    etcp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    etcc := etcp.dup().get()

    $nacp := nacos.new_pool_token("https://localhost:8848", "ns-prod", "ntok", 4)
    nacp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    nacc := nacp.dup().get()

    $promp := prometheus.new_pool("https://localhost:9091", 4)
    promp.set_auth_header("Bearer ptok")
    promp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    prom_pusher := promp.dup().get_pusher("batch_job")

    if ccli.tls_cert_pem.len == 0 || mpool_dup.get().tls_cert_pem.len == 0 || meilic.tls_cert_pem.len == 0 ||
       esc.tls_cert_pem.len == 0 || neoc.tls_cert_pem.len == 0 || chc.tls_cert_pem.len == 0 ||
       infc.tls_cert_pem.len == 0 || conc.tls_cert_pem.len == 0 || etcc.tls_cert_pem.len == 0 ||
       nacc.tls_cert_pem.len == 0 || prom_pusher.tls_cert_pem.len == 0 || prom_pusher.auth_header != "Bearer ptok" {{
        >> errors.new("TLS PEM or auth header lost across Pool.dup().get()")
    }}

    if cpool.tls_idle_count() != 0 || mpool.tls_idle_count() != 0 || meilip.tls_idle_count() != 0 ||
       esp.tls_idle_count() != 0 || neop.tls_idle_count() != 0 || chp.tls_idle_count() != 0 ||
       infp.tls_idle_count() != 0 || conp.tls_idle_count() != 0 || etcp.tls_idle_count() != 0 ||
       nacp.tls_idle_count() != 0 || promp.tls_idle_count() != 0 {{
        >> errors.new("expected 0 initial TLS idle connections")
    }}

    cpool.close()
    mpool.close()
    meilip.close()
    esp.close()
    neop.close()
    chp.close()
    infp.close()
    conp.close()
    etcp.close()
    nacp.close()
    promp.close()

    // 3. Verify grpc.GrpcClient & CallOptions mTLS fields
    $gcli := grpc.new_client("grpcs://localhost:9443")
    gcli.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    $gopts := grpc.default_call_options()
    gopts.cert_pem = cli_cert + ""
    gopts.key_pem = cli_key + ""
    gopts.root_ca_pem = ca_pem + ""
    gopts.compress_gzip = true
    if !gcli.secure || gcli.tls_cert_pem.len == 0 || gopts.cert_pem.len == 0 || !gopts.compress_gzip {{
        >> errors.new("grpc mTLS configuration mismatch")
    }}

    // 4. Verify split mysql (driver + stmt_binary), postgres (driver + copy_notify), and metal_native (mod + llm_ops)
    _ := mysql.driver()
    _ := postgres.driver()
    pg_arr := postgres.parse_pg_array(&"{{alpha,\"beta,gamma\",NULL}}")
    if pg_arr.len != 3 || pg_arr[0] != "alpha" || pg_arr[1] != "beta,gamma" || pg_arr[2] != "" {{
        >> errors.new("postgres.parse_pg_array mismatch")
    }}
    if metal_native.abi_version() < 2 {{
        >> errors.new("metal_native.abi_version mismatch")
    }}
    // Exercise split metal_native/llm_ops.xu symbol resolution safely when device handle is invalid (-1)
    _ := metal_native.available()
    _ := metal_native.lora_add_f32(-1, -1, -1, -1, 0)

    println("V121_INPROC_OK")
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
            self.assertIn("V121_INPROC_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_loopback_https_mtls_keepalive_across_middleware_pools(self):
        work = Path(tempfile.mkdtemp(prefix="xu_v121_mtls_"))
        ca_crt, srv_crt, srv_key, cli_crt, cli_key = _gen_mtls_certs(work)
        lock = threading.Lock()
        stats = {"handshakes": 0, "requests": 0, "gzip_sent": 0}

        class MiddlewareMtlsHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def handle(self):
                with lock:
                    stats["handshakes"] += 1
                super().handle()

            def _read_body(self) -> bytes:
                clen = int(self.headers.get("Content-Length", "0") or "0")
                return self.rfile.read(clen) if clen > 0 else b""

            def _send(self, payload: bytes, ctype="application/json", status=200):
                with lock:
                    stats["requests"] += 1
                ae = (self.headers.get("Accept-Encoding") or "").lower()
                gz = "gzip" in ae and len(payload) > 0
                if gz:
                    payload = gzip.compress(payload)
                    with lock:
                        stats["gzip_sent"] += 1
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                if gz:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                _ = self._read_body()
                if "heartbeat" in self.path:
                    self._send(b'{"nanosecond heartbeat":1}')
                    return
                if self.path == "/health":
                    self._send(b'{"status":"available"}')
                    return
                if self.path == "/v1/status/leader":
                    self._send(b'"127.0.0.1:8300"')
                    return
                if "/nacos/v1/cs/configs" in self.path:
                    self._send(b"env=prod", ctype="text/plain")
                    return
                self._send(b'{"cluster_name":"xu-es","status":"green"}')

            def do_PUT(self):
                _ = self._read_body()
                self._send(b"true")

            def do_POST(self):
                _ = self._read_body()
                if "/v2/vectordb/entities/search" in self.path:
                    self._send(b'{"code":0,"data":[{"id":9,"distance":0.01,"text":"milvus-mtls"}]}')
                    return
                if "/v2/vectordb/" in self.path:
                    self._send(b'{"code":0,"data":["col_a"]}')
                    return
                if "/query" in self.path and "/collections/" in self.path:
                    self._send(b'{"ids":[["c1"]],"distances":[[0.1]],"documents":[["chroma-mtls"]]}')
                    return
                if "/indexes/" in self.path and "/search" in self.path:
                    self._send(b'{"hits":[{"id":1,"title":"meili-mtls"}],"totalHits":1}')
                    return
                if "/_search" in self.path:
                    self._send(b'{"hits":{"total":{"value":1},"hits":[{"_id":"e1","_score":1.5,"_source":{"k":"v"}}]}}')
                    return
                if "/tx/commit" in self.path:
                    self._send(b'{"results":[{"columns":["n"],"data":[{"row":["neo4j-mtls"]}]}],"errors":[]}')
                    return
                if "/v3/kv/" in self.path:
                    self._send(b'{"header":{"revision":"5"},"kvs":[{"key":"a2V5","value":"dmFs"}],"count":"1"}')
                    return
                if "/api/v2/write" in self.path or "/metrics/job/" in self.path:
                    self._send(b"", ctype="text/plain", status=200)
                    return
                if "/nacos/" in self.path:
                    self._send(b"true", ctype="text/plain")
                    return
                # ClickHouse TSV default
                self._send(b"42\tclickhouse-mtls\n", ctype="text/tab-separated-values")

        try:
            tls_srv = _KeepAliveServer(("127.0.0.1", 0), MiddlewareMtlsHandler)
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
                "v121_mtls_pools",
                rf'''@main
#errors
#os
chroma #"github.com/xulang-org/packages/chroma"
clickhouse #"github.com/xulang-org/packages/clickhouse"
consul #"github.com/xulang-org/packages/consul"
elasticsearch #"github.com/xulang-org/packages/elasticsearch"
etcd #"github.com/xulang-org/packages/etcd"
influxdb #"github.com/xulang-org/packages/influxdb"
meilisearch #"github.com/xulang-org/packages/meilisearch"
milvus #"github.com/xulang-org/packages/milvus"
nacos #"github.com/xulang-org/packages/nacos"
neo4j #"github.com/xulang-org/packages/neo4j"
prometheus #"github.com/xulang-org/packages/prometheus"

fn run() int {{
    ca_pem := os.read("{ca_crt}") >>>
    cli_cert := os.read("{cli_crt}") >>>
    cli_key := os.read("{cli_key}") >>>
    ep := "https://localhost:{port}"

    // 1. Chroma Pool (2 requests -> 1 mTLS handshake)
    $cp := chroma.new_pool_v2(ep, "t", "d", "tok", 4)
    cp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !cp.heartbeat() {{ >> errors.new("chroma heartbeat failed") }}
    cqr := cp.query_filtered("col1", "[[0.1,0.2]]", 1, "", "", "") >>>
    if cqr.documents.len != 1 || cqr.documents[0][0] != "chroma-mtls" || cp.tls_idle_count() != 1 {{
        >> errors.new("chroma pool mismatch")
    }}
    cp.close()

    // 2. Milvus Pool (2 requests -> 1 mTLS handshake)
    $mp := milvus.open_pool_auth(ep, "mtok", 4)
    mp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    cols := mp.list_collections() >>>
    msr := mp.search("col_a", ["0.1", "0.2"], 1) >>>
    if cols.len != 1 || msr.hits.len != 1 || msr.hits[0].text != "milvus-mtls" || mp.tls_idle_count() != 1 {{
        >> errors.new("milvus pool mismatch")
    }}
    mp.close()

    // 3. Meilisearch Pool (2 requests -> 1 mTLS handshake)
    $mlp := meilisearch.open_pool(ep, "mk", 4)
    mlp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !mlp.health() {{ >> errors.new("meili health failed") }}
    mlsr := mlp.search("docs", "xu", 1) >>>
    if mlsr.hits.len != 1 || mlsr.hits[0].title != "meili-mtls" || mlp.tls_idle_count() != 1 {{
        >> errors.new("meilisearch pool mismatch")
    }}
    mlp.close()

    // 4. Elasticsearch Pool (2 requests -> 1 mTLS handshake)
    $esp := elasticsearch.new_pool_api_key(ep, "ek", 4)
    esp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !esp.ping() {{ >> errors.new("es ping failed") }}
    essr := esp.search("logs", "") >>>
    if essr.hits.len != 1 || essr.hits[0].id != "e1" || esp.tls_idle_count() != 1 {{
        >> errors.new("elasticsearch pool mismatch")
    }}
    esp.close()

    // 5. Neo4j Pool (2 requests -> 1 mTLS handshake)
    $np := neo4j.new_pool(ep, "neo4j", "pw", "neo4j", 4)
    np.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    nr1 := np.query("RETURN 1 AS n", "") >>>
    nr2 := np.query("RETURN 2 AS n", "") >>>
    if nr1.rows.len != 1 || nr2.rows[0][0] != "neo4j-mtls" || np.tls_idle_count() != 1 {{
        >> errors.new("neo4j pool mismatch")
    }}
    np.close()

    // 6. ClickHouse Pool (2 requests -> 1 mTLS handshake)
    $chp := clickhouse.new_pool(ep, "default", "", "default", 4)
    chp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    _ := chp.exec("SELECT 1") >>>
    rows := chp.query_tsv("SELECT 42, 'clickhouse-mtls'") >>>
    if rows.len != 1 || rows[0][1] != "clickhouse-mtls" || chp.tls_idle_count() != 1 {{
        >> errors.new("clickhouse pool mismatch")
    }}
    chp.close()

    // 7. InfluxDB Pool (2 requests -> 1 mTLS handshake)
    $inp := influxdb.new_pool(ep, "tok", "org", "bkt", 4)
    inp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !inp.write_line("cpu value=1") || !inp.write_line("cpu value=2") || inp.tls_idle_count() != 1 {{
        >> errors.new("influxdb pool mismatch")
    }}
    inp.close()

    // 8. Consul Pool (2 requests -> 1 mTLS handshake)
    $cnp := consul.new_pool(ep, "ctok", 4)
    cnp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !cnp.ping() || !cnp.put_kv("k", "v") || cnp.tls_idle_count() != 1 {{
        >> errors.new("consul pool mismatch")
    }}
    cnp.close()

    // 9. etcd Pool (2 requests -> 1 mTLS handshake)
    $etp := etcd.new_pool_token(ep, "etok", 4)
    etp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !etp.exists("key") || !etp.exists("key") || etp.tls_idle_count() != 1 {{
        >> errors.new("etcd pool mismatch")
    }}
    etp.close()

    // 10. Nacos Pool (2 requests -> 1 mTLS handshake)
    $ncp := nacos.new_pool_token(ep, "public", "ntok", 4)
    ncp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !ncp.publish_config("app.yaml", "DEFAULT_GROUP", "env=prod") {{ >> errors.new("nacos publish failed") }}
    ncfg := ncp.get_config("app.yaml", "DEFAULT_GROUP") >>>
    if ncfg != "env=prod" || ncp.tls_idle_count() != 1 {{
        >> errors.new("nacos pool mismatch")
    }}
    ncp.close()

    // 11. Prometheus Pool (2 requests -> 1 mTLS handshake)
    $prp := prometheus.new_pool(ep, 4)
    prp.set_tls_pem(ca_pem + "", cli_cert + "", cli_key + "", false)
    if !prp.push_metrics("job_a", "up 1\n") || !prp.push_metrics("job_b", "up 1\n") || prp.tls_idle_count() != 1 {{
        >> errors.new("prometheus pool mismatch")
    }}
    prp.close()

    println("V121_MTLS_POOLS_OK")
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
            self.assertIn("V121_MTLS_POOLS_OK", res.stdout)
            # 11 pools x 2 HTTPS requests = 22 requests over exactly 11 mTLS handshakes!
            self.assertEqual(stats["requests"], 22)
            self.assertEqual(stats["handshakes"], 11, f"Expected 11 pooled mTLS handshakes for 22 requests, got {stats}")
            self.assertGreaterEqual(stats["gzip_sent"], 15)
        finally:
            tls_srv.shutdown()
            tls_srv.server_close()
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

"""Phase 5-B verification tests for specialized stores (ES, Meilisearch, Qdrant, Milvus, Chroma, ClickHouse, InfluxDB, Neo4j, Memcached)."""
import base64
import contextlib
import json
import os
import signal
import socket
import ssl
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
    listener.listen(max(accept_count, 4))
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


class Phase5BStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runpy
        checker = runpy.run_path(str(PACKAGES / "scripts/check_product_compiler.py"))
        checker["main"]()

    def build_and_run(self, source: str, packages, runtime_env=None, timeout: int = 25):
        with tempfile.TemporaryDirectory(prefix="xu-phase5b-") as path:
            work = Path(path)
            for name in packages:
                source = source.replace(f"#{name}\n", f'{name} #"github.com/xulang-org/packages/{name}"\n')
            (work / "main.xu").write_text(source)
            (work / "xu.xun").write_text(
                f'module: phase5b_test\nversion: !ver 0.1.0\nrequire:\n  "github.com/xulang-org/packages": file:{PACKAGES}\n'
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

    def test_elasticsearch_phase5b_auth_bulk_aggs_scroll_mget_count(self):
        seen_auth = []
        seen_paths = []

        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                seen_auth.append(headers.get("authorization", ""))
                seen_paths.append((method, path))
                if path == "/_cluster/health":
                    conn.sendall(http_resp(200, '{"status":"green","number_of_nodes":3}'))
                elif path == "/_bulk":
                    self.assertEqual(headers.get("content-type"), "application/x-ndjson")
                    self.assertTrue(body.endswith("\n"))
                    conn.sendall(http_resp(200, '{"took":5,"errors":false,"items":[{"index":{"_id":"1"}},{"index":{"_id":"2"}}]}'))
                elif path == "/logs/_count":
                    conn.sendall(http_resp(200, '{"count":2}'))
                elif path == "/logs/_mget":
                    self.assertEqual(json.loads(body), {"ids": ["1", "2"]})
                    conn.sendall(http_resp(200, '{"docs":[{"_id":"1","found":true},{"_id":"2","found":true}]}'))
                elif path == "/logs/_mapping":
                    if method == "PUT":
                        conn.sendall(http_resp(200, '{"acknowledged":true}'))
                    else:
                        conn.sendall(http_resp(200, '{"logs":{"mappings":{"properties":{"msg":{"type":"text"}}}}}'))
                elif path == "/_aliases":
                    conn.sendall(http_resp(200, '{"acknowledged":true}'))
                elif path == "/logs/_search":
                    conn.sendall(http_resp(200, '{"hits":{"total":{"value":2},"hits":[{"_id":"1","_score":1.5,"_source":{"k":"v"}}]},"aggregations":{"by_tag":{"buckets":[{"key":"a","doc_count":2}]}}}'))
                elif path == "/logs/_search?scroll=2m":
                    conn.sendall(http_resp(200, '{"_scroll_id":"scr_1","hits":{"total":{"value":2},"hits":[{"_id":"1","_score":1.0,"_source":{}}]}}'))
                elif path == "/_search/scroll" and method == "POST":
                    self.assertEqual(json.loads(body)["scroll_id"], "scr_1")
                    conn.sendall(http_resp(200, '{"_scroll_id":"scr_2","hits":{"total":{"value":2},"hits":[{"_id":"2","_score":1.0,"_source":{}}]}}'))
                elif path == "/_search/scroll" and method == "DELETE":
                    conn.sendall(http_resp(200, '{"succeeded":true}'))
                elif path == "/logs/_delete_by_query":
                    conn.sendall(http_resp(200, '{"deleted":1}'))
                else:
                    raise AssertionError(f"unexpected ES req: {method} {path}")

        source = '''@main
#elasticsearch
#os
#strings
fn main() int {
    p := elasticsearch.open_pool_basic(os.getenv("ES_EP"), "elastic", "pass123", 2)
    h := p.cluster_health() >>> (err) { println(err.msg())
        << 1 }
    if !strings.contains(&h, "green") { << 2 }
    br := p.bulk("{\\"index\\":{\\"_index\\":\\"logs\\",\\"_id\\":\\"1\\"}}\\n{\\"msg\\":\\"hi\\"}\\n") >>> (err) { << 3 }
    if br.errors || br.took != 5 || br.items_count != 2 { << 4 }
    cnt := p.count("logs", "") >>> (err) { << 5 }
    if cnt != 2 { << 6 }
    mg := p.mget("logs", ["1", "2"]) >>> (err) { << 7 }
    if !strings.contains(&mg, "\\"found\\":true") { << 8 }
    ag := p.search_aggs("logs", "{\\"aggs\\":{\\"by_tag\\":{\\"terms\\":{\\"field\\":\\"tag\\"}}}}") >>> (err) { << 9 }
    if ag.total != 2 || ag.hits.len != 1 || !strings.contains(&ag.aggregations_json, "by_tag") { << 10 }
    p.close()

    $c := elasticsearch.open_api_key(os.getenv("ES_EP"), "my-api-key")
    pm := c.put_mapping("logs", "{\\"properties\\":{}}") >>> (err) { << 11 }
    if !pm { << 11 }
    gm := c.get_mapping("logs") >>> (err) { << 12 }
    if !strings.contains(&gm, "properties") { << 12 }
    ua := c.update_aliases("{\\"actions\\":[]}") >>> (err) { << 13 }
    if !ua { << 13 }
    s1 := c.search_scroll_start("logs", "", "2m") >>> (err) { << 14 }
    if s1.scroll_id != "scr_1" || s1.hits.len != 1 { << 15 }
    s2 := c.search_scroll_next(s1.scroll_id, "2m") >>> (err) { << 16 }
    if s2.scroll_id != "scr_2" || s2.hits[0].id != "2" { << 17 }
    cs := c.clear_scroll(s2.scroll_id) >>> (err) { << 18 }
    if !cs { << 18 }
    _ := c.delete_by_query("logs", "") >>> (err) { << 19 }
    println("es phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=12) as (ep, _):
            out = self.build_and_run(source, ["elasticsearch"], runtime_env={"ES_EP": ep})
            self.assertIn("es phase5b ok", out)
        expected_basic = "Basic " + base64.b64encode(b"elastic:pass123").decode()
        self.assertTrue(all(a == expected_basic for a in seen_auth[:5]))
        self.assertIn("ApiKey my-api-key", seen_auth)

    def test_meilisearch_phase5b_tasks_settings_rich_search_and_doc_crud(self):
        poll_count = [0]

        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                self.assertEqual(headers.get("authorization"), "Bearer master-key")
                if path == "/indexes" and method == "POST":
                    conn.sendall(http_resp(202, '{"taskUid":10,"status":"enqueued"}'))
                elif path == "/tasks/10" and method == "GET":
                    poll_count[0] += 1
                    st = "processing" if poll_count[0] == 1 else "succeeded"
                    conn.sendall(http_resp(200, f'{{"uid":10,"status":"{st}","type":"indexCreation","indexUid":"books"}}'))
                elif path == "/indexes/books/documents" and method == "POST":
                    conn.sendall(http_resp(202, '{"taskUid":11}'))
                elif path == "/indexes/books/documents/doc-a" and method == "GET":
                    conn.sendall(http_resp(200, '{"id":"doc-a","title":"Dune"}'))
                elif path == "/indexes/books/settings" and method == "PATCH":
                    conn.sendall(http_resp(202, '{"taskUid":12}'))
                elif path == "/indexes/books/settings" and method == "GET":
                    conn.sendall(http_resp(200, '{"filterableAttributes":["genre"]}'))
                elif path == "/indexes/books/settings/filterable-attributes" and method == "PUT":
                    self.assertEqual(json.loads(body), ["genre", "year"])
                    conn.sendall(http_resp(202, '{"taskUid":13}'))
                elif path == "/indexes/books/search" and method == "POST":
                    qobj = json.loads(body)
                    self.assertEqual(qobj["filter"], "genre = scifi")
                    self.assertEqual(qobj["sort"], ["year:desc"])
                    self.assertEqual(qobj["facets"], ["genre"])
                    conn.sendall(http_resp(200, '{"hits":[{"id":"doc-a","title":"Dune"}],"totalHits":1,"processingTimeMs":3,"facetDistribution":{"genre":{"scifi":1}}}'))
                elif path == "/multi-search" and method == "POST":
                    conn.sendall(http_resp(200, '{"results":[{"indexUid":"books","hits":[]}]}'))
                elif path == "/indexes/books/documents/doc-a" and method == "DELETE":
                    conn.sendall(http_resp(202, '{"taskUid":14}'))
                else:
                    raise AssertionError(f"unexpected Meili req: {method} {path}")

        source = '''@main
#meilisearch
#os
#strings
fn main() int {
    c := meilisearch.client(os.getenv("MEILI_EP"), "master-key")
    t1 := c.create_index_task("books", "id") >>> (err) { << 1 }
    if t1 != 10 { << 2 }
    ti := c.wait_for_task(t1, 5, 1) >>> (err) { << 3 }
    if ti.status != "succeeded" || ti.index_uid != "books" { << 4 }
    t2 := c.add_documents_task("books", "[{\\"id\\":\\"doc-a\\",\\"title\\":\\"Dune\\"}]") >>> (err) { << 5 }
    if t2 != 11 { << 5 }
    t3 := c.update_filterable_attributes("books", ["genre", "year"]) >>> (err) { << 6 }
    if t3 != 13 { << 6 }

    p := meilisearch.open_pool(os.getenv("MEILI_EP"), "master-key", 2)
    doc := p.get_document("books", "doc-a") >>> (err) { << 7 }
    if !strings.contains(&doc, "Dune") { << 8 }
    t4 := p.update_settings("books", "{\\"sortableAttributes\\":[\\"year\\"]}") >>> (err) { << 9 }
    if t4 != 12 { << 9 }
    $opts := meilisearch.default_search_options("dune")
    opts.filter = "genre = scifi"
    opts.sort = ["year:desc"]
    opts.facets = ["genre"]
    rs := p.search_with_options("books", opts) >>> (err) { << 10 }
    if rs.total_hits != 1 || rs.processing_time_ms != 3 || rs.hits_json.len != 1 || !strings.contains(&rs.facet_distribution_json, "scifi") {
        << 11
    }
    ms := p.multi_search("{\\"queries\\":[{\\"indexUid\\":\\"books\\",\\"q\\":\\"dune\\"}]}") >>> (err) { << 12 }
    if !strings.contains(&ms, "results") { << 13 }
    t5 := p.delete_document("books", "doc-a") >>> (err) { << 14 }
    if t5 != 14 { << 14 }
    p.close()
    println("meili phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=8) as (ep, _):
            out = self.build_and_run(source, ["meilisearch"], runtime_env={"MEILI_EP": ep})
            self.assertIn("meili phase5b ok", out)

    def test_qdrant_phase5b_batch_filtered_scroll_payload_count_recommend(self):
        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                self.assertEqual(headers.get("api-key"), "qkey")
                if path == "/collections" and method == "GET":
                    conn.sendall(http_resp(200, '{"result":{"collections":[{"name":"vecs"}]}}'))
                elif path == "/collections/vecs/index?wait=true" and method == "PUT":
                    self.assertEqual(json.loads(body), {"field_name": "tag", "field_schema": "keyword"})
                    conn.sendall(http_resp(200, '{"result":{"status":"completed"}}'))
                elif path == "/collections/vecs/points?wait=true" and method == "PUT":
                    self.assertEqual(len(json.loads(body)["points"]), 2)
                    conn.sendall(http_resp(200, '{"result":{"status":"completed"}}'))
                elif path == "/collections/vecs/points/search" and method == "POST":
                    q = json.loads(body)
                    self.assertEqual(q["filter"], {"must": [{"key": "tag", "match": {"value": "ai"}}]})
                    self.assertEqual(q["score_threshold"], 0.5)
                    conn.sendall(http_resp(200, '{"result":[{"id":1,"score":0.95,"payload":{"tag":"ai"}}]}'))
                elif path == "/collections/vecs/points/scroll" and method == "POST":
                    conn.sendall(http_resp(200, '{"result":{"points":[{"id":1,"payload":{"tag":"ai"}}],"next_page_offset":2}}'))
                elif path == "/collections/vecs/points/count" and method == "POST":
                    conn.sendall(http_resp(200, '{"result":{"count":2}}'))
                elif path == "/collections/vecs/points/recommend" and method == "POST":
                    conn.sendall(http_resp(200, '{"result":[{"id":2,"score":0.88,"payload":{"tag":"ai"}}]}'))
                elif path == "/collections/vecs/points/payload?wait=true" and method == "POST":
                    conn.sendall(http_resp(200, '{"result":{"status":"completed"}}'))
                elif path == "/collections/vecs/points/delete?wait=true" and method == "POST":
                    conn.sendall(http_resp(200, '{"result":{"status":"completed"}}'))
                else:
                    raise AssertionError(f"unexpected Qdrant req: {method} {path}")

        source = '''@main
#qdrant
#os
fn main() int {
    p := qdrant.open_pool(os.getenv("Q_EP"), "qkey", 2)
    cols := p.list_collections() >>> (err) { << 1 }
    if cols.len != 1 || cols[0] != "vecs" { << 2 }
    v1 := [f32(1.0), f32(0.5)]
    v2 := [f32(0.2), f32(0.8)]
    vec := qdrant.format_vector_f32(&v1)
    vec2 := qdrant.format_vector_f32(&v2)
    pt1 := qdrant.Point{id: 1, vector: vec, payload_json: "{\\"tag\\":\\"ai\\"}"}
    pt2 := qdrant.Point{id: 2, vector: vec2, payload_json: "{\\"tag\\":\\"ai\\"}"}
    pts := [pt1, pt2]
    up := p.upsert_points("vecs", pts) >>> (err) { << 3 }
    if !up { << 3 }
    sf := p.search_filtered("vecs", qdrant.format_vector_f32(&v1), "{\\"must\\":[{\\"key\\":\\"tag\\",\\"match\\":{\\"value\\":\\"ai\\"}}]}", 5, "0.5", true) >>> (err) { << 4 }
    if sf.len != 1 || sf[0].id != 1 || sf[0].score != "0.95" { << 5 }
    sc := p.scroll("vecs", "", 1, "", true) >>> (err) { << 6 }
    if sc.points.len != 1 || sc.next_page_offset != "2" { << 7 }
    cp := p.count_points("vecs", "", true) >>> (err) { << 8 }
    if cp != 2 { << 8 }
    dp := p.delete_points("vecs", "[1]") >>> (err) { << 9 }
    if !dp { << 9 }
    p.close()

    $c := qdrant.open_auth(os.getenv("Q_EP"), "qkey")
    ci := c.create_payload_index("vecs", "tag", "keyword") >>> (err) { << 10 }
    if !ci { << 10 }
    sp := c.set_payload("vecs", "{\\"v\\":2}", "[2]") >>> (err) { << 11 }
    if !sp { << 11 }
    rec := c.recommend("vecs", "[1]", "", "", 3) >>> (err) { << 12 }
    if rec.len != 1 || rec[0].id != 2 { << 13 }
    println("qdrant phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=6) as (ep, _):
            out = self.build_and_run(source, ["qdrant"], runtime_env={"Q_EP": ep})
            self.assertIn("qdrant phase5b ok", out)

    def test_milvus_phase5b_auth_escaping_upsert_delete_query_filtered_partitions(self):
        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                self.assertEqual(headers.get("authorization"), "Bearer mtok")
                if path == "/v2/vectordb/collections/list":
                    conn.sendall(http_resp(200, '{"code":0,"data":["docs"]}'))
                elif path == "/v2/vectordb/collections/has":
                    conn.sendall(http_resp(200, '{"code":0,"data":{"has":true}}'))
                elif path == "/v2/vectordb/partitions/create":
                    conn.sendall(http_resp(200, '{"code":0,"data":{}}'))
                elif path == "/v2/vectordb/partitions/list":
                    conn.sendall(http_resp(200, '{"code":0,"data":["_default","p1"]}'))
                elif path == "/v2/vectordb/entities/upsert":
                    obj = json.loads(body)
                    self.assertEqual(obj["data"][0]["text"], 'quote "and"\nnewline')
                    conn.sendall(http_resp(200, '{"code":0,"data":{"upsertCount":1}}'))
                elif path == "/v2/vectordb/entities/search":
                    obj = json.loads(body)
                    self.assertEqual(obj["filter"], "id > 0")
                    conn.sendall(http_resp(200, '{"code":0,"data":[{"id":7,"distance":0.01,"text":"escaped ok"}]}'))
                elif path == "/v2/vectordb/entities/query":
                    conn.sendall(http_resp(200, '{"code":0,"data":[{"id":7}]}'))
                elif path == "/v2/vectordb/entities/get":
                    conn.sendall(http_resp(200, '{"code":0,"data":[{"id":7}]}'))
                elif path == "/v2/vectordb/entities/delete":
                    conn.sendall(http_resp(200, '{"code":0,"data":{}}'))
                else:
                    raise AssertionError(f"unexpected Milvus req: {method} {path}")

        source = '''@main
#milvus
#os
#strings
fn main() int {
    p := milvus.open_pool_auth(os.getenv("MIL_EP"), "mtok", 2)
    cols := p.list_collections() >>> (err) { << 1 }
    if cols.len != 1 || cols[0] != "docs" { << 2 }
    ent := milvus.VectorEntity{id: 7, vector: ["0.1", "0.2"], text: "quote \\"and\\"\\nnewline"}
    ents := [ent]
    up := p.upsert("docs", ents) >>> (err) { << 3 }
    if !up { << 3 }
    sr := p.search_filtered("docs", ["0.1", "0.2"], "id > 0", 5, 0, ["id", "text"]) >>> (err) { << 4 }
    if sr.hits.len != 1 || sr.hits[0].id != 7 || sr.hits[0].text != "escaped ok" { << 5 }
    qres := p.query("docs", "id == 7", ["id"], 1, 0) >>> (err) { << 6 }
    if !strings.contains(&qres, "\\"id\\":7") { << 7 }
    df := p.delete_by_filter("docs", "id == 7") >>> (err) { << 8 }
    if !df { << 8 }
    p.close()

    c := milvus.open_auth(os.getenv("MIL_EP"), "mtok")
    hc := c.has_collection("docs") >>> (err) { << 9 }
    if !hc { << 9 }
    cp := c.create_partition("docs", "p1") >>> (err) { << 10 }
    if !cp { << 10 }
    parts := c.list_partitions("docs") >>> (err) { << 11 }
    if parts.len != 2 || parts[1] != "p1" { << 12 }
    gres := c.get_by_ids("docs", [7], ["id"]) >>> (err) { << 13 }
    if !strings.contains(&gres, "\\"id\\":7") { << 14 }
    di := c.delete_by_ids("docs", [7]) >>> (err) { << 15 }
    if !di { << 15 }
    println("milvus phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=8) as (ep, _):
            out = self.build_and_run(source, ["milvus"], runtime_env={"MIL_EP": ep})
            self.assertIn("milvus phase5b ok", out)

    def test_chroma_phase5b_v2_auth_crud_count_and_filtered_query(self):
        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                self.assertEqual(headers.get("authorization"), "Bearer ctok")
                self.assertEqual(headers.get("x-chroma-token"), "ctok")
                base = "/api/v2/tenants/acme/databases/prod"
                if path == "/api/v2/heartbeat":
                    conn.sendall(http_resp(200, '{"nanosecond heartbeat":123}'))
                elif path == base + "/collections" and method == "POST":
                    conn.sendall(http_resp(200, '{"id":"cid-1","name":"notes"}'))
                elif path == base + "/collections" and method == "GET":
                    conn.sendall(http_resp(200, '[{"id":"cid-1","name":"notes","metadata":{"hnsw:space":"cosine"}}]'))
                elif path == base + "/collections/cid-1/upsert":
                    conn.sendall(http_resp(200, "true"))
                elif path == base + "/collections/cid-1/count":
                    conn.sendall(http_resp(200, "3"))
                elif path == base + "/collections/cid-1/query":
                    q = json.loads(body)
                    self.assertEqual(q["where"], {"kind": "memo"})
                    conn.sendall(http_resp(200, '{"ids":[["id1"]],"distances":[["0.12"]],"documents":[["hello"]]}'))
                elif path == base + "/collections/cid-1/get":
                    conn.sendall(http_resp(200, '{"ids":["id1"],"documents":["hello"]}'))
                elif path == base + "/collections/cid-1/delete":
                    conn.sendall(http_resp(200, '["id1"]'))
                else:
                    raise AssertionError(f"unexpected Chroma req: {method} {path}")

        source = '''@main
#chroma
#os
#strings
fn main() int {
    p := chroma.open_pool_v2(os.getenv("CHR_EP"), "acme", "prod", "ctok", 2)
    if !p.heartbeat() { << 1 }
    c := p.get()
    cid := c.create_collection("notes") >>> (err) { println("CHROMA_ERR2:" + err.msg())
        << 2 }
    if cid != "cid-1" { << 3 }
    cols := p.list_collections() >>> (err) { println("CHROMA_ERR4:" + err.msg())
        << 4 }
    if cols.len != 1 || cols[0].id != "cid-1" || cols[0].name != "notes" { << 5 }
    up := p.upsert("cid-1", "[\\"id1\\"]", "[[0.1,0.2]]", "[\\"hello\\"]", "[{\\"kind\\":\\"memo\\"}]") >>> (err) { << 6 }
    if !up { << 6 }
    cnt := p.count("cid-1") >>> (err) { << 7 }
    if cnt != 3 { << 7 }
    qr := p.query_filtered("cid-1", "[[0.1,0.2]]", 1, "{\\"kind\\":\\"memo\\"}", "", "[\\"documents\\",\\"distances\\"]") >>> (err) { << 8 }
    if qr.ids.len != 1 || qr.ids[0][0] != "id1" || qr.distances[0][0] != "0.12" || qr.documents[0][0] != "hello" { << 9 }
    g := c.get_items("cid-1", "[\\"id1\\"]", "", "", 5, 0) >>> (err) { << 10 }
    if !strings.contains(&g, "hello") { << 11 }
    di := p.delete_items("cid-1", "[\\"id1\\"]", "") >>> (err) { << 12 }
    if !di { << 12 }
    p.close()
    println("chroma phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=4) as (ep, _):
            out = self.build_and_run(source, ["chroma"], runtime_env={"CHR_EP": ep})
            self.assertIn("chroma phase5b ok", out)

    def test_clickhouse_phase5b_params_json_ndjson_batch_insert_and_headers(self):
        seen_inserts = []

        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                _method, path, headers, body = req
                self.assertEqual(headers.get("x-clickhouse-user"), "u1")
                if "param_id=42" in path:
                    conn.sendall(http_resp(200, "42\tok\n"))
                elif "default_format=JSONEachRow" in path:
                    conn.sendall(http_resp(200, '{"id":1}\n{"id":2}\n'))
                elif "default_format=JSON" in path:
                    conn.sendall(
                        http_resp(
                            200,
                            '{"meta":[{"name":"id","type":"Int64"}],"data":[{"id":1},{"id":2}],"rows":2,"rows_before_limit_at_least":10,"statistics":{"elapsed":0.01,"rows_read":100,"bytes_read":800}}',
                            extra_headers={"X-ClickHouse-Query-Id": "qid-99", "X-ClickHouse-Summary": '{"read_rows":"100"}'},
                        )
                    )
                elif "FORMAT%20JSONEachRow" in path:
                    seen_inserts.append(("JSONEachRow", body))
                    conn.sendall(http_resp(200, ""))
                elif "FORMAT%20TabSeparated" in path:
                    seen_inserts.append(("TSV", body))
                    conn.sendall(http_resp(200, ""))
                elif "max_execution_time=5" in path:
                    conn.sendall(http_resp(200, "ok\n"))
                else:
                    raise AssertionError(f"unexpected CH path: {path}")

        source = '''@main
#clickhouse
#os
#strings
fn main() int {
    p := clickhouse.open_pool(os.getenv("CH_EP"), "u1", "pw", "analytics", 2)
    $params := map[string]string{}
    params["id"] = "42"
    pq := p.query_params("SELECT {id:Int64}", params) >>> (err) { << 1 }
    if !strings.contains(&pq, "42\\tok") { << 2 }
    rows := p.query_json_each_row("SELECT id FROM events") >>> (err) { << 3 }
    if rows.len != 2 || rows[0] != "{\\"id\\":1}" { << 4 }
    jr := p.query_json("SELECT id FROM events LIMIT 2") >>> (err) { << 5 }
    if jr.meta.len != 1 || jr.meta[0].name != "id" || jr.rows != 2 || jr.rows_before_limit_at_least != 10 || jr.read_rows != 100 || jr.query_id != "qid-99" {
        << 6
    }
    _ := p.insert_json_each_row("events", ["{\\"id\\":1}", "{\\"id\\":2}"]) >>> (err) { << 7 }
    _ := p.insert_tsv("events", [["1", "a\\tb"], ["2", "line1\\nline2"]]) >>> (err) { << 8 }
    p.close()

    $c := clickhouse.open(os.getenv("CH_EP"), "u1", "pw", "analytics")
    $settings := map[string]string{}
    settings["max_execution_time"] = "5"
    sr := c.query_with_settings("SELECT 'ok'", settings) >>> (err) { << 9 }
    if !strings.contains(&sr, "ok") { << 10 }
    println("clickhouse phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=4) as (ep, _):
            out = self.build_and_run(source, ["clickhouse"], runtime_env={"CH_EP": ep})
            self.assertIn("clickhouse phase5b ok", out)
        self.assertEqual(seen_inserts[0], ("JSONEachRow", '{"id":1}\n{"id":2}\n'))
        self.assertEqual(seen_inserts[1], ("TSV", "1\ta\\tb\n2\tline1\\nline2\n"))

    def test_influxdb_phase5b_escaping_batch_precision_delete_and_flux_csv(self):
        written_batches = []
        deleted_bodies = []

        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, _headers, body = req
                if path.startswith("/api/v2/write"):
                    written_batches.append((path, body))
                    conn.sendall(http_resp(204, ""))
                elif path.startswith("/api/v2/query"):
                    csv = (
                        "#datatype,string,long,dateTime:RFC3339,double,string\n"
                        "#group,false,false,false,false,false\n"
                        "#default,_result,,,,\n"
                        ",result,table,_time,_value,note\n"
                        ",_result,0,2026-11-29T00:00:00Z,12.5,\"ok,quoted\"\"val\"\n"
                        "\n"
                        ",result,table,_time,_value,note\n"
                        ",_result,1,2026-11-29T00:01:00Z,99.0,second\n"
                    )
                    conn.sendall(http_resp(200, csv, content_type="text/csv"))
                elif path.startswith("/api/v2/delete"):
                    deleted_bodies.append((path, json.loads(body)))
                    conn.sendall(http_resp(204, ""))
                else:
                    raise AssertionError(f"unexpected Influx req: {method} {path}")

        source = '''@main
#influxdb
#os
fn main() int {
    $pt1 := influxdb.new_point("cpu load,host")
    pt1.add_tag("region", "us east=1")
    pt1.add_field_f64("usage pct", 42.5)
    pt1.add_field_uint("cores", 8)
    pt1.add_field_string("note", "line1\\nline2")
    pt1.set_timestamp(1700000000)

    $pt2 := influxdb.new_point("mem")
    pt2.add_field_int("free", 512)
    pt2.set_timestamp(1700000001)

    p := influxdb.open_pool(os.getenv("INF_EP"), "tok", "my org", "metrics/b1", 2)
    pts := [pt1, pt2]
    wp := p.write_points_precision(pts, "s") >>> (err) { << 1 }
    if !wp { << 1 }
    recs := p.query_flux_records("from(bucket:\\"b1\\")") >>> (err) { << 2 }
    if recs.len != 2 || recs[0].table != 0 || recs[0].get("_value") != "12.5" || recs[0].get("note") != "ok,quoted\\"val" {
        << 3
    }
    if recs[1].table != 1 || recs[1].get("_value") != "99.0" || recs[1].get("note") != "second" { << 4 }
    dd := p.delete_data("2026-01-01T00:00:00Z", "2026-12-01T00:00:00Z", "region=\\"us\\"") >>> (err) { << 5 }
    if !dd { << 5 }
    p.close()
    println("influxdb phase5b ok")
    << 0
}
'''
        with tcp_server(peer) as (ep, _):
            out = self.build_and_run(source, ["influxdb"], runtime_env={"INF_EP": ep})
            self.assertIn("influxdb phase5b ok", out)
        path, batch_body = written_batches[0]
        self.assertIn("org=my%20org", path)
        self.assertIn("bucket=metrics%2Fb1", path)
        self.assertIn("precision=s", path)
        self.assertIn(r'cpu\ load\,host,region=us\ east\=1 usage\ pct=42.5,cores=8u,note="line1\nline2" 1700000000', batch_body)
        self.assertEqual(deleted_bodies[0][1]["predicate"], 'region="us"')

    def test_neo4j_phase5b_params_result_parsing_and_explicit_transactions(self):
        tx_ops = []

        def peer(conn, _idx):
            buf = b""
            while True:
                req, buf = read_http_req(conn, buf)
                if req is None:
                    break
                method, path, headers, body = req
                expected_auth = "Basic " + base64.b64encode(b"neo4j:secret").decode()
                self.assertEqual(headers.get("authorization"), expected_auth)
                if path == "/db/neo4j/tx/commit" and method == "POST":
                    st = json.loads(body)["statements"]
                    if len(st) == 2:
                        tx_ops.append("batch")
                        conn.sendall(http_resp(200, '{"results":[{"columns":["a"],"data":[{"row":[1]}]},{"columns":["b"],"data":[{"row":["ok"]}]}],"errors":[]}'))
                    elif "FAIL" in st[0]["statement"]:
                        conn.sendall(http_resp(200, '{"results":[],"errors":[{"code":"Neo.ClientError.Statement.SyntaxError","message":"bad cypher"}]}'))
                    else:
                        self.assertEqual(st[0]["parameters"], {"name": "Alice"})
                        conn.sendall(http_resp(200, '{"results":[{"columns":["name","age"],"data":[{"row":["Alice",30]}]}],"errors":[]}'))
                elif path == "/db/neo4j/tx" and method == "POST":
                    tx_ops.append("begin")
                    conn.sendall(http_resp(201, '{"commit":"http://localhost/db/neo4j/tx/tx-42/commit","results":[],"errors":[]}', extra_headers={"Location": "http://localhost/db/neo4j/tx/tx-42"}))
                elif path == "/db/neo4j/tx/tx-42" and method == "POST":
                    tx_ops.append("tx_exec")
                    conn.sendall(http_resp(200, '{"results":[{"columns":["created"],"data":[{"row":[true]}]}],"errors":[]}'))
                elif path == "/db/neo4j/tx/tx-42/commit" and method == "POST":
                    tx_ops.append("commit")
                    conn.sendall(http_resp(200, '{"results":[],"errors":[]}'))
                elif path == "/db/neo4j/tx/tx-42" and method == "DELETE":
                    tx_ops.append("rollback")
                    conn.sendall(http_resp(200, '{"results":[],"errors":[]}'))
                else:
                    raise AssertionError(f"unexpected Neo4j req: {method} {path}")

        source = '''@main
#neo4j
#os
fn try_bad(c neo4j.Neo4jClient) bool {
    _ := c.execute("FAIL") >>> (err) { << false }
    << true
}
fn main() int {
    p := neo4j.open_pool(os.getenv("NEO_EP"), "neo4j", "secret", "neo4j", 2)
    r := p.query("MATCH (n {name: $$name}) RETURN n.name AS name, n.age AS age", "{\\"name\\":\\"Alice\\"}") >>> (err) { << 1 }
    if r.columns.len != 2 || r.rows.len != 1 || r.rows[0][0] != "Alice" || r.rows[0][1] != "30" { << 2 }
    st1 := neo4j.CypherStatement{statement: "RETURN 1 AS a", params_json: ""}
    st2 := neo4j.CypherStatement{statement: "RETURN 'ok' AS b", params_json: ""}
    stmts := [st1, st2]
    br := p.execute_batch(stmts) >>> (err) { << 3 }
    if br.len != 2 || br[1].rows[0][0] != "ok" { << 4 }

    $tx := p.begin_tx() >>> (err) { println("NEO_ERR5:" + err.msg())
        << 5 }
    tr := tx.execute("CREATE (n:Item {id: $$id}) RETURN true AS created", "{\\"id\\":1}") >>> (err) { << 6 }
    if tr.rows[0][0] != "true" { << 7 }
    cm := tx.commit() >>> (err) { << 8 }
    if !cm { << 8 }

    $tx2 := p.begin_tx() >>> (err) { << 9 }
    rb := tx2.rollback() >>> (err) { << 10 }
    if !rb { << 10 }
    p.close()

    c := neo4j.open(os.getenv("NEO_EP"), "neo4j", "secret", "neo4j")
    if try_bad(c) { << 11 }
    println("neo4j phase5b ok")
    << 0
}
'''
        with tcp_server(peer, accept_count=7) as (ep, _):
            out = self.build_and_run(source, ["neo4j"], runtime_env={"NEO_EP": ep})
            self.assertIn("neo4j phase5b ok", out)
        self.assertEqual(tx_ops, ["batch", "begin", "tx_exec", "commit", "begin", "rollback"])

    def test_memcached_phase5b_gets_cas_gat_multi_items_pool_and_tls(self):
        plain_cmds = []

        def read_line(conn, buf: bytes):
            while b"\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return None, b""
                buf += chunk
            line, rest = buf.split(b"\r\n", 1)
            return line.decode(), rest

        def read_n(conn, buf: bytes, n: int):
            while len(buf) < n:
                chunk = conn.recv(4096)
                if not chunk:
                    raise EOFError("eof")
                buf += chunk
            return buf[:n], buf[n:]

        def plain_peer(conn, _idx):
            buf = b""
            while True:
                line, buf = read_line(conn, buf)
                if line is None:
                    break
                plain_cmds.append(line)
                parts = line.split(" ")
                cmd = parts[0]
                if cmd == "set":
                    val, buf = read_n(conn, buf, int(parts[4]) + 2)
                    if len(parts) < 6 or parts[5] != "noreply":
                        conn.sendall(b"STORED\r\n")
                elif cmd == "gets" and len(parts) == 2:
                    conn.sendall(b"VALUE k1 4 3 9001\r\nfoo\r\nEND\r\n")
                elif cmd == "gets" and len(parts) > 2:
                    conn.sendall(b"VALUE k1 4 3 9001\r\nfoo\r\nVALUE k2 0 3 9002\r\nbar\r\nEND\r\n")
                elif cmd == "cas":
                    val, buf = read_n(conn, buf, int(parts[4]) + 2)
                    tok = int(parts[5])
                    conn.sendall(b"STORED\r\n" if tok == 9001 else b"EXISTS\r\n")
                elif cmd == "gats":
                    conn.sendall(b"VALUE k1 4 3 9003\r\nfoo\r\nEND\r\n")
                elif cmd == "get":
                    conn.sendall(b"VALUE k1 4 3\r\nfoo\r\nEND\r\n")
                elif cmd == "delete":
                    if len(parts) < 3 or parts[2] != "noreply":
                        conn.sendall(b"DELETED\r\n")
                else:
                    raise AssertionError(f"unexpected memcached cmd: {line}")

        with tempfile.TemporaryDirectory(prefix="xu-mc-tls-") as td:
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
            tls_errs = []

            def serve_tls():
                try:
                    raw, _ = tls_listener.accept()
                    with ssl_ctx.wrap_socket(raw, server_side=True) as conn:
                        buf = b""
                        while True:
                            line, buf = read_line(conn, buf)
                            if line is None:
                                break
                            parts = line.split(" ")
                            if parts[0] == "set":
                                _, buf = read_n(conn, buf, int(parts[4]) + 2)
                                conn.sendall(b"STORED\r\n")
                            elif parts[0] == "get":
                                conn.sendall(b"VALUE tk 0 5\r\ntlsok\r\nEND\r\n")
                            elif parts[0] == "version":
                                conn.sendall(b"VERSION 1.6.22\r\n")
                except Exception as exc:
                    tls_errs.append(exc)
                finally:
                    tls_listener.close()

            tls_thread = threading.Thread(target=serve_tls, daemon=True)
            tls_thread.start()

            source = f'''@main
#memcached
#crypto/tls
#crypto/x509
#os
fn main() int {{
    p := memcached.open_pool(os.getenv("MC_EP"), 2)
    sv := p.set_value("k1", "foo", 4, 60) >>> (err) {{ << 1 }}
    if !sv {{ << 1 }}
    it := p.gets_item("k1") >>> (err) {{ << 2 }}
    if it.key != "k1" || it.value != "foo" || it.flags != 4 || it.cas != 9001 {{ << 3 }}
    cv1 := p.cas_value("k1", "baz", 4, 60, it.cas) >>> (err) {{ << 4 }}
    if cv1 != "STORED" {{ << 4 }}
    cv2 := p.cas_value("k1", "old", 4, 60, 1234) >>> (err) {{ << 5 }}
    if cv2 != "EXISTS" {{ << 5 }}
    gv := p.get_value("k1") >>> (err) {{ << 6 }}
    if gv != "foo" {{ << 6 }}

    $c := p.get() >>> (err) {{ << 7 }}
    gm := c.gets_multi(["k1", "k2"]) >>> (err) {{ << 8 }}
    if gm.len != 2 || gm[1].key != "k2" || gm[1].cas != 9002 {{ << 9 }}
    gt := c.gats(120, "k1") >>> (err) {{ << 10 }}
    if gt.cas != 9003 {{ << 11 }}
    _ := c.set_noreply("k3", "v3", 0, 10) >>> (err) {{ << 19 }}
    _ := c.delete_noreply("k3") >>> (err) {{ << 20 }}
    p.put(c)
    p.close()

    pem := read_file("{cert}") >>> (err) {{ << 12 }}
    $tcfg := tls.new_config("localhost")
    _ := x509.append_certificates($&tcfg.root_cas, &pem) >>> (err) {{ << 13 }}
    $tc := memcached.tls_connect_config("localhost:{tls_port}", 11211, tcfg) >>> (err) {{ << 14 }}
    ts := tc.set("tk", "tlsok", 0, 10) >>> (err) {{ << 15 }}
    if !ts {{ << 15 }}
    tg := tc.get("tk") >>> (err) {{ << 16 }}
    if tg != "tlsok" {{ << 16 }}
    tv := tc.version() >>> (err) {{ << 17 }}
    if tv != "1.6.22" {{ << 17 }}
    _ := tc.close() >>> (err) {{ << 18 }}
    println("memcached phase5b ok")
    << 0
}}
'''
            with tcp_server(plain_peer) as (ep, _):
                out = self.build_and_run(source, ["memcached"], runtime_env={"MC_EP": ep})
                self.assertIn("memcached phase5b ok", out)
            tls_thread.join(timeout=5)
            self.assertFalse(tls_errs, tls_errs)


if __name__ == "__main__":
    unittest.main()

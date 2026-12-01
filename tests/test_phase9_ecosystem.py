import base64
import hashlib
import http.server
import json
import shutil
import socketserver
import struct
import threading
import tempfile
import unittest
import urllib.parse
import subprocess
from pathlib import Path

from tests.test_v116_batch1_hardening import build_xu_no_codesign, xu_env


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _ws_recv_frame(sock) -> tuple[int, bytes]:
    hdr = b""
    while len(hdr) < 2:
        chunk = sock.recv(2 - len(hdr))
        if not chunk:
            return 8, b""
        hdr += chunk
    b0, b1 = hdr[0], hdr[1]
    opcode = b0 & 0x0F
    masked = (b1 & 0x80) != 0
    length = b1 & 0x7F
    if length == 126:
        ext = b""
        while len(ext) < 2:
            ext += sock.recv(2 - len(ext))
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = b""
        while len(ext) < 8:
            ext += sock.recv(8 - len(ext))
        length = struct.unpack("!Q", ext)[0]
    mask = b""
    if masked:
        while len(mask) < 4:
            mask += sock.recv(4 - len(mask))
    payload = bytearray()
    while len(payload) < length:
        chunk = sock.recv(length - len(payload))
        if not chunk:
            break
        payload.extend(chunk)
    if masked:
        for i in range(len(payload)):
            payload[i] ^= mask[i % 4]
    return opcode, bytes(payload)


def _ws_send_frame(sock, opcode: int, data: bytes) -> None:
    n = len(data)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    sock.sendall(bytes(header) + data)


class TestPhase9Ecosystem(unittest.TestCase):
    def test_oauth2_flows_pkce_device_and_tokensource(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p9_oauth2_"))
        state = {
            "cc_calls": 0,
            "device_polls": 0,
            "revoked": [],
            "auth_headers": [],
        }

        class MockOAuthHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8", errors="replace")
                form = urllib.parse.parse_qs(body)
                auth_h = self.headers.get("Authorization", "")
                if auth_h:
                    state["auth_headers"].append(auth_h)

                def send_json(code: int, obj: dict):
                    raw = json.dumps(obj).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                if self.path == "/device":
                    send_json(200, {
                        "device_code": "dev-code-123",
                        "user_code": "ABCD-1234",
                        "verification_uri": "https://example.test/activate",
                        "verification_uri_complete": "https://example.test/activate?user_code=ABCD-1234",
                        "expires_in": 600,
                        "interval": 1,
                    })
                    return

                if self.path == "/introspect":
                    tok = form.get("token", [""])[0]
                    send_json(200, {
                        "active": tok == "code-tok",
                        "scope": "read write",
                        "client_id": "my-client",
                        "username": "alice",
                        "sub": "u-42",
                        "exp": 1999999999,
                    })
                    return

                if self.path == "/revoke":
                    state["revoked"].append(form.get("token", [""])[0])
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if self.path == "/token":
                    gt = form.get("grant_type", [""])[0]
                    if gt == "authorization_code":
                        if form.get("code", [""])[0] != "auth-code-1" or form.get("code_verifier", [""])[0] != "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk":
                            send_json(400, {"error": "invalid_grant"})
                            return
                        send_json(200, {
                            "access_token": "code-tok",
                            "token_type": "bearer",
                            "refresh_token": "rt-1",
                            "expires_in": 3600,
                            "scope": "read write",
                            "id_token": "id.jwt.tok",
                        })
                        return
                    if gt == "client_credentials":
                        state["cc_calls"] += 1
                        send_json(200, {
                            "access_token": f"cc-tok-{state['cc_calls']}",
                            "token_type": "Bearer",
                            "expires_in": 3600,
                        })
                        return
                    if gt == "refresh_token":
                        send_json(200, {
                            "access_token": "refreshed-tok",
                            "token_type": "Bearer",
                            "refresh_token": "rt-2",
                            "expires_in": 3600,
                        })
                        return
                    if gt == "urn:ietf:params:oauth:grant-type:device_code":
                        state["device_polls"] += 1
                        if state["device_polls"] == 1:
                            send_json(400, {"error": "authorization_pending"})
                        elif state["device_polls"] == 2:
                            send_json(400, {"error": "slow_down"})
                        else:
                            send_json(200, {
                                "access_token": "device-tok",
                                "token_type": "Bearer",
                                "expires_in": 600,
                            })
                        return

                self.send_response(404)
                self.end_headers()

        srv = _ThreadedHTTPServer(("127.0.0.1", 0), MockOAuthHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            base = f"http://127.0.0.1:{port}"
            exe = build_xu_no_codesign(
                work,
                "oauth2_check",
                rf'''@main
#strings
oa #"github.com/xulang-org/packages/oauth2"

fn run() int {{
    // 1. RFC 7636 PKCE test vector
    rfc_verifier := "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    rfc_expected := "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    got_ch := oa.pkce_challenge_s256(&rfc_verifier)
    if got_ch != rfc_expected {{
        eprintln("RFC 7636 challenge mismatch: " + got_ch)
        << 2
    }}
    pkce := oa.generate_pkce() >>>
    if pkce.verifier.len < 43 || pkce.challenge.len < 43 || pkce.method != "S256" {{
        eprintln("generate_pkce invalid")
        << 3
    }}
    st := oa.generate_state() >>>
    if st.len < 20 {{
        eprintln("generate_state short")
        << 4
    }}

    $cfg := oa.new_config("my-client", "my-secret", "{base}/token")
    cfg.auth_url = "https://auth.example.test/authorize"
    cfg.redirect_url = "https://app.example.test/cb"
    cfg.device_auth_url = "{base}/device"
    cfg.introspect_url = "{base}/introspect"
    cfg.revoke_url = "{base}/revoke"
    cfg.scopes = ["read", "write"]

    aurl := oa.auth_code_url(&cfg, "st123", got_ch)
    if !strings.contains(&aurl, "response_type=code") ||
       !strings.contains(&aurl, "code_challenge=" + rfc_expected) ||
       !strings.contains(&aurl, "code_challenge_method=S256") {{
        eprintln("auth_code_url mismatch: " + aurl)
        << 5
    }}

    // 2. Authorization code + PKCE exchange
    t1 := oa.exchange_code(&cfg, "auth-code-1", rfc_verifier) >>>
    if t1.access_token != "code-tok" || t1.auth_header() != "Bearer code-tok" || t1.refresh_token != "rt-1" || !t1.is_valid(60) {{
        eprintln("exchange_code mismatch")
        << 6
    }}

    // 3. TokenSource caching (client_credentials)
    $cfg_cc := oa.new_config("my-client", "my-secret", "{base}/token")
    ts_cc := oa.new_client_credentials_source(cfg_cc, 60)
    cc1 := ts_cc.access_token() >>>
    cc2 := ts_cc.access_token() >>>
    cc3 := ts_cc.force_refresh() >>>
    if cc1 != "cc-tok-1" || cc2 != "cc-tok-1" || cc3.access_token != "cc-tok-2" {{
        eprintln("TokenSource cc mismatch: " + cc1 + "," + cc2 + "," + cc3.access_token)
        << 7
    }}

    // 4. TokenSource auto-refresh for expired initial token
    $cfg2 := oa.new_config("my-client", "my-secret", "{base}/token")
    expired := oa.Token{{
        access_token: "old",
        token_type: "Bearer",
        refresh_token: "rt-1",
        scope: "",
        id_token: "",
        expires_in: 1,
        expires_at_sec: 1
    }}
    ts_ref := oa.new_refresh_source(cfg2, expired, 30)
    hdr := ts_ref.auth_header() >>>
    if hdr != "Bearer refreshed-tok" {{
        eprintln("refresh source mismatch: " + hdr)
        << 8
    }}

    // 5. Device flow polling (pending -> slow_down -> ok)
    dev := oa.request_device_code(&cfg) >>>
    if dev.user_code != "ABCD-1234" {{
        eprintln("device auth mismatch")
        << 9
    }}
    dtok := oa.poll_device_token(&cfg, dev.device_code, 20, 5) >>>
    if dtok.access_token != "device-tok" {{
        eprintln("device poll mismatch")
        << 10
    }}

    // 6. Introspect & Revoke
    ir := oa.introspect_token(&cfg, "code-tok") >>>
    if !ir.active || ir.sub != "u-42" {{
        eprintln("introspect mismatch")
        << 11
    }}
    rc := oa.revoke_token(&cfg, "code-tok", "access_token") >>>
    if rc != 200 {{
        eprintln("revoke mismatch")
        << 12
    }}

    println("OAUTH2_P9_OK")
    << 0
}}

fn main() int {{
    << run() >>> (err) {{
        eprintln("oauth2 err: " + err.msg())
        << 1
    }}
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=30)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("OAUTH2_P9_OK", res.stdout)
            self.assertEqual(state["cc_calls"], 2)
            self.assertEqual(state["device_polls"], 3)
            self.assertEqual(state["revoked"], ["code-tok"])
            expected_basic = "Basic " + base64.b64encode(b"my-client:my-secret").decode("ascii")
            self.assertIn(expected_basic, state["auth_headers"])
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work, ignore_errors=True)

    def test_otel_w3c_tracer_meter_logger_and_otlp_exporter(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p9_otel_"))
        captured = {"traces": None, "metrics": None, "logs": None, "trace_attempts": 0, "auths": []}

        class MockOtlpHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                auth = self.headers.get("X-Otel-Auth", "")
                if auth:
                    captured["auths"].append(auth)
                if self.path == "/v1/traces":
                    captured["trace_attempts"] += 1
                    if captured["trace_attempts"] == 1:
                        self.send_response(503)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    captured["traces"] = json.loads(raw)
                elif self.path == "/v1/metrics":
                    captured["metrics"] = json.loads(raw)
                elif self.path == "/v1/logs":
                    captured["logs"] = json.loads(raw)
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                resp = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        srv = _ThreadedHTTPServer(("127.0.0.1", 0), MockOtlpHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            exe = build_xu_no_codesign(
                work,
                "otel_check",
                rf'''@main
#strings
otel #"github.com/xulang-org/packages/otel"

fn check_bad_tp(s string) bool {{
    _ := otel.parse_traceparent(&s) >>> (_) {{ << true }}
    << false
}}

fn run() int {{
    // 1. W3C traceparent parse/format/inject/extract
    good_tp := "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    $sc := otel.parse_traceparent(&good_tp) >>>
    if !sc.is_valid() || !sc.is_sampled() || otel.format_traceparent(&sc) != good_tp {{
        eprintln("traceparent roundtrip mismatch")
        << 2
    }}
    if !check_bad_tp("ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01") ||
       !check_bad_tp("00-00000000000000000000000000000000-00f067aa0ba902b7-01") ||
       !check_bad_tp("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01") {{
        eprintln("invalid traceparent accepted")
        << 3
    }}
    $hdrs := map[string]string{{}}
    hdrs["TraceParent"] = good_tp + ""
    hdrs["TraceState"] = "rojo=00f067aa0ba902b7"
    extracted := otel.extract_headers(&hdrs)
    if !extracted.is_valid() || extracted.trace_state != "rojo=00f067aa0ba902b7" {{
        eprintln("extract_headers failed")
        << 4
    }}

    // 2. Tracer parent/child spans + attributes + events + error
    $tr := otel.new_tracer("checkout-api", "2.1.0")
    tr.add_resource_attr(otel.attr_string("deployment.env", "prod"))
    $root := tr.start_span_from_headers(&hdrs, "GET /checkout", otel.SPAN_KIND_SERVER)
    root.set_string("http.method", "GET")
    root.set_int("http.status_code", 200)
    root.set_float("latency_ms", 12.5)
    root.set_bool("cache.hit", true)
    rc := root.context()
    $child := tr.start_child_span(&rc, "db.query", otel.SPAN_KIND_CLIENT)
    child.record_error("timeout")
    tr.finish_span($&child)
    root.set_status(otel.STATUS_OK, "")
    tr.finish_span($&root)
    if tr.pending_count() != 2 {{
        eprintln("pending_count mismatch")
        << 5
    }}

    // 3. Meter counter/gauge/histogram
    $mt := otel.new_meter("checkout-api", "2.1.0")
    mattrs := [otel.attr_string("route", "/checkout")]
    mt.record_counter("http.requests", "1", 42.0, &mattrs)
    mt.record_gauge("queue.depth", "1", 7.0, &mattrs)
    bounds := [10.0, 50.0, 100.0]
    vals := [5.0, 12.0, 75.0, 200.0]
    mt.record_histogram("http.duration", "ms", &bounds, &vals, &mattrs)

    // 4. Logger correlated with span
    $lg := otel.new_logger("checkout-api", "2.1.0")
    lattrs := [otel.attr_int("attempt", 2)]
    lg.error("downstream slow", &rc, &lattrs)

    // 5. OTLP HTTP Exporter (with retry on 503 + auth header)
    $exp := otel.new_exporter("http://127.0.0.1:{port}")
    exp.add_header("X-Otel-Auth", "secret-key")
    exp.set_max_retries(2)
    c1 := exp.export_traces($&tr) >>>
    c2 := exp.export_metrics($&mt) >>>
    c3 := exp.export_logs($&lg) >>>
    if c1 != 200 || c2 != 200 || c3 != 200 || tr.pending_count() != 0 || mt.pending_count() != 0 || lg.pending_count() != 0 {{
        eprintln("export failed or buffers not cleared")
        << 6
    }}

    println("OTEL_P9_OK")
    << 0
}}

fn main() int {{
    << run() >>> (err) {{
        eprintln("otel err: " + err.msg())
        << 1
    }}
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=30)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("OTEL_P9_OK", res.stdout)
            self.assertEqual(captured["trace_attempts"], 2)
            self.assertIn("secret-key", captured["auths"])

            spans = captured["traces"]["resourceSpans"][0]["scopeSpans"][0]["spans"]
            self.assertEqual(len(spans), 2)
            self.assertEqual(spans[0]["name"], "db.query")
            self.assertEqual(spans[0]["status"]["code"], 2)
            self.assertEqual(spans[0]["events"][0]["name"], "exception")
            self.assertEqual(spans[1]["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736")
            self.assertEqual(spans[1]["parentSpanId"], "00f067aa0ba902b7")

            metrics = captured["metrics"]["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
            self.assertEqual(len(metrics), 3)
            self.assertIn("sum", metrics[0])
            self.assertIn("gauge", metrics[1])
            self.assertEqual(metrics[2]["histogram"]["dataPoints"][0]["bucketCounts"], ["1", "1", "1", "1"])

            log_rec = captured["logs"]["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]
            self.assertEqual(log_rec["severityText"], "ERROR")
            self.assertEqual(log_rec["traceId"], "4bf92f3577b34da6a3ce929d0e0e4736")
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work, ignore_errors=True)

    def test_graphql_http_get_batch_errors_and_ws_subscription(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p9_gql_"))
        state = {"auth_tokens": [], "ws_subprotocol": "", "saw_pong": False}

        class MockGqlHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.headers.get("Upgrade", "").lower() == "websocket":
                    key = self.headers.get("Sec-WebSocket-Key", "")
                    proto = self.headers.get("Sec-WebSocket-Protocol", "")
                    state["ws_subprotocol"] = proto
                    accept = base64.b64encode(
                        hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                    ).decode("ascii")
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    if proto:
                        self.send_header("Sec-WebSocket-Protocol", "graphql-transport-ws")
                    self.end_headers()

                    sock = self.connection
                    op, pl = _ws_recv_frame(sock)
                    init_msg = json.loads(pl.decode("utf-8"))
                    if init_msg.get("type") == "connection_init":
                        _ws_send_frame(sock, 1, json.dumps({"type": "connection_ack"}).encode("utf-8"))
                    op, pl = _ws_recv_frame(sock)
                    sub_msg = json.loads(pl.decode("utf-8"))
                    sid = sub_msg.get("id", "1")
                    # Send server ping and verify client sends pong
                    _ws_send_frame(sock, 1, json.dumps({"type": "ping"}).encode("utf-8"))
                    op, pl = _ws_recv_frame(sock)
                    if op == 1 and json.loads(pl.decode("utf-8")).get("type") == "pong":
                        state["saw_pong"] = True
                    # Send 2 subscription next events + complete
                    _ws_send_frame(sock, 1, json.dumps({"id": sid, "type": "next", "payload": {"data": {"tick": 1}}}).encode("utf-8"))
                    _ws_send_frame(sock, 1, json.dumps({"id": sid, "type": "next", "payload": {"data": {"tick": 2}}}).encode("utf-8"))
                    _ws_send_frame(sock, 1, json.dumps({"id": sid, "type": "complete"}).encode("utf-8"))
                    return

                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                auth = self.headers.get("Authorization", "")
                if auth:
                    state["auth_tokens"].append(auth)
                body = json.dumps({"data": {"getQuery": qs.get("query", [""])[0]}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                auth = self.headers.get("Authorization", "")
                if auth:
                    state["auth_tokens"].append(auth)
                req = json.loads(raw)

                def handle_one(item: dict) -> dict:
                    q = item.get("query", "")
                    if "__schema" in q:
                        return {"data": {"__schema": {"queryType": {"name": "Query"}, "types": [{"name": "User", "kind": "OBJECT"}]}}}
                    if "badField" in q:
                        return {
                            "data": None,
                            "errors": [{
                                "message": "Cannot query field badField",
                                "locations": [{"line": 1, "column": 9}],
                                "path": ["user", "badField"],
                                "extensions": {"code": "GRAPHQL_VALIDATION_FAILED"},
                            }],
                        }
                    if "mutation" in q:
                        return {"data": {"updateName": {"ok": True}}}
                    opn = item.get("operationName", "")
                    v = item.get("variables", {})
                    return {"data": {"hello": v.get("name", "anon"), "op": opn}}

                if isinstance(req, list):
                    out = [handle_one(x) for x in req]
                else:
                    out = handle_one(req)
                body = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = _ThreadedHTTPServer(("127.0.0.1", 0), MockGqlHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            exe = build_xu_no_codesign(
                work,
                "gql_check",
                rf'''@main
#strings
gql #"github.com/xulang-org/packages/graphql"

fn run() int {{
    $cli := gql.new_client("http://127.0.0.1:{port}/graphql")
    cli.set_bearer_token("gql-secret")
    cli.add_header("X-App", "xu-test")

    // 1. Named query + variables
    r1 := cli.query_named("query Greet(\$name: String) {{ hello }}", "Greet", "{{\"name\":\"Xu\"}}") >>>
    if r1.has_errors() || !strings.contains(&r1.data_json, "\"hello\":\"Xu\"") {{
        eprintln("query_named mismatch: " + r1.data_json)
        << 2
    }}

    // 2. Mutation
    rm := cli.mutate("mutation {{ updateName {{ ok }} }}", "") >>>
    if !strings.contains(&rm.data_json, "\"ok\":true") {{
        eprintln("mutate mismatch")
        << 3
    }}

    // 3. HTTP GET query
    greq := gql.new_request("{{ ping }}")
    rg := cli.query_get(&greq) >>>
    if !strings.contains(&rg.data_json, "\"getQuery\":\"{{ ping }}\"") {{
        eprintln("query_get mismatch: " + rg.data_json)
        << 4
    }}

    // 4. Batch execute + structured GraphQLError
    b1 := gql.new_request_vars("query A {{ hello }}", "A", "{{\"name\":\"Batch\"}}")
    b2 := gql.new_request("{{ badField }}")
    breqs := [b1, b2]
    bresp := cli.batch_execute(&breqs) >>>
    if bresp.len != 2 || bresp[0].has_errors() || !bresp[1].has_errors() {{
        eprintln("batch_execute mismatch")
        << 5
    }}
    e0 := &bresp[1].errors[0]
    if e0.message != "Cannot query field badField" || e0.locations.len != 1 || e0.locations[0].column != 9 || !strings.contains(&e0.extensions_json, "GRAPHQL_VALIDATION_FAILED") {{
        eprintln("GraphQLError detail mismatch")
        << 6
    }}

    // 5. Introspection
    ir := cli.introspect_types() >>>
    if !strings.contains(&ir.data_json, "\"User\"") {{
        eprintln("introspect mismatch")
        << 7
    }}

    // 6. WebSocket subscription (graphql-transport-ws)
    sreq := gql.new_request("subscription {{ tick }}")
    hdrs := ["Authorization: Bearer gql-secret"]
    $sub := gql.subscribe("ws://127.0.0.1:{port}/graphql", &hdrs, "{{\"token\":\"abc\"}}", &sreq) >>>
    ev1 := sub.next_event()
    ev2 := sub.next_event()
    ev3 := sub.next_event()
    sub.close()
    if ev1.kind != "next" || !strings.contains(&ev1.data_json, "\"tick\":1") ||
       ev2.kind != "next" || !strings.contains(&ev2.data_json, "\"tick\":2") ||
       ev3.kind != "complete" || !ev3.done {{
        eprintln("subscription mismatch: " + ev1.kind + "," + ev2.kind + "," + ev3.kind)
        << 8
    }}

    println("GRAPHQL_P9_OK")
    << 0
}}

fn main() int {{
    << run() >>> (err) {{
        eprintln("graphql err: " + err.msg())
        << 1
    }}
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=30)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("GRAPHQL_P9_OK", res.stdout)
            self.assertEqual(state["ws_subprotocol"], "graphql-transport-ws")
            self.assertTrue(state["saw_pong"])
            self.assertIn("Bearer gql-secret", state["auth_tokens"])
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work, ignore_errors=True)

    def test_cron_parser_evaluator_and_scheduler(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p9_cron_"))
        try:
            exe = build_xu_no_codesign(
                work,
                "cron_check",
                r'''@main
#time
cron #"github.com/xulang-org/packages/cron"

fn on_job(name &string, scheduled time.Time) {
    _ := name
    _ := scheduled
}

fn check_impossible_fails() bool {
    s := cron.parse("0 0 30 2 *") >>> (_) { << false }
    _ := s.next(time.date(2025, 1, 1, 0, 0, 0, 0)) >>> (_) { << true }
    << false
}

fn run() int {
    // 1. 5-field + named weekdays & ranges
    s1 := cron.parse("15 9 * * MON-FRI") >>>
    t_fri := time.date(2025, 1, 3, 9, 15, 0, 0) // Friday
    t_sat := time.date(2025, 1, 4, 9, 15, 0, 0) // Saturday
    if !s1.matches(t_fri) || s1.matches(t_sat) {
        eprintln("weekday match mismatch")
        << 2
    }

    // 2. Leap year Feb 29
    s_leap := cron.parse("0 0 29 2 *") >>>
    nxt_leap := s_leap.next(time.date(2025, 3, 1, 0, 0, 0, 0)) >>>
    if nxt_leap.format_rfc3339() != "2028-02-29T00:00:00Z" {
        eprintln("leap year mismatch: " + nxt_leap.format_rfc3339())
        << 3
    }

    // 3. Impossible date (Feb 30) throws cleanly
    if !check_impossible_fails() {
        eprintln("Feb 30 did not fail")
        << 4
    }

    // 4. POSIX DOM/DOW OR semantics when both non-wildcard
    s_or := cron.parse("0 0 15 * 1") >>> // 15th OR Monday
    t_15 := time.date(2025, 1, 15, 0, 0, 0, 0) // Wednesday 15th
    t_mon := time.date(2025, 1, 6, 0, 0, 0, 0) // Monday 6th
    if !s_or.matches(t_15) || !s_or.matches(t_mon) {
        eprintln("POSIX DOM/DOW OR mismatch")
        << 5
    }

    // 5. 6-field with seconds + next_n
    s6 := cron.parse_with_seconds("*/20 0 12 * * *") >>>
    seq := s6.next_n(time.date(2025, 1, 1, 11, 59, 50, 0), 3) >>>
    if seq.len != 3 ||
       seq[0].format_rfc3339() != "2025-01-01T12:00:00Z" ||
       seq[1].format_rfc3339() != "2025-01-01T12:00:20Z" ||
       seq[2].format_rfc3339() != "2025-01-01T12:00:40Z" {
        eprintln("6-field next_n mismatch")
        << 6
    }

    // 6. Macros (@daily, @hourly, @every 5m)
    s_ev := cron.parse("@every 5m") >>>
    ev_n := s_ev.next(time.date(2025, 1, 1, 0, 0, 0, 0)) >>>
    if ev_n.format_rfc3339() != "2025-01-01T00:05:00Z" {
        eprintln("@every 5m mismatch: " + ev_n.format_rfc3339())
        << 7
    }

    // 7. Scheduler add_job / run_due / remove_job
    $sched := cron.new_scheduler()
    base := time.date(2025, 1, 1, 0, 0, 0, 0)
    _ := sched.add_job("fast", "@every 10s", base, on_job) >>>
    _ := sched.add_job("slow", "*/1 * * * *", base, on_job) >>>
    if sched.list_jobs().len != 2 {
        eprintln("list_jobs len mismatch")
        << 8
    }
    r1 := sched.run_due(time.date(2025, 1, 1, 0, 0, 5, 0))
    r2 := sched.run_due(time.date(2025, 1, 1, 0, 0, 10, 0))
    r3 := sched.run_due(time.date(2025, 1, 1, 0, 1, 0, 0))
    if r1 != 0 || r2 != 1 || r3 != 2 {
        eprintln("scheduler run_due mismatch: " + str(r1) + "," + str(r2) + "," + str(r3))
        << 9
    }
    if !sched.remove_job("fast") || sched.list_jobs().len != 1 {
        eprintln("remove_job mismatch")
        << 10
    }

    println("CRON_P9_OK")
    << 0
}

fn main() int {
    << run() >>> (err) {
        eprintln("cron err: " + err.msg())
        << 1
    }
}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=30)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("CRON_P9_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

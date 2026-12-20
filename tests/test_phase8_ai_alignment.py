import http.server
import json
import shutil
import socketserver
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from tests.test_v116_batch1_hardening import build_xu_no_codesign, xu_env


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TestPhase8AIAlignment(unittest.TestCase):
    def test_openai_error_format_preserves_message_and_status(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p8_oai_"))

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                body = json.dumps({"error": {"message": "invalid key"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            exe = build_xu_no_codesign(
                work,
                "oai_err_check",
                f'''@main
#strings
openai #"github.com/xulang-org/packages/openai"

fn main() int {{
    bad := openai.new_client("http://127.0.0.1:{port}", "wrong")
    _ := bad.list_models() >>> (err) {{
        msg := err.msg()
        println("ERR:" + msg)
        if !strings.has_prefix(&msg, "invalid key") {{
            eprintln("missing prefix invalid key")
            << 2
        }}
        if !strings.contains(&msg, "HTTP 401") {{
            eprintln("missing HTTP 401")
            << 3
        }}
        << 0
    }}
    << 1
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=20)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("ERR:invalid key (HTTP 401)", res.stdout)
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work, ignore_errors=True)

    def test_a2a_hardening_chunked_sse_retries_list_and_retention(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p8_a2a_"))
        state = {"send_attempts": 0, "custom_headers": []}

        class MockA2AHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                req = json.loads(raw)
                method = req.get("method", "")
                rid = req.get("id", "1")
                trace_hdr = self.headers.get("X-Trace-Id", "")
                if trace_hdr:
                    state["custom_headers"].append(trace_hdr)

                if method == "tasks/sendSubscribe":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    frames = [
                        {"jsonrpc": "2.0", "id": rid, "result": {"id": "ck-1", "status": {"state": "working"}, "output": "p1"}},
                        {"jsonrpc": "2.0", "id": rid, "result": {"id": "ck-1", "status": {"state": "completed"}, "output": "p1p2"}},
                    ]
                    for fr in frames:
                        data = ("data: " + json.dumps(fr) + "\n\n").encode("utf-8")
                        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                        self.wfile.flush()
                    done_ev = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(done_ev):x}\r\n".encode("ascii") + done_ev + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                state["send_attempts"] += 1
                if state["send_attempts"] <= 2:
                    body = b'{"error":"temporary overload"}'
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                resp = json.dumps({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "id": req["params"]["id"],
                        "status": {"state": "completed"},
                        "output": "recovered",
                    },
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        srv = _ThreadedHTTPServer(("127.0.0.1", 0), MockA2AHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            exe = build_xu_no_codesign(
                work,
                "a2a_p8_check",
                f'''@main
#strings
a2a #"github.com/xulang-org/packages/a2a"

fn echo_worker(tid &string, inp &string) string {{
    << "out:" + *inp
}}

fn run() int {{
    // 1. In-process handle_rpc tasks/list + bounded retention max_tasks=2
    card := a2a.new_agent_card("p8", "test", "http://127.0.0.1", "1.0.0")
    $asrv := a2a.new_server(card, echo_worker)
    asrv.set_max_tasks(2)
    for i in 1:4 {{
        req := "{{\\"jsonrpc\\":\\"2.0\\",\\"id\\":\\"" + str(i) + "\\",\\"method\\":\\"tasks/send\\",\\"params\\":{{\\"id\\":\\"t" + str(i) + "\\",\\"message\\":{{\\"role\\":\\"user\\",\\"parts\\":[{{\\"type\\":\\"text\\",\\"text\\":\\"hi\\"}}]}}}}}}"
        _ := asrv.handle_rpc(&req)
    }}
    lreq := "{{\\"jsonrpc\\":\\"2.0\\",\\"id\\":\\"9\\",\\"method\\":\\"tasks/list\\",\\"params\\":{{}}}}"
    lresp := asrv.handle_rpc(&lreq)
    if strings.contains(&lresp, "\\"t1\\"") || !strings.contains(&lresp, "\\"t2\\"") || !strings.contains(&lresp, "\\"t3\\"") {{
        eprintln("retention mismatch: " + lresp)
        << 2
    }}

    // 2. Client chunked SSE stream + custom headers + retries
    $cli := a2a.new_client("http://127.0.0.1:{port}")
    cli.add_header("X-Trace-Id", "tr-abc")
    cli.set_timeout_ns(5000000000)
    cli.set_max_retries(3)
    c2 := cli.clone_client()
    sevs := c2.send_task_stream("ck-1", "stream-test") >>>
    if sevs.len != 2 || sevs[0].state != "working" || sevs[1].output != "p1p2" {{
        eprintln("chunked SSE mismatch len=" + str(sevs.len))
        << 3
    }}
    tk := c2.send_task("r-1", "retry-test") >>>
    if tk.output != "recovered" {{
        eprintln("retry send_task mismatch: " + tk.output)
        << 4
    }}
    println("A2A_P8_OK")
    << 0
}}

fn main() int {{
    << run() >>> (err) {{
        eprintln("a2a err: " + err.msg())
        << 1
    }}
}}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=30)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("A2A_P8_OK", res.stdout)
            self.assertEqual(state["send_attempts"], 3)
            self.assertIn("tr-abc", state["custom_headers"])
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(work, ignore_errors=True)

    def test_prompt_hardening_conditionals_defaults_registry_and_extractors(self):
        work = Path(tempfile.mkdtemp(prefix="xu_p8_prompt_"))
        try:
            exe = build_xu_no_codesign(
                work,
                "prompt_p8_check",
                r'''@main
#strings
prompt #"github.com/xulang-org/packages/prompt"

fn run() int {
    tpl := "Hello {{name|World}}!{{#if show_role}} Role={{role}}.{{#if admin}} [ADMIN]{{/if}}{{/if}}"
    vars_list := prompt.extract_variables(&tpl)
    if vars_list.len != 4 || vars_list[0] != "name" || vars_list[1] != "show_role" || vars_list[2] != "role" || vars_list[3] != "admin" {
        eprintln("extract_variables mismatch len=" + str(vars_list.len))
        << 2
    }

    $v1 := map[string]string{}
    v1["show_role"] = "true"
    v1["role"] = "reviewer"
    v1["admin"] = "false"
    r1 := prompt.render_template(&tpl, &v1, &[]string{}) >>>
    if r1 != "Hello World! Role=reviewer." {
        eprintln("r1 mismatch: " + r1)
        << 3
    }

    $v2 := map[string]string{}
    v2["name"] = "Alice"
    v2["show_role"] = "0"
    r2 := prompt.render_template(&tpl, &v2, &[]string{}) >>>
    if r2 != "Hello Alice!" {
        eprintln("r2 mismatch: " + r2)
        << 4
    }

    $reg := prompt.new_registry()
    req_vars := ["task"]
    reg.register(prompt.new_template("code", "1.0", "System {{#if strict}}STRICT{{/if}}", "Solve {{task}} ({{lang|Xu}})", &req_vars))
    reg.register(prompt.new_template("code", "2.0", "SysV2", "SolveV2 {{task}}", &req_vars))
    vers := reg.list_versions(&"code")
    if vers.len != 2 || vers[0] != "1.0" || vers[1] != "2.0" {
        eprintln("list_versions mismatch")
        << 5
    }

    $pv := map[string]string{}
    pv["task"] = "sort"
    pv["strict"] = "yes"
    rp := reg.render_prompt(&"code", &"1.0", &pv) >>>
    if rp.system != "System STRICT" || rp.user != "Solve sort (Xu)" {
        eprintln("render_prompt mismatch: " + rp.system + " | " + rp.user)
        << 6
    }

    saved := reg.to_json()
    $reg2 := prompt.registry_from_json(&saved) >>>
    if !reg2.remove(&"code", &"1.0") {
        eprintln("remove 1.0 failed")
        << 7
    }
    if reg2.list_versions(&"code").len != 1 {
        eprintln("expected 1 version left")
        << 8
    }

    mixed := "First: {\"a\": 1, \"nested\": {\"b\": 2}} and second: [10, 20] tail"
    blocks := prompt.extract_all_json_blocks(&mixed)
    if blocks.len != 2 || blocks[0] != "{\"a\": 1, \"nested\": {\"b\": 2}}" || blocks[1] != "[10, 20]" {
        eprintln("extract_all_json_blocks mismatch len=" + str(blocks.len))
        << 9
    }

    md := "Intro\n```SQL\nSELECT 1;\nSELECT 2;\n```\nOutro"
    code := prompt.extract_code_block(&md, "sql") >>>
    if code != "SELECT 1;\nSELECT 2;" {
        eprintln("extract_code_block mismatch: " + code)
        << 10
    }

    println("PROMPT_P8_OK")
    << 0
}

fn main() int {
    << run() >>> (err) {
        eprintln("prompt err: " + err.msg())
        << 1
    }
}
''',
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, env=xu_env(work), timeout=20)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("PROMPT_P8_OK", res.stdout)
        finally:
            shutil.rmtree(work, ignore_errors=True)

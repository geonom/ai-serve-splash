"""A stand-in for `splash serve` in the tests (stdlib): answers /ready once FAKE_SPLASH_DELAY seconds passed, and every
POST under /v1/ with what it received (path, body, the model it serves), as JSON or, for "stream": true, as events.
FAKE_SPLASH_FAIL=1: exits at once with a line of output, as a Splash that can't load would.
FAKE_SPLASH_MEMORY_FILE: a file with a number; that many starts end as Splash does when memory is short (with
FAKE_SPLASH_REQUIRED: its plan names that many bytes as "minimum required")."""
import json
import os
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
assert args[0] == "serve", args
opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1) if args[i].startswith("--")}
if os.environ.get("FAKE_SPLASH_FAIL") == "1":
    print("error: no such model", opt.get("--model"), flush=True)
    sys.exit(7)
_count = os.environ.get("FAKE_SPLASH_MEMORY_FILE")   # a file holding how many more starts fail for memory
if _count and int(open(_count).read() or 0) > 0:
    left = int(open(_count).read())
    open(_count, "w").write(str(left - 1))
    for i in range(20):
        print(f"memory plan: line {i} of a long plan", flush=True)
    if os.environ.get("FAKE_SPLASH_REQUIRED"):
        n = int(os.environ["FAKE_SPLASH_REQUIRED"])
        print(f"minimum required: {n} bytes ({n / 1048576:.2f} MiB)", flush=True)
        print("deficit: 0 bytes (0.00 MiB)", flush=True)
    print("error: not enough free memory to start (3.1 GiB reclaimable, 2048 MiB protected for macOS, system "
          "pressure warning)", flush=True)
    sys.exit(1)
T0 = time.time()
DELAY = float(os.environ.get("FAKE_SPLASH_DELAY") or 0)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ready":
            self._send(200 if time.time() - T0 >= DELAY else 503, {"ready": time.time() - T0 >= DELAY})
        elif self.path == "/health":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "unknown"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        echo = {"path": self.path, "body": body, "served": opt.get("--model"), "argv": args,
                "env_key": os.environ.get("SPLASH_API_KEY")}
        if body.get("stream"):
            data = b"".join(b"data: " + json.dumps({"n": i, **echo}).encode() + b"\n\n" for i in range(2))
            self._send(200, data + b"data: [DONE]\n\n", "text/event-stream")
        else:
            self._send(200, echo)


class Server(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind asks socket.getfqdn(), a name lookup that can hang on macOS (GitHub's runner)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


Server((opt["--host"], int(opt["--port"])), H).serve_forever()

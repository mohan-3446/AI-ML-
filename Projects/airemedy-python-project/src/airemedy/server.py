from __future__ import annotations

import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


class _Handler(BaseHTTPRequestHandler):
    report_path: Path

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/api/health":
            self._json({"ok": True, "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")})
        elif route == "/api/report":
            try:
                self._send(200, "application/json", self.report_path.read_bytes())
            except OSError as error:
                self._send(404, "text/plain; charset=utf-8", str(error).encode())
        elif route == "/":
            html = "<!doctype html><html><head><meta charset='utf-8'><title>AIRemedy</title></head><body><main><h1>AIRemedy Dashboard</h1><pre id='report'>Loading...</pre></main><script>fetch('/api/report').then(r=>r.json()).then(r=>document.querySelector('#report').textContent=JSON.stringify(r,null,2))</script></body></html>"
            self._send(200, "text/html; charset=utf-8", html.encode())
        else:
            self._send(404, "text/plain; charset=utf-8", b"Not found")

    def _json(self, value: object) -> None:
        self._send(200, "application/json", json.dumps(value).encode())

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


def serve(address: str, report_path: str | Path) -> None:
    host, port_text = address.rsplit(":", 1)
    _Handler.report_path = Path(report_path)
    server = ThreadingHTTPServer((host, int(port_text)), _Handler)
    print(f"AIRemedy dashboard: http://{address}")
    server.serve_forever()

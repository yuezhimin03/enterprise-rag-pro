from __future__ import annotations
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .models import UserContext
from .pipeline import RAGPipeline

STATIC = Path(__file__).resolve().parent.parent / "static"

def make_handler(pipeline: RAGPipeline, eval_runner=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def _json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                page = STATIC / "index.html"
                body = page.read_bytes() if page.exists() else b"<h1>enterprise-rag-pro</h1>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body))); self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/health":
                self._json({"status": "ok", "chunks": len(pipeline.index.chunks),
                            "docs": len(pipeline.index.manifest),
                            "embedder": pipeline.index.embedder.name,
                            "generator": getattr(pipeline.generator, "name", "custom")})
            elif self.path == "/api/eval" and eval_runner:
                self._json(eval_runner())
            else:
                self._json({"error": "not found"}, 404)
        def do_POST(self):
            if self.path != "/api/ask":
                return self._json({"error": "not found"}, 404)
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._json({"error": "invalid json"}, 400)
            question = str(payload.get("question", "")).strip()
            if not question:
                return self._json({"error": "question is required"}, 400)
            roles = payload.get("roles") or ["employee"]
            if isinstance(roles, str):
                roles = [r.strip() for r in roles.split(",") if r.strip()]
            user = UserContext(department=str(payload.get("department", "综合")),
                               roles=tuple(roles))
            self._json(pipeline.ask(question, user).to_dict())
    return Handler

def serve(pipeline: RAGPipeline, host: str = "127.0.0.1", port: int = 8000, eval_runner=None):
    server = ThreadingHTTPServer((host, port), make_handler(pipeline, eval_runner))
    print(f"enterprise-rag-pro serving on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()

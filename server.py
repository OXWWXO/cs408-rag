"""零依赖本地交互演示服务：127.0.0.1:8780。"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from assistant import CS408Assistant
from retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent
CORPUS_PATH = ROOT / "data" / "corpus.json"
WEB_INDEX = ROOT / "web" / "index.html"
EVAL_RESULTS = ROOT / "eval-report" / "results.json"

RETRIEVER = HybridRetriever.from_corpus(CORPUS_PATH)
ASSISTANT = CS408Assistant(RETRIEVER)


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, path: Path) -> None:
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            return self._send_html(WEB_INDEX)
        if parsed.path == "/api/meta":
            return self._send_json(
                {
                    "corpus_size": len(RETRIEVER.docs),
                    "modes": list(HybridRetriever.MODES),
                    "has_api_key": bool(os.getenv("OPENAI_API_KEY")),
                }
            )
        if parsed.path == "/api/eval":
            if not EVAL_RESULTS.exists():
                return self._send_json({"error": "尚未生成评测报告，请先运行 py -3 eval.py"}, 404)
            return self._send_json(json.loads(EVAL_RESULTS.read_text(encoding="utf-8")))
        self._send_json({"error": "Not Found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            return self._send_json({"error": "Not Found"}, 404)
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0 or length > 65536:
            return self._send_json({"error": "请求体大小无效"}, 400)
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            query = str(data.get("query") or "").strip()
            mode = str(data.get("mode") or "hybrid_rerank")
            if not query:
                return self._send_json({"error": "请输入问题"}, 400)
            if mode not in HybridRetriever.MODES:
                return self._send_json({"error": "不支持的检索模式"}, 400)
            res = ASSISTANT.ask(query, mode=mode, top_k=5, live=bool(data.get("live", False)))
            return self._send_json(res)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, 400)

    def log_message(self, fmt: str, *args) -> None:
        return


def main() -> None:
    port = int(os.getenv("RAG_PORT", "8780"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"CS408 RAG 演示已启动：http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

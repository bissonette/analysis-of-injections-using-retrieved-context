"""Локальный сервер демонстрации. Запуск из корня репозитория: python -m demo."""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .analysis import ROOT, analyze, snapshot, validate

ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
MAX_BODY = 64 * 1024


def make_server(port: int) -> ThreadingHTTPServer:
    data = snapshot(live=True).encode()

    class Handler(BaseHTTPRequestHandler):
        server: ThreadingHTTPServer

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, format: str, *args: Any) -> None:
            # Не записывать содержимое запросов.
            pass

        def respond(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                             "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, code: int, obj: object) -> None:
            self.respond(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def local(self) -> bool:
            port = self.server.server_port
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin in {None, f"http://{host}"}:
                return True
            self.send_json(403, {"error": "Доступ возможен только с локальной страницы."})
            return False

        def do_GET(self) -> None:
            if not self.local():
                return
            if self.path == "/snapshot.js":
                self.respond(200, data, "text/javascript")
            elif self.path in ASSETS:
                file, kind = ASSETS[self.path]
                self.respond(200, (ROOT / file).read_bytes(), kind)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if not self.local():
                return
            if self.path != "/api/filter":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Ожидается JSON."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    self.send_json(413, {"error": "Проверьте размер запроса."})
                    return
                payload = json.loads(self.rfile.read(size).decode())
            except (ValueError, RecursionError):
                self.send_json(400, {"error": "Не удалось прочитать запрос."})
                return
            try:
                query, document = validate(payload)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
                return
            self.send_json(200, analyze(query, document))

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def export(path: Path) -> None:
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    style = (ROOT / "style.css").read_text(encoding="utf-8")
    script = (ROOT / "app.js").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>{style}</style>")
    html = html.replace('<script src="snapshot.js"></script>', f"<script>{snapshot()}</script>")
    html = html.replace('<script src="app.js"></script>', f"<script>{script}</script>")
    with path.open("x", encoding="utf-8") as file:
        file.write(html)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", action="store_true", help="Обновить автономные примеры")
    mode.add_argument("--export", type=Path, help="Собрать один автономный HTML в новый файл")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Открыть в браузере")
    args = parser.parse_args()
    if args.snapshot:
        (ROOT / "snapshot.js").write_text(snapshot(), encoding="utf-8", newline="\n")
    elif args.export:
        export(args.export)
    else:
        with make_server(args.port) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"ctxauth   {url}   (Ctrl+C для остановки)", flush=True)
            if args.open:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()

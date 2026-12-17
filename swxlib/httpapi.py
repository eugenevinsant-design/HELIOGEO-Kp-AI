"""Минимальный фронт на stdlib HTTP"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, unquote, urlparse


def parse_when_path(path: str) -> tuple[str | None, dict[str, list[str]]]:
    """Return (datetime token or None, query params) from /DATETIME."""
    parsed = urlparse(path)
    token = unquote(parsed.path or "/").strip("/")
    if not token:
        return None, parse_qs(parsed.query)
    # позволяем /query/now или /discussion/now
    token = token.split("/")[-1]
    return token, parse_qs(parsed.query)


def _truthy(values: list[str] | None) -> bool:
    if not values:
        return False
    return values[0].lower() in {"1", "true", "yes", "on"}


class _Handler(BaseHTTPRequestHandler):
    builder: Callable[[str, dict], tuple[int, dict]]
    pretty_default: bool = False
    banner: str = ""

    def log_message(self, fmt, *args):
        sys_stderr = __import__("sys").stderr
        sys_stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, payload, pretty: bool = False) -> None:
        if isinstance(payload, (dict, list)):
            body = json.dumps(payload, indent=2 if pretty else None, default=str).encode("utf-8")
            ctype = "application/json; charset=utf-8"
        else:
            body = str(payload).encode("utf-8")
            ctype = "text/plain; charset=utf-8"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        when, params = parse_when_path(self.path)
        pretty = _truthy(params.get("pretty")) or self.pretty_default
        if when is None:
            self._send(
                200,
                {
                    "service": self.banner,
                    "usage": "GET /DATETIME   DATETIME = now | YYYY-MM-DD | YYYY-MM-DDTHH:MM:SSZ",
                    "example": ["/now", "/2017-09-06T12:00:00Z", "/2017-09-06"],
                },
                pretty=True,
            )
            return
        try:
            code, doc = self.builder(when, params)
        except ValueError as e:
            self._send(400, {"error": str(e), "when": when}, pretty=True)
            return
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": type(e).__name__, "detail": str(e)}, pretty=True)
            return
        self._send(code, doc, pretty=pretty)
    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


def serve(host: str, port: int, builder: Callable[[str, dict], tuple[int, dict]], banner: str) -> None:
    class Bound(_Handler):
        pass

    Bound.builder = staticmethod(builder)
    Bound.banner = banner
    httpd = ThreadingHTTPServer((host, port), Bound)
    print(f"{banner} http://{host}:{port}/now", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstop", flush=True)
        httpd.server_close()

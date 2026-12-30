"""The page: the files of the web directory, served at /."""

import mimetypes
from http import HTTPStatus
from pathlib import Path

from scrum.api.http import Request, Response

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
"""Where the page's files are."""

_TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}


def serve_page(req: Request, root: Path = WEB_DIR) -> Response:
    """Serves a file of ``root``: ``/`` is its index.html."""
    if req.method not in ("GET", "HEAD"):
        return _text(HTTPStatus.METHOD_NOT_ALLOWED, "405 method not allowed")
    name = req.path.lstrip("/") or "index.html"
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return _text(HTTPStatus.NOT_FOUND, "404 page not found")
    ctype = _TYPES.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if ctype.startswith("text/"):
        ctype += "; charset=utf-8"
    body = path.read_bytes()
    return Response(HTTPStatus.OK, b"" if req.method == "HEAD" else body, [("Content-Type", ctype)])


def _text(status: int, message: str) -> Response:
    return Response(status, message.encode() + b"\n", [("Content-Type", "text/plain; charset=utf-8")])

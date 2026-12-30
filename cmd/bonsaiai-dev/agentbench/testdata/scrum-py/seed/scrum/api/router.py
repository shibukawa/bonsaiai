"""Routing: which handler serves a request, by its method and path."""

from dataclasses import dataclass

from scrum.api.http import Handler, Request


@dataclass
class _Route:
    method: str
    segments: tuple[str, ...]
    handler: Handler

    def match(self, method: str, segments: list[str]) -> dict[str, str] | None:
        """Returns the path's parameters if the route serves the request, else None."""
        if method != self.method or len(segments) != len(self.segments):
            return None
        params: dict[str, str] = {}
        for want, got in zip(self.segments, segments, strict=True):
            if want.startswith("{") and want.endswith("}"):
                params[want[1:-1]] = got
            elif want != got:
                return None
        return params


class Router:
    """Routes such as ``GET /api/items/{id}``, where ``{id}`` stands for one segment of the
    path, and prefixes that serve every request under them that no route serves."""

    def __init__(self) -> None:
        self._routes: list[_Route] = []
        self._prefixes: list[tuple[str, Handler]] = []

    def add(self, pattern: str, handler: Handler) -> None:
        """Adds a route: ``pattern`` is a method, a space and a path."""
        method, _, path = pattern.partition(" ")
        self._routes.append(_Route(method.upper(), tuple(_split(path)), handler))

    def add_prefix(self, prefix: str, handler: Handler) -> None:
        """Serves with ``handler`` the requests under ``prefix`` that no route serves; the
        longest prefix wins."""
        self._prefixes.append((prefix, handler))
        self._prefixes.sort(key=lambda p: len(p[0]), reverse=True)

    def resolve(self, req: Request) -> Handler | None:
        """Returns the handler of a request, setting its path parameters; None if there is
        none."""
        segments = _split(req.path)
        method = "GET" if req.method == "HEAD" else req.method
        for route in self._routes:
            if (params := route.match(method, segments)) is not None:
                req.params = params
                return route.handler
        for prefix, handler in self._prefixes:
            if req.path.startswith(prefix):
                return handler
        return None


def _split(path: str) -> list[str]:
    return [s for s in path.split("/") if s]

"""Putting the service together: the WSGI application and an HTTP server for it."""

import logging
import socketserver
from collections.abc import Callable
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server as _wsgi_server

from scrum.api import Server
from scrum.auth import DEFAULT_TTL, Sessions
from scrum.clock import Clock, SystemClock
from scrum.service import Service
from scrum.store import MemoryStore, Store


def make_app(
    store: Store | None = None,
    clock: Clock | None = None,
    *,
    service: Service | None = None,
    sessions: Sessions | None = None,
    logger: logging.Logger | None = None,
    on_change: Callable[[], None] | None = None,
) -> Server:
    """Returns the WSGI application of a service.

    Without a ``service``, it makes one of ``store`` (a new memory store if None) and
    ``clock`` (the system's if None); without ``sessions``, new ones on the same clock.
    """
    clock = clock or SystemClock()
    if service is None:
        service = Service(store if store is not None else MemoryStore(), clock)
    if sessions is None:
        sessions = Sessions(clock, DEFAULT_TTL)
    return Server(service, sessions, logger=logger, on_change=on_change)


class ThreadingWSGIServer(socketserver.ThreadingMixIn, WSGIServer):
    """A WSGI server that serves each request in a thread of its own."""

    daemon_threads = True


class _QuietHandler(WSGIRequestHandler):
    """Leaves the logging of requests to the application."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def make_server(host: str, port: int, app: Server) -> ThreadingWSGIServer:
    """Returns an HTTP server of ``app`` listening on ``host`` and ``port`` (0 for a free
    one); call its serve_forever to serve."""
    return _wsgi_server(host, port, app, server_class=ThreadingWSGIServer, handler_class=_QuietHandler)


def parse_addr(addr: str) -> tuple[str, int]:
    """Reads an address such as ":8080" or "127.0.0.1:8080"."""
    host, sep, port = addr.rpartition(":")
    if not sep or not port.isdigit():
        raise ValueError(f"invalid address {addr!r}, want HOST:PORT")
    return host, int(port)

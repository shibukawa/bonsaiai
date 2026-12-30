"""What wraps every request: recovery from errors, logging, the change hook."""

import logging
import time
import traceback
from collections.abc import Callable
from http import HTTPStatus

from scrum.api.errors import internal_error_bytes
from scrum.api.http import Handler, Request, Response


def recover_panics(log: logging.Logger, next_: Handler) -> Handler:
    """Turns an exception that escapes a handler into a 500 response, and logs it."""

    def handle(req: Request) -> Response:
        try:
            return next_(req)
        except Exception as err:
            log.error(
                "panic method=%s path=%s panic=%r\n%s", req.method, req.path, err, traceback.format_exc()
            )
            return Response(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                internal_error_bytes(),
                [("Content-Type", "application/json; charset=utf-8")],
            )

    return handle


def log_requests(log: logging.Logger, next_: Handler) -> Handler:
    """Logs each request with its status and how long it took."""

    def handle(req: Request) -> Response:
        began = time.perf_counter()
        resp = next_(req)
        took = (time.perf_counter() - began) * 1000
        log.info("request method=%s path=%s status=%d duration=%.3fms", req.method, req.path, resp.status, took)
        return resp

    return handle


def notify_changes(on_change: Callable[[], None] | None, next_: Handler) -> Handler:
    """Calls ``on_change`` after each API request that succeeded and may have changed
    something: any method but GET and HEAD, under /api/, but logging in."""
    if on_change is None:
        return next_

    def handle(req: Request) -> Response:
        resp = next_(req)
        if (
            req.method not in ("GET", "HEAD")
            and req.path.startswith("/api/")
            and req.path != "/api/login"
            and resp.status < 400
        ):
            on_change()
        return resp

    return handle

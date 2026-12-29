"""The middleware, routing, the page and the error responses."""

import logging
import unittest

from scrum.api import Request, Response, describe
from scrum.api.errors import (
    CODE_BAD_REQUEST,
    CODE_CONFLICT,
    CODE_FORBIDDEN,
    CODE_INTERNAL,
    CODE_INVALID,
    CODE_NOT_FOUND,
    CODE_UNAUTHORIZED,
    HTTPError,
    bad_request,
    unauthorized,
)
from scrum.api.middleware import log_requests, notify_changes, recover_panics
from scrum.auth import Action, require
from scrum.model import Role, User, invalid
from scrum.service import ConflictError, UnknownUserError
from scrum.store import DuplicateError, NotFoundError
from tests.support import VIEWER, ApiTestCase


class MiddlewareTest(unittest.TestCase):
    def test_recover_panics(self) -> None:
        def boom(req: Request) -> Response:
            raise RuntimeError("boom")

        log = logging.getLogger("tests.middleware")
        with self.assertLogs(log, logging.ERROR) as logs:
            resp = recover_panics(log, boom)(Request("GET", "/api/me"))
        self.assertEqual(resp.status, 500)
        self.assertIn(b'"internal"', resp.body)
        self.assertIn("boom", "\n".join(logs.output))

    def test_log_requests(self) -> None:
        log = logging.getLogger("tests.middleware")
        with self.assertLogs(log, logging.INFO) as logs:
            log_requests(log, lambda req: Response(418))(Request("GET", "/api/tea"))
        line = "\n".join(logs.output)
        self.assertIn("status=418", line)
        self.assertIn("path=/api/tea", line)

    def test_notify_changes(self) -> None:
        calls: list[str] = []

        def changed() -> None:
            calls.append("x")

        cases = [
            ("POST", "/api/products", 201, 1),
            ("GET", "/api/products", 200, 0),
            ("POST", "/api/login", 200, 0),
            ("PATCH", "/api/items/1", 409, 0),
            ("DELETE", "/api/items/1", 204, 1),
        ]
        for method, path, status, want in cases:
            with self.subTest(method=method, path=path):
                calls.clear()
                notify_changes(changed, lambda req, s=status: Response(s))(Request(method, path))
                self.assertEqual(len(calls), want)


class DescribeTest(unittest.TestCase):
    def test_describe(self) -> None:
        cases = [
            (bad_request("x"), 400, CODE_BAD_REQUEST),
            (unauthorized(), 401, CODE_UNAUTHORIZED),
            (UnknownUserError(), 401, CODE_UNAUTHORIZED),
            (NotFoundError("item", 1), 404, CODE_NOT_FOUND),
            (DuplicateError("user"), 409, CODE_CONFLICT),
            (ConflictError("no"), 409, CODE_CONFLICT),
            (invalid("title", "is required"), 422, CODE_INVALID),
            (HTTPError(418, "teapot", "short and stout"), 418, "teapot"),
            (OSError("disk full"), 500, CODE_INTERNAL),
        ]
        for err, status, code in cases:
            with self.subTest(err=err):
                got_status, body = describe(err)
                self.assertEqual((got_status, body["error"]["code"]), (status, code))
        try:
            require(User(name="V", email="v@example.com", role=Role.VIEWER), Action.MANAGE_ITEMS)
        except Exception as err:
            self.assertEqual(describe(err)[0], 403)
            self.assertEqual(describe(err)[1]["error"]["code"], CODE_FORBIDDEN)
        else:
            self.fail("a viewer may change items")
        self.assertEqual(describe(OSError("disk full"))[1]["error"]["message"], "internal error")
        self.assertEqual(describe(invalid("title", "is required"))[1]["error"]["field"], "title")
        self.assertNotIn("field", describe(ConflictError("no"))[1]["error"])


class RoutingTest(ApiTestCase):
    def test_unknown_route(self) -> None:
        self.assertError(self.ts.as_(VIEWER, "GET", "/api/nothing"), 404, CODE_NOT_FOUND)
        self.assertError(self.ts.as_(VIEWER, "PUT", "/api/products"), 404, CODE_NOT_FOUND)
        self.assertError(self.ts.do("", "GET", "/api/nothing"), 404, CODE_NOT_FOUND)

    def test_json_content_type(self) -> None:
        resp = self.ts.as_(VIEWER, "GET", "/api/me")
        self.assertTrue(resp.header("Content-Type").startswith("application/json"))
        self.assertTrue(resp.text.endswith("}\n"))

    def test_page(self) -> None:
        for path, want in {"/": "<title>", "/app.js": "function", "/style.css": "body"}.items():
            with self.subTest(path=path):
                resp = self.ts.do("", "GET", path)
                self.assertStatus(resp, 200)
                self.assertIn(want, resp.text)

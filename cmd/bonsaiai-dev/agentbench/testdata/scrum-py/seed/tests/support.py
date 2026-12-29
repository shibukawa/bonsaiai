"""What the tests share: a server with a team of four, each logged in, driven through its
WSGI interface (TestServer, ApiTestCase), and a service with a team and a product (ServiceTestCase)."""

from datetime import UTC, datetime, timedelta
import io
import json
from typing import Any
import unittest
from wsgiref.util import setup_testing_defaults

from scrum.api import Server
from scrum.auth import ForbiddenError, Sessions
from scrum.clock import FakeClock
from scrum.model import Item, Role, Sprint, ValidationError
from scrum.service import ConflictError, ItemInput, ProductInput, Service, SprintInput, UserInput
from scrum.store import MemoryStore


START = datetime(2025, 3, 3, 9, 0, tzinfo=UTC)


"""The time the clock of a TestServer starts at."""


SESSION_TTL = timedelta(days=365)


"""Outlasts the weeks some tests let pass between requests."""


DAY = timedelta(days=1)


OWNER = Role.PRODUCT_OWNER


MASTER = Role.SCRUM_MASTER


DEV = Role.DEVELOPER


VIEWER = Role.VIEWER


class TestResponse:
    """A response as a test reads it."""

    def __init__(self, status: str, headers: list[tuple[str, str]], body: bytes) -> None:
        self.status = int(status.split()[0])
        self.headers = headers
        self.body = body

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except ValueError:
            raise AssertionError(f"not JSON: {self.body!r}") from None

    def header(self, name: str) -> str:
        return next((v for k, v in self.headers if k.lower() == name.lower()), "")

    def __repr__(self) -> str:
        return f"<{self.status} {self.body[:300]!r}>"


def call(app: Server, method: str, path: str, body: Any = None, token: str = "") -> TestResponse:
    """Sends a request to a WSGI application. ``body`` is None for none; a str or bytes is
    sent as it is, anything else as JSON."""
    path, _, query = path.partition("?")
    if body is None:
        data = b""
    elif isinstance(body, bytes):
        data = body
    elif isinstance(body, str):
        data = body.encode()
    else:
        data = json.dumps(body).encode()
    environ: dict[str, Any] = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "CONTENT_LENGTH": str(len(data)),
        "CONTENT_TYPE": "application/json",
        "wsgi.input": io.BytesIO(data),
    }
    if token:
        environ["HTTP_AUTHORIZATION"] = "Bearer " + token
    setup_testing_defaults(environ)
    started: list[Any] = []

    def start_response(status: str, headers: list[tuple[str, str]]) -> None:
        started.extend([status, headers])

    chunks = app(environ, start_response)
    return TestResponse(started[0], started[1], b"".join(chunks))


def want_status(resp: TestResponse, status: int) -> None:
    """Fails unless the response has the status."""
    if resp.status != status:
        raise AssertionError(f"status {resp.status}, want {status}; body {resp.text}")


def want_error(resp: TestResponse, status: int, code: str) -> dict[str, Any]:
    """Fails unless the response is an error with the status and code; returns its detail."""
    want_status(resp, status)
    detail = resp.json().get("error") or {}
    if detail.get("code") != code or not detail.get("message"):
        raise AssertionError(f"error {detail}, want code {code!r} and a message")
    return detail


class TestServer:
    """A server with a team of four (a product owner, a scrum master, a developer and a
    viewer), each logged in, on a clock that stands still."""

    def __init__(self) -> None:
        self.clock = FakeClock(START)
        self.svc = Service(MemoryStore(), self.clock)
        owner, _ = self.svc.ensure_owner("Olivia Owner", "olivia@example.com")
        self.users = {OWNER: owner}
        for data in (
            UserInput("Sam Master", "sam@example.com", MASTER),
            UserInput("Dana Dev", "dana@example.com", DEV),
            UserInput("Vic Viewer", "vic@example.com", VIEWER),
        ):
            self.users[Role(data.role)] = self.svc.create_user(owner, data)
        self.changes = 0
        self.app = Server(self.svc, Sessions(self.clock, SESSION_TTL), on_change=self._changed)
        self.tokens: dict[Role, str] = {}
        for role, user in self.users.items():
            resp = self.do("", "POST", "/api/login", {"email": user.email})
            want_status(resp, 200)
            self.tokens[role] = resp.json()["token"]
        self.changes = 0

    def _changed(self) -> None:
        self.changes += 1

    def do(self, token: str, method: str, path: str, body: Any = None) -> TestResponse:
        """Sends a request with a token ("" for none)."""
        return call(self.app, method, path, body, token)

    def as_(self, role: Role, method: str, path: str, body: Any = None) -> TestResponse:
        """Sends a request as the user with the role."""
        return self.do(self.tokens[role], method, path, body)

    def product(self, name: str) -> dict[str, Any]:
        """Creates a product and returns it."""
        resp = self.as_(OWNER, "POST", "/api/products", {"name": name})
        want_status(resp, 201)
        return resp.json()

    def item(self, product_id: int, **fields: Any) -> dict[str, Any]:
        """Creates an item in a product and returns it."""
        resp = self.as_(OWNER, "POST", f"/api/products/{product_id}/items", fields)
        want_status(resp, 201)
        return resp.json()

    def ready_item(self, product_id: int, title: str, points: int) -> dict[str, Any]:
        """Creates an estimated story and makes it ready."""
        it = self.item(product_id, title=title, points=points)
        return self.set_status(it["id"], "ready")

    def set_status(self, item_id: int, status: str) -> dict[str, Any]:
        """Changes an item's status as a developer."""
        resp = self.as_(DEV, "POST", f"/api/items/{item_id}/status", {"status": status})
        want_status(resp, 200)
        return resp.json()

    def sprint(self, product_id: int, name: str, capacity: int) -> dict[str, Any]:
        """Creates a sprint of ten days from today."""
        today = self.clock.now().date()
        resp = self.as_(
            MASTER,
            "POST",
            f"/api/products/{product_id}/sprints",
            {
                "name": name,
                "start": today.isoformat(),
                "end": (today + 9 * DAY).isoformat(),
                "capacity": capacity,
            },
        )
        want_status(resp, 201)
        return resp.json()

    def plan(self, sprint_id: int, item_id: int) -> None:
        """Puts an item into a sprint."""
        want_status(self.as_(MASTER, "POST", f"/api/sprints/{sprint_id}/items", {"item_id": item_id}), 200)

    def sprint_action(self, sprint_id: int, action: str) -> dict[str, Any]:
        """Starts or closes a sprint."""
        resp = self.as_(MASTER, "POST", f"/api/sprints/{sprint_id}/{action}")
        want_status(resp, 200)
        return resp.json()

    def backlog(self, product_id: int) -> list[int]:
        """Returns the IDs of a product's backlog, in the order listed."""
        resp = self.as_(VIEWER, "GET", f"/api/products/{product_id}/items")
        want_status(resp, 200)
        return [it["id"] for it in resp.json()["items"]]


class ApiTestCase(unittest.TestCase):
    """A test case with a fresh TestServer, ``self.ts``, for each test."""

    def setUp(self) -> None:
        self.ts = TestServer()

    def assertStatus(self, resp: TestResponse, status: int) -> None:
        want_status(resp, status)

    def assertError(self, resp: TestResponse, status: int, code: str) -> dict[str, Any]:
        return want_error(resp, status, code)


class ServiceTestCase(unittest.TestCase):
    """A service with a product owner, a scrum master, a developer and a viewer, and a
    product, "Shop"."""

    def setUp(self) -> None:
        self.clock = FakeClock(START)
        self.store = MemoryStore()
        self.svc = Service(self.store, self.clock)
        self.owner, _ = self.svc.ensure_owner("Olivia Owner", "olivia@example.com")
        self.master = self.svc.create_user(self.owner, UserInput("Sam Master", "sam@example.com", Role.SCRUM_MASTER))
        self.dev = self.svc.create_user(self.owner, UserInput("Dana Dev", "dana@example.com", Role.DEVELOPER))
        self.viewer = self.svc.create_user(self.owner, UserInput("Vic Viewer", "vic@example.com", Role.VIEWER))
        self.product = self.svc.create_product(self.owner, ProductInput("Shop"))

    def item(self, title: str, points: int = 0, **fields: object) -> Item:
        """Creates an item of the product."""
        return self.svc.create_item(self.owner, self.product.id, ItemInput(title=title, points=points, **fields))

    def ready(self, title: str, points: int) -> Item:
        """Creates an estimated story and makes it ready."""
        return self.status(self.item(title, points), "ready")

    def status(self, it: Item, status: str) -> Item:
        """Changes an item's status as the developer."""
        return self.svc.change_status(self.dev, it.id, status)

    def sprint(self, name: str = "S1", capacity: int = 20, days: int = 10) -> Sprint:
        """Creates a sprint that starts today."""
        today = self.clock.now().date()
        data = SprintInput(name=name, start=today, end=today + timedelta(days=days - 1), capacity=capacity)
        return self.svc.create_sprint(self.master, self.product.id, data)

    def started(self, *items: Item, capacity: int = 20) -> Sprint:
        """Creates a sprint, plans the items into it and starts it."""
        sp = self.sprint(capacity=capacity)
        for it in items:
            self.svc.add_to_sprint(self.master, sp.id, it.id)
        return self.svc.start_sprint(self.master, sp.id)

    def get(self, item_id: int) -> Item:
        return self.store.item(item_id)

    def order(self) -> list[int]:
        """Returns the IDs of the product's backlog, in rank order."""
        return [it.id for it in self.svc.list_items(self.viewer, self.product.id).items]

    def assertInvalid(self, field: str) -> "_FieldCheck":
        """Asserts that the block raises a ValidationError of the field."""
        return _FieldCheck(self, field)

    def assertConflict(self) -> "unittest.case._AssertRaisesContext[ConflictError]":
        return self.assertRaises(ConflictError)

    def assertForbidden(self) -> "unittest.case._AssertRaisesContext[ForbiddenError]":
        return self.assertRaises(ForbiddenError)


class _FieldCheck:
    """A context manager that expects a ValidationError of a field."""

    def __init__(self, case: unittest.TestCase, field: str) -> None:
        self.case = case
        self.field = field

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: type | None, err: BaseException | None, tb: object) -> bool:
        if err is None:
            self.case.fail(f"no ValidationError of {self.field}")
        if not isinstance(err, ValidationError):
            return False
        self.case.assertEqual(err.field, self.field, str(err))
        return True

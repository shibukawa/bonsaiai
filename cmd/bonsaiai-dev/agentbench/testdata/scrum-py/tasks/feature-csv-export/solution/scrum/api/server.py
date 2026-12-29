"""The server: routing, authentication and the middleware, as a WSGI application."""

import logging
from collections.abc import Callable, Iterable
from http import HTTPStatus
from typing import Any

from scrum.api import items, products, sprints, tasks, users
from scrum.api.errors import describe, no_route, unauthorized
from scrum.api.http import Handler, Request, Response, json_response
from scrum.api.middleware import log_requests, notify_changes, recover_panics
from scrum.api.router import Router
from scrum.api.static import serve_page
from scrum.auth import Sessions, bearer_token
from scrum.model import User
from scrum.service import Service

PublicHandler = Callable[["Server", Request], Response]
"""A handler that needs no login."""

UserHandler = Callable[["Server", Request, User], Response]
"""A handler of an authenticated request: the user is who it comes from."""


def _no_route(srv: "Server", req: Request) -> Response:
    raise no_route()


class Server:
    """Serves the API and the page."""

    def __init__(
        self,
        service: Service,
        sessions: Sessions,
        logger: logging.Logger | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        """``on_change``, if not None, is called after each API request that may have changed
        something (any method but GET and HEAD) and succeeded."""
        self.svc = service
        self.sessions = sessions
        self.log = logger or logging.getLogger("scrum.api")
        self.on_change = on_change
        self.router = Router()
        self._routes()
        self.router.add_prefix("/", serve_page)
        self.handler: Handler = recover_panics(self.log, log_requests(self.log, notify_changes(on_change, self._route)))

    def _routes(self) -> None:
        """Registers the API's handlers."""
        add, authed = self.router.add, self.authed
        add("POST /api/login", self.public(users.login))
        add("GET /api/me", authed(users.me))

        add("GET /api/users", authed(users.list_users))
        add("POST /api/users", authed(users.create_user))

        add("GET /api/products", authed(products.list_products))
        add("POST /api/products", authed(products.create_product))
        add("GET /api/products/{id}", authed(products.get_product))
        add("PATCH /api/products/{id}", authed(products.update_product))
        add("DELETE /api/products/{id}", authed(products.delete_product))

        add("GET /api/products/{id}/items", authed(items.list_items))
        add("GET /api/products/{id}/items.csv", authed(items.export_items))
        add("POST /api/products/{id}/items", authed(items.create_item))
        add("GET /api/items/{id}", authed(items.get_item))
        add("PATCH /api/items/{id}", authed(items.update_item))
        add("DELETE /api/items/{id}", authed(items.delete_item))
        add("POST /api/items/{id}/move", authed(items.move_item))
        add("POST /api/items/{id}/status", authed(items.change_status))

        add("GET /api/items/{id}/tasks", authed(tasks.list_tasks))
        add("POST /api/items/{id}/tasks", authed(tasks.create_task))
        add("PATCH /api/tasks/{id}", authed(tasks.update_task))
        add("DELETE /api/tasks/{id}", authed(tasks.delete_task))

        add("GET /api/items/{id}/comments", authed(tasks.list_comments))
        add("POST /api/items/{id}/comments", authed(tasks.create_comment))

        add("GET /api/products/{id}/sprints", authed(sprints.list_sprints))
        add("POST /api/products/{id}/sprints", authed(sprints.create_sprint))
        add("GET /api/sprints/{id}", authed(sprints.get_sprint))
        add("PATCH /api/sprints/{id}", authed(sprints.update_sprint))
        add("POST /api/sprints/{id}/items", authed(sprints.add_sprint_item))
        add("DELETE /api/sprints/{id}/items/{item}", authed(sprints.remove_sprint_item))
        add("POST /api/sprints/{id}/start", authed(sprints.start_sprint))
        add("POST /api/sprints/{id}/close", authed(sprints.close_sprint))

        add("GET /api/sprints/{id}/burndown", authed(sprints.burndown))
        add("GET /api/sprints/{id}/summary", authed(sprints.summary))
        add("GET /api/products/{id}/velocity", authed(sprints.velocity))

        self.router.add_prefix("/api/", self.public(_no_route))

    def handle(self, req: Request) -> Response:
        """Serves a request."""
        return self.handler(req)

    def __call__(self, environ: dict[str, Any], start_response: Callable[..., Any]) -> Iterable[bytes]:
        """Serves a request as a WSGI application."""
        resp = self.handle(Request.from_environ(environ))
        headers = [*resp.headers, ("Content-Length", str(len(resp.body)))]
        start_response(resp.status_line, headers)
        return [resp.body]

    def _route(self, req: Request) -> Response:
        handler = self.router.resolve(req)
        if handler is None:  # the router has a prefix for "/": this does not happen
            return json_response(HTTPStatus.NOT_FOUND, {"error": {"code": "not_found", "message": "not found"}})
        return handler(req)

    def public(self, h: PublicHandler) -> Handler:
        """Serves a handler that needs no login."""

        def handle(req: Request) -> Response:
            try:
                return h(self, req)
            except Exception as err:
                return self.error_response(req, err)

        return handle

    def authed(self, h: UserHandler) -> Handler:
        """Serves a handler to logged-in users alone: it finds the user of the request's
        token, answering 401 if there is none."""

        def handle(req: Request) -> Response:
            try:
                return h(self, req, self.authenticate(req))
            except Exception as err:
                return self.error_response(req, err)

        return handle

    def authenticate(self, req: Request) -> User:
        """Returns the user of a request's bearer token."""
        token = bearer_token(req.header("Authorization"))
        if not token:
            raise unauthorized()
        user_id = self.sessions.lookup(token)
        if user_id is None:
            raise unauthorized()
        try:
            return self.svc.user(user_id)
        except Exception:
            # The user is gone since the session began.
            self.sessions.revoke(token)
            raise unauthorized() from None

    def error_response(self, req: Request, err: Exception) -> Response:
        """Returns the response to an error, and logs it if it is not the client's."""
        status, body = describe(err)
        if status == HTTPStatus.INTERNAL_SERVER_ERROR:
            self.log.error("request failed method=%s path=%s err=%r", req.method, req.path, err, exc_info=err)
        return json_response(status, body)

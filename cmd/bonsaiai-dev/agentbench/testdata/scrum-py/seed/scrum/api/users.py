"""Logging in, and users."""

from typing import TYPE_CHECKING

from scrum.api.http import STR, Request, Response, created, decode, ok
from scrum.model import User, invalid
from scrum.service import UserInput

if TYPE_CHECKING:
    from scrum.api.server import Server


def login(srv: "Server", req: Request) -> Response:
    """POST /api/login {"email": ...}: starts a session for the user with the address."""
    body = decode(req, {"email": STR})
    email = body.get("email", "")
    if not email:
        raise invalid("email", "is required")
    user = srv.svc.login(email)
    token = srv.sessions.create(user.id)
    return ok({"token": token, "user": user.to_dict()})


def me(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/me: the user logged in."""
    return ok(actor.to_dict())


def list_users(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/users."""
    return ok({"users": [u.to_dict() for u in srv.svc.users(actor)]})


def create_user(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/users {"name", "email", "role"}."""
    body = decode(req, {"name": STR, "email": STR, "role": STR})
    data = UserInput(name=body.get("name", ""), email=body.get("email", ""), role=body.get("role", ""))
    return created(srv.svc.create_user(actor, data).to_dict())

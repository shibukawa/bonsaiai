"""The tasks of items, and the comments on them."""

from typing import TYPE_CHECKING

from scrum.api.http import BOOL, INT, STR, Request, Response, created, decode, no_content, ok, path_id
from scrum.model import User
from scrum.service import TaskInput, TaskPatch

if TYPE_CHECKING:
    from scrum.api.server import Server


def list_tasks(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/items/{id}/tasks."""
    return ok({"tasks": [t.to_dict() for t in srv.svc.tasks(actor, path_id(req))]})


def create_task(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/items/{id}/tasks."""
    item_id = path_id(req)
    body = decode(req, {"title": STR, "remaining": INT})
    data = TaskInput(title=body.get("title", ""), remaining=body.get("remaining", 0))
    return created(srv.svc.create_task(actor, item_id, data).to_dict())


def update_task(srv: "Server", req: Request, actor: User) -> Response:
    """PATCH /api/tasks/{id}."""
    id_ = path_id(req)
    body = decode(req, {"title": STR, "done": BOOL, "remaining": INT})
    patch = TaskPatch(title=body.get("title"), done=body.get("done"), remaining=body.get("remaining"))
    return ok(srv.svc.update_task(actor, id_, patch).to_dict())


def delete_task(srv: "Server", req: Request, actor: User) -> Response:
    """DELETE /api/tasks/{id}."""
    srv.svc.delete_task(actor, path_id(req))
    return no_content()


def list_comments(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/items/{id}/comments."""
    return ok({"comments": [c.to_dict() for c in srv.svc.comments(actor, path_id(req))]})


def create_comment(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/items/{id}/comments {"body": "..."}."""
    item_id = path_id(req)
    body = decode(req, {"body": STR})
    return created(srv.svc.add_comment(actor, item_id, body.get("body", "")).to_dict())

"""Sprints, their planning and their reports: burndown, summary and velocity."""

from typing import TYPE_CHECKING

from scrum.api.http import (
    INT,
    STR,
    Request,
    Response,
    created,
    date_field,
    decode,
    no_content,
    ok,
    path_id,
    query_int,
)
from scrum.model import Sprint, User, invalid
from scrum.report import committed_points
from scrum.service import SprintInput, SprintPatch

if TYPE_CHECKING:
    from scrum.api.server import Server

SPRINT_FIELDS = {"name": STR, "goal": STR, "start": STR, "end": STR, "capacity": INT}


def list_sprints(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/products/{id}/sprints."""
    return ok({"sprints": [s.to_dict() for s in srv.svc.sprints(actor, path_id(req))]})


def create_sprint(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/products/{id}/sprints."""
    product_id = path_id(req)
    body = decode(req, SPRINT_FIELDS)
    data = SprintInput(
        name=body.get("name", ""),
        goal=body.get("goal", ""),
        start=date_field("start", body.get("start", "")),
        end=date_field("end", body.get("end", "")),
        capacity=body.get("capacity", 0),
    )
    return created(srv.svc.create_sprint(actor, product_id, data).to_dict())


def get_sprint(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/sprints/{id}: the sprint and its items."""
    return sprint_view(srv, actor, srv.svc.sprint(actor, path_id(req)))


def sprint_view(srv: "Server", actor: User, sp: Sprint) -> Response:
    """Returns a sprint with the points planned into it and its items."""
    items = srv.svc.sprint_items(actor, sp.id)
    return ok(
        {
            **sp.to_dict(),
            "committed": committed_points(items, sp.id),
            "items": [it.to_dict() for it in items],
        }
    )


def update_sprint(srv: "Server", req: Request, actor: User) -> Response:
    """PATCH /api/sprints/{id}."""
    id_ = path_id(req)
    body = decode(req, SPRINT_FIELDS)
    patch = SprintPatch(name=body.get("name"), goal=body.get("goal"), capacity=body.get("capacity"))
    for name in ("start", "end"):
        if name in body:
            if (day := date_field(name, body[name])) is None:
                raise invalid(name, "is required")
            setattr(patch, name, day)
    return sprint_view(srv, actor, srv.svc.update_sprint(actor, id_, patch))


def add_sprint_item(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/sprints/{id}/items {"item_id": N}."""
    id_ = path_id(req)
    body = decode(req, {"item_id": INT})
    if (item_id := body.get("item_id", 0)) <= 0:
        raise invalid("item_id", "is required")
    return ok(srv.svc.add_to_sprint(actor, id_, item_id).to_dict())


def remove_sprint_item(srv: "Server", req: Request, actor: User) -> Response:
    """DELETE /api/sprints/{id}/items/{item}."""
    srv.svc.remove_from_sprint(actor, path_id(req), path_id(req, "item"))
    return no_content()


def start_sprint(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/sprints/{id}/start."""
    return sprint_view(srv, actor, srv.svc.start_sprint(actor, path_id(req)))


def close_sprint(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/sprints/{id}/close."""
    return sprint_view(srv, actor, srv.svc.close_sprint(actor, path_id(req)))


def burndown(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/sprints/{id}/burndown."""
    return ok(srv.svc.burndown(actor, path_id(req)).to_dict())


def summary(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/sprints/{id}/summary."""
    return ok(srv.svc.summary(actor, path_id(req)).to_dict())


def velocity(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/products/{id}/velocity?sprints=N."""
    id_ = path_id(req)
    return ok(srv.svc.velocity(actor, id_, query_int(req, "sprints")).to_dict())

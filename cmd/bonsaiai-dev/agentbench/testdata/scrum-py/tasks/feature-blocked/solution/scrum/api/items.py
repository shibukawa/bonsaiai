"""Backlog items."""

from typing import TYPE_CHECKING

from scrum.api.http import (
    BOOL,
    INT,
    STR,
    STR_LIST,
    Request,
    Response,
    created,
    decode,
    no_content,
    ok,
    path_id,
    query_int,
)
from scrum.model import User, invalid
from scrum.service import ItemInput, ItemPatch, ItemQuery

if TYPE_CHECKING:
    from scrum.api.server import Server

ITEM_FIELDS = {
    "title": STR,
    "description": STR,
    "kind": STR,
    "points": INT,
    "labels": STR_LIST,
    "assignee_id": INT,
}

PATCH_FIELDS = {**ITEM_FIELDS, "blocked": BOOL, "blocked_reason": STR}


def list_items(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/products/{id}/items?status=&label=&q=&limit=&offset=."""
    product_id = path_id(req)
    page = srv.svc.list_items(actor, product_id, item_query(req))
    return ok(
        {
            "items": [it.to_dict() for it in page.items],
            "total": page.total,
            "limit": page.limit,
            "offset": page.offset,
        }
    )


def item_query(req: Request) -> ItemQuery:
    """Reads the query parameters of a list of items."""
    query = ItemQuery(
        status=req.arg("status"),
        label=req.arg("label"),
        q=req.arg("q"),
        limit=query_int(req, "limit"),
        offset=query_int(req, "offset"),
    )
    match blocked := req.arg("blocked"):
        case "":
            pass
        case "true" | "false":
            query.blocked = blocked == "true"
        case _:
            raise invalid("blocked", f"must be true or false, not {blocked!r}")
    return query


def create_item(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/products/{id}/items."""
    product_id = path_id(req)
    body = decode(req, ITEM_FIELDS)
    data = ItemInput(
        title=body.get("title", ""),
        description=body.get("description", ""),
        kind=body.get("kind", ""),
        points=body.get("points", 0),
        labels=body.get("labels", []),
        assignee_id=body.get("assignee_id", 0),
    )
    return created(srv.svc.create_item(actor, product_id, data).to_dict())


def get_item(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/items/{id}."""
    return ok(srv.svc.item(actor, path_id(req)).to_dict())


def update_item(srv: "Server", req: Request, actor: User) -> Response:
    """PATCH /api/items/{id}."""
    id_ = path_id(req)
    body = decode(req, PATCH_FIELDS)
    patch = ItemPatch(
        title=body.get("title"),
        description=body.get("description"),
        kind=body.get("kind"),
        points=body.get("points"),
        labels=body.get("labels"),
        assignee_id=body.get("assignee_id"),
        blocked=body.get("blocked"),
        blocked_reason=body.get("blocked_reason"),
    )
    return ok(srv.svc.update_item(actor, id_, patch).to_dict())


def delete_item(srv: "Server", req: Request, actor: User) -> Response:
    """DELETE /api/items/{id}: the item is removed from its backlog."""
    srv.svc.delete_item(actor, path_id(req))
    return no_content()


def move_item(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/items/{id}/move {"rank": N}."""
    id_ = path_id(req)
    body = decode(req, {"rank": INT})
    return ok(srv.svc.move_item(actor, id_, body.get("rank", 0)).to_dict())


def change_status(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/items/{id}/status {"status": "..."}."""
    id_ = path_id(req)
    body = decode(req, {"status": STR})
    if not (status := body.get("status", "")):
        raise invalid("status", "is required")
    return ok(srv.svc.change_status(actor, id_, status).to_dict())

"""Products."""

from typing import TYPE_CHECKING

from scrum.api.http import INT, STR, Request, Response, created, decode, no_content, ok, path_id
from scrum.model import User
from scrum.service import ProductInput, ProductPatch

if TYPE_CHECKING:
    from scrum.api.server import Server

PRODUCT_FIELDS = {"name": STR, "description": STR, "wip_limit": INT}


def list_products(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/products."""
    return ok({"products": [p.to_dict() for p in srv.svc.products(actor)]})


def create_product(srv: "Server", req: Request, actor: User) -> Response:
    """POST /api/products."""
    body = decode(req, PRODUCT_FIELDS)
    data = ProductInput(
        name=body.get("name", ""), description=body.get("description", ""), wip_limit=body.get("wip_limit", 0)
    )
    return created(srv.svc.create_product(actor, data).to_dict())


def get_product(srv: "Server", req: Request, actor: User) -> Response:
    """GET /api/products/{id}."""
    return ok(srv.svc.product(actor, path_id(req)).to_dict())


def update_product(srv: "Server", req: Request, actor: User) -> Response:
    """PATCH /api/products/{id}."""
    id_ = path_id(req)
    body = decode(req, PRODUCT_FIELDS)
    patch = ProductPatch(name=body.get("name"), description=body.get("description"), wip_limit=body.get("wip_limit"))
    return ok(srv.svc.update_product(actor, id_, patch).to_dict())


def delete_product(srv: "Server", req: Request, actor: User) -> Response:
    """DELETE /api/products/{id}."""
    srv.svc.delete_product(actor, path_id(req))
    return no_content()

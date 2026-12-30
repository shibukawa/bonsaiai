"""Products."""

from scrum.auth import Action
from scrum.model import Product, User
from scrum.service.base import ConflictError, ServiceBase, allow
from scrum.service.inputs import ProductInput, ProductPatch


class ProductsMixin(ServiceBase):
    """The methods of a Service for products."""

    def products(self, actor: User) -> list[Product]:
        """Returns every product."""
        allow(actor, Action.READ)
        return self.store.products()

    def product(self, actor: User, id_: int) -> Product:
        """Returns the product with the ID."""
        allow(actor, Action.READ)
        return self.store.product(id_)

    def create_product(self, actor: User, data: ProductInput) -> Product:
        """Adds a product."""
        allow(actor, Action.MANAGE_PRODUCT)
        p = Product(
            name=data.name.strip(), description=data.description, wip_limit=data.wip_limit, created_at=self.now()
        )
        p.validate()
        with self._lock:
            return self.store.create_product(p)

    def update_product(self, actor: User, id_: int, patch: ProductPatch) -> Product:
        """Changes a product's name, description or WIP limit."""
        allow(actor, Action.MANAGE_PRODUCT)
        with self._lock:
            p = self.store.product(id_)
            if patch.name is not None:
                p.name = patch.name.strip()
            if patch.description is not None:
                p.description = patch.description
            if patch.wip_limit is not None:
                p.wip_limit = patch.wip_limit
            p.validate()
            self.store.update_product(p)
            return p

    def delete_product(self, actor: User, id_: int) -> None:
        """Deletes a product with its backlog and sprints. A product whose sprint is active
        cannot be deleted."""
        allow(actor, Action.MANAGE_PRODUCT)
        with self._lock:
            self.store.product(id_)
            if (sp := self._active_sprint(id_)) is not None:
                raise ConflictError(f"product {id_} has an active sprint, {sp.name!r}: close it first")
            self.store.delete_product(id_)

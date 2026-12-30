"""Backlog items: creating and changing them."""

from scrum.auth import Action
from scrum.model import Item, Kind, Role, Status, User, invalid, normalize_labels
from scrum.report import committed_points
from scrum.service.base import ConflictError, ServiceBase, allow
from scrum.service.inputs import ItemInput, ItemPatch
from scrum.store import NotFoundError


class ItemsMixin(ServiceBase):
    """The methods of a Service for creating and changing items."""

    def item(self, actor: User, id_: int) -> Item:
        """Returns the item with the ID."""
        allow(actor, Action.READ)
        return self.store.item(id_)

    def create_item(self, actor: User, product_id: int, data: ItemInput) -> Item:
        """Adds an item to the bottom of a product's backlog, in status new."""
        allow(actor, Action.MANAGE_ITEMS)
        with self._lock:
            self.store.product(product_id)
            now = self.now()
            it = Item(
                product_id=product_id,
                title=data.title.strip(),
                description=data.description,
                kind=data.kind or Kind.STORY,
                status=Status.NEW,
                points=data.points,
                assignee_id=data.assignee_id,
                labels=list(data.labels),
                created_at=now,
                updated_at=now,
            )
            self._check_item(it)
            it.rank = len(self._ranked(product_id)) + 1
            return self.store.create_item(it)

    def update_item(self, actor: User, id_: int, patch: ItemPatch) -> Item:
        """Changes an item's fields.

        A story that is past new must stay estimated, and the points of an item in a sprint
        must leave the sprint within its capacity.
        """
        allow(actor, Action.MANAGE_ITEMS)
        with self._lock:
            it = self.store.item(id_)
            if it.status == Status.REMOVED:
                raise ConflictError(f"item {id_} is removed")
            old_points = it.points
            apply_item_patch(it, patch)
            self._check_item(it)
            if it.kind == Kind.STORY and it.status != Status.NEW and not it.estimated:
                raise ConflictError(f"a story that is {it.status} must stay estimated")
            if it.points != old_points and it.sprint_id:
                self._check_capacity_change(it, it.points - old_points)
            it.updated_at = self.now()
            self.store.update_item(it)
            return it

    def delete_item(self, actor: User, id_: int) -> Item:
        """Removes an item from its backlog: it is kept, in status removed."""
        return self.change_status(actor, id_, Status.REMOVED)

    def _check_item(self, it: Item) -> None:
        """Validates an item a user wrote, normalizing its labels, and checks its assignee."""
        it.validate()
        it.labels = normalize_labels(it.labels)
        self._check_assignee(it.assignee_id)

    def _check_assignee(self, id_: int) -> None:
        """Checks that an item may be assigned to the user with the ID (0: nobody)."""
        if id_ == 0:
            return
        try:
            u = self.store.user(id_)
        except NotFoundError:
            raise invalid("assignee_id", f"no user has ID {id_}") from None
        if u.role == Role.VIEWER:
            raise invalid("assignee_id", f"{u.name} is a viewer and cannot be assigned work")

    def _check_capacity_change(self, it: Item, delta: int) -> None:
        """Checks that the sprint of an item stays within its capacity when the item's points
        grow by ``delta``."""
        sp = self.store.sprint(it.sprint_id)
        if not sp.open or delta <= 0:
            return
        committed = committed_points(self.store.items(it.product_id), sp.id) + delta
        if committed > sp.capacity:
            raise ConflictError(
                f"sprint {sp.name!r} would have {committed} points, over its capacity of {sp.capacity}"
            )


def apply_item_patch(it: Item, patch: ItemPatch) -> None:
    """Sets the fields of ``it`` that ``patch`` changes."""
    if patch.title is not None:
        it.title = patch.title.strip()
    if patch.description is not None:
        it.description = patch.description
    if patch.kind is not None:
        it.kind = patch.kind
    if patch.points is not None:
        it.points = patch.points
    if patch.labels is not None:
        it.labels = list(patch.labels)
    if patch.assignee_id is not None:
        it.assignee_id = patch.assignee_id
    if patch.blocked_reason is not None:
        it.blocked_reason = patch.blocked_reason.strip()
    if patch.blocked is not None:
        it.blocked = patch.blocked
    if not it.blocked:
        it.blocked_reason = ""

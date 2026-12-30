"""Sprints: creating, changing, starting and closing them."""

from scrum.auth import Action
from scrum.model import Change, Sprint, SprintState, Status, User
from scrum.report import committed_points
from scrum.service.base import ConflictError, ServiceBase, allow
from scrum.service.inputs import SprintInput, SprintPatch
from scrum.service.ranking import lift_to_top


class SprintsMixin(ServiceBase):
    """The methods of a Service for sprints."""

    def sprints(self, actor: User, product_id: int) -> list[Sprint]:
        """Returns the sprints of a product, by their start date."""
        allow(actor, Action.READ)
        self.store.product(product_id)
        return sorted(self.store.sprints(product_id), key=lambda s: (s.start, s.id))

    def sprint(self, actor: User, id_: int) -> Sprint:
        """Returns the sprint with the ID."""
        allow(actor, Action.READ)
        return self.store.sprint(id_)

    def create_sprint(self, actor: User, product_id: int, data: SprintInput) -> Sprint:
        """Adds a planned sprint to a product."""
        allow(actor, Action.MANAGE_SPRINTS)
        with self._lock:
            self.store.product(product_id)
            sp = Sprint(
                product_id=product_id,
                name=data.name.strip(),
                goal=data.goal,
                start=data.start,
                end=data.end,
                state=SprintState.PLANNED,
                capacity=data.capacity,
            )
            sp.validate()
            return self.store.create_sprint(sp)

    def update_sprint(self, actor: User, id_: int, patch: SprintPatch) -> Sprint:
        """Changes a sprint that is not closed. Its capacity may not drop below the points
        already planned into it."""
        allow(actor, Action.MANAGE_SPRINTS)
        with self._lock:
            sp = self.store.sprint(id_)
            if sp.state == SprintState.CLOSED:
                raise ConflictError(f"sprint {sp.name!r} is closed")
            if patch.name is not None:
                sp.name = patch.name.strip()
            if patch.goal is not None:
                sp.goal = patch.goal
            if patch.start is not None:
                sp.start = patch.start
            if patch.end is not None:
                sp.end = patch.end
            if patch.capacity is not None:
                sp.capacity = patch.capacity
            sp.validate()
            committed = committed_points(self.store.items(sp.product_id), sp.id)
            if committed > sp.capacity:
                raise ConflictError(
                    f"sprint {sp.name!r} already has {committed} points, more than a capacity of {sp.capacity}"
                )
            self.store.update_sprint(sp)
            return sp

    def start_sprint(self, actor: User, id_: int) -> Sprint:
        """Makes a planned sprint active. A product has one active sprint at a time."""
        allow(actor, Action.MANAGE_SPRINTS)
        with self._lock:
            sp = self.store.sprint(id_)
            if sp.state != SprintState.PLANNED:
                raise ConflictError(f"sprint {sp.name!r} is {sp.state}: only a planned sprint can start")
            if (active := self._active_sprint(sp.product_id)) is not None:
                raise ConflictError(f"sprint {active.name!r} of this product is already active")
            sp.state = SprintState.ACTIVE
            self.store.update_sprint(sp)
            return sp

    def close_sprint(self, actor: User, id_: int) -> Sprint:
        """Closes an active sprint. Its items that are not done go back to the backlog: out of
        the sprint, ready, and at the top of the ranking in the order they had."""
        allow(actor, Action.MANAGE_SPRINTS)
        with self._lock:
            sp = self.store.sprint(id_)
            if sp.state != SprintState.ACTIVE:
                raise ConflictError(f"sprint {sp.name!r} is {sp.state}: only an active sprint can close")

            items = self._ranked(sp.product_id)
            back: set[int] = set()
            carried: list[int] = []
            history: list[Change] = []
            now = self.now()
            for it in items:
                if it.sprint_id != sp.id or it.status == Status.DONE:
                    continue
                back.add(it.id)
                carried.append(it.id)
                if it.status != Status.READY:
                    history.append(self._set_status(it, Status.READY))
                it.sprint_id = 0
                it.updated_at = now
            if back:
                items = lift_to_top(items, lambda it: it.id in back)
                self.store.update_items(items)
                for change in history:
                    self.store.add_change(change)
            sp.state = SprintState.CLOSED
            sp.carried_over = carried
            self.store.update_sprint(sp)
            return sp

    def _active_sprint(self, product_id: int) -> Sprint | None:
        """Returns the active sprint of a product, if it has one."""
        return next((sp for sp in self.store.sprints(product_id) if sp.state == SprintState.ACTIVE), None)

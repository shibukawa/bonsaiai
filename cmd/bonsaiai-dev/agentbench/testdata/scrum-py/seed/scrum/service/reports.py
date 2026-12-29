"""The reports of products and sprints."""

from scrum.auth import Action
from scrum.model import User, invalid
from scrum.report import (
    DEFAULT_VELOCITY_WINDOW,
    Burndown,
    Summary,
    Velocity,
    compute_burndown,
    compute_velocity,
    summarize,
)
from scrum.service.base import ServiceBase, allow

MAX_VELOCITY_WINDOW = 20
"""The most sprints a velocity may be the mean of."""


class ReportsMixin(ServiceBase):
    """The methods of a Service for reports."""

    def velocity(self, actor: User, product_id: int, n: int = 0) -> Velocity:
        """Returns the velocity of a product over its last ``n`` closed sprints
        (DEFAULT_VELOCITY_WINDOW if ``n`` is 0)."""
        allow(actor, Action.READ)
        if n == 0:
            n = DEFAULT_VELOCITY_WINDOW
        if not 1 <= n <= MAX_VELOCITY_WINDOW:
            raise invalid("sprints", f"must be between 1 and {MAX_VELOCITY_WINDOW}")
        self.store.product(product_id)
        return compute_velocity(self.store.sprints(product_id), self.store.items(product_id), n)

    def burndown(self, actor: User, sprint_id: int) -> Burndown:
        """Returns the burndown of a sprint up to today."""
        allow(actor, Action.READ)
        sp = self.store.sprint(sprint_id)
        items = self._items_of(sp)
        history = {it.id: self.store.changes(it.id) for it in items}
        return compute_burndown(sp, items, history, self.today())

    def summary(self, actor: User, sprint_id: int) -> Summary:
        """Returns the summary of a sprint."""
        allow(actor, Action.READ)
        sp = self.store.sprint(sprint_id)
        items = self._items_of(sp)
        tasks = {it.id: self.store.tasks(it.id) for it in items}
        return summarize(sp, items, tasks)

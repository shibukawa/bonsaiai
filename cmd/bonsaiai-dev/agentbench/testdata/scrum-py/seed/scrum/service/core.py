"""The Service, made of its parts."""

from scrum.clock import Clock, SystemClock
from scrum.service.items import ItemsMixin
from scrum.service.planning import PlanningMixin
from scrum.service.products import ProductsMixin
from scrum.service.query import QueryMixin
from scrum.service.ranking import RankingMixin
from scrum.service.reports import ReportsMixin
from scrum.service.sprints import SprintsMixin
from scrum.service.status import StatusMixin
from scrum.service.tasks import CommentsMixin, TasksMixin
from scrum.service.users import UsersMixin
from scrum.store import Store


class Service(
    UsersMixin,
    ProductsMixin,
    ItemsMixin,
    QueryMixin,
    RankingMixin,
    StatusMixin,
    PlanningMixin,
    SprintsMixin,
    TasksMixin,
    CommentsMixin,
    ReportsMixin,
):
    """Applies the rules of the backlog to a store."""

    def __init__(self, store: Store, clock: Clock | None = None) -> None:
        """Returns a service that keeps its records in ``store`` and reads the time from
        ``clock`` (the system's clock if it is None)."""
        super().__init__(store, clock or SystemClock())

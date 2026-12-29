"""The summary of a sprint: where it stands, or how it ended."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from scrum.model import Item, Sprint, Status, Task, format_date
from scrum.report.common import committed_points, done_points, in_sprint


@dataclass
class SummaryItem:
    """An item as a sprint's summary shows it."""

    id: int
    title: str
    kind: str
    status: str
    points: int
    tasks_open: int = 0
    hours_left: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "kind": str(self.kind),
            "status": str(self.status),
            "points": self.points,
            "tasks_open": self.tasks_open,
            "hours_left": self.hours_left,
        }


@dataclass
class Summary:
    """Where a sprint stands, or how it ended."""

    sprint_id: int
    name: str
    goal: str
    state: str
    start: date | None
    end: date | None
    capacity: int
    committed: int
    completed: int
    items_total: int
    items_done: int = 0
    hours_left: int = 0
    percent: int = 0
    """The share of the committed points that is done, 0 to 100."""
    items: list[SummaryItem] = field(default_factory=list)
    """The sprint's items in backlog order."""
    carried_over: list[int] = field(default_factory=list)
    """The items that went back to the backlog when the sprint closed."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sprint_id": self.sprint_id,
            "name": self.name,
            "goal": self.goal,
            "state": str(self.state),
            "start": format_date(self.start),
            "end": format_date(self.end),
            "capacity": self.capacity,
            "committed": self.committed,
            "completed": self.completed,
            "items_total": self.items_total,
            "items_done": self.items_done,
            "hours_left": self.hours_left,
            "percent": self.percent,
            "items": [it.to_dict() for it in self.items],
            "carried_over": list(self.carried_over),
        }


def summarize(sprint: Sprint, items: Sequence[Item], tasks: Mapping[int, Sequence[Task]]) -> Summary:
    """Returns the summary of a sprint, given the items of its product and the tasks of those
    items (by item ID)."""
    planned = sorted(in_sprint(items, sprint.id), key=lambda it: (it.rank, it.id))
    s = Summary(
        sprint_id=sprint.id,
        name=sprint.name,
        goal=sprint.goal,
        state=sprint.state,
        start=sprint.start,
        end=sprint.end,
        capacity=sprint.capacity,
        committed=committed_points(items, sprint.id),
        completed=done_points(items, sprint.id),
        items_total=len(planned),
        carried_over=list(sprint.carried_over or []),
    )
    for it in planned:
        si = SummaryItem(id=it.id, title=it.title, kind=it.kind, status=it.status, points=it.points)
        for t in tasks.get(it.id, ()):
            if not t.done:
                si.tasks_open += 1
                si.hours_left += t.remaining
        if it.status == Status.DONE:
            s.items_done += 1
        s.hours_left += si.hours_left
        s.items.append(si)
    if s.committed > 0:
        s.percent = s.completed * 100 // s.committed
    return s

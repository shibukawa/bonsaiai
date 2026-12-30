"""The burndown of a sprint: the work left in it, day by day."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from scrum.model import Change, Item, Sprint, Status, day_end, format_date
from scrum.report.common import committed_points, in_sprint, round2


@dataclass
class BurndownDay:
    """One day of a burndown chart."""

    date: date
    remaining: int | None
    """The points not done at the end of the day; None for a day still to come."""
    ideal: float
    """Where the line would be if the work went down evenly to 0 on the last day."""

    def to_dict(self) -> dict[str, Any]:
        return {"date": format_date(self.date), "remaining": self.remaining, "ideal": self.ideal}


@dataclass
class Burndown:
    """The work left in a sprint, day by day."""

    sprint_id: int
    total: int
    days: list[BurndownDay]

    def to_dict(self) -> dict[str, Any]:
        return {"sprint_id": self.sprint_id, "total": self.total, "days": [d.to_dict() for d in self.days]}


def compute_burndown(
    sprint: Sprint, items: Sequence[Item], history: Mapping[int, Sequence[Change]], today: date
) -> Burndown:
    """Returns the burndown of a sprint: for each of its days, the points of its items not yet
    done at the end of that day.

    Whether an item was done is read from its history of status changes (by item ID). Days
    after today have no remaining points.
    """
    planned = in_sprint(items, sprint.id)
    total = committed_points(items, sprint.id)
    days = list(sprint.days())
    out = Burndown(sprint_id=sprint.id, total=total, days=[])
    for i, day in enumerate(days):
        remaining = None
        if day <= today:
            end = day_end(day)
            remaining = sum(it.points for it in planned if not done_by(history.get(it.id, ()), end))
        out.days.append(BurndownDay(date=day, remaining=remaining, ideal=ideal(total, i, len(days))))
    return out


def done_by(changes: Sequence[Change], t: datetime) -> bool:
    """Whether an item whose history is ``changes`` was done just before ``t``: whether the
    last change before ``t`` took it to done."""
    done = False
    for c in changes:
        if c.at >= t:
            break
        done = done or c.to == Status.DONE
    return done


def ideal(total: int, i: int, n: int) -> float:
    """Returns the points of the ideal line on day ``i`` of ``n``."""
    if n <= 1:
        return 0
    return round2(total * (n - 1 - i) / (n - 1))

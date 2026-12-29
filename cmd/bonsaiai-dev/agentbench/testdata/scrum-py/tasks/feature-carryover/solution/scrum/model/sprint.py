"""Sprints: time boxes in which the team works on a set of a product's items."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any

from scrum.model.checks import MAX_DESCRIPTION_LEN, MAX_NAME_LEN, invalid, limit_text, require_text
from scrum.model.dates import format_date, parse_date, sprint_days


MAX_SPRINT_DAYS = 31
"""The longest a sprint may last."""


class SprintState(StrEnum):
    """Where a sprint is in its life."""

    PLANNED = "planned"
    ACTIVE = "active"
    CLOSED = "closed"


@dataclass
class Sprint:
    """A time box in which the team works on a set of a product's items."""

    product_id: int
    name: str
    start: date | None = None
    end: date | None = None
    goal: str = ""
    state: str = SprintState.PLANNED
    capacity: int = 0
    id: int = 0
    carried_over: list[int] | None = None
    """The IDs of the items that went back to the backlog when the sprint closed, in the order
    they had; None until then."""

    def validate(self) -> None:
        """Checks the fields a user sets."""
        require_text("name", self.name, MAX_NAME_LEN)
        limit_text("goal", self.goal, MAX_DESCRIPTION_LEN)
        if self.start is None:
            raise invalid("start", "is required")
        if self.end is None:
            raise invalid("end", "is required")
        if self.end < self.start:
            raise invalid("end", "is before the start")
        if (n := (self.end - self.start).days + 1) > MAX_SPRINT_DAYS:
            raise invalid("end", f"the sprint lasts {n} days, at most {MAX_SPRINT_DAYS} allowed")
        if self.capacity <= 0:
            raise invalid("capacity", "must be a positive number of points")
        if self.state not in tuple(SprintState):
            raise invalid("state", f"unknown state {self.state!r}")

    def days(self) -> Iterator[date]:
        """Yields every day of the sprint, from its start to its end."""
        return sprint_days(self.start, self.end)

    @property
    def open(self) -> bool:
        """Whether items may still be planned into the sprint."""
        return self.state in (SprintState.PLANNED, SprintState.ACTIVE)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "product_id": self.product_id,
            "name": self.name,
            "goal": self.goal,
            "start": format_date(self.start),
            "end": format_date(self.end),
            "state": str(self.state),
            "capacity": self.capacity,
        }
        if self.carried_over is not None:
            d["carried_over"] = list(self.carried_over)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sprint":
        return cls(
            id=d["id"],
            product_id=d["product_id"],
            name=d["name"],
            goal=d.get("goal", ""),
            start=parse_date(d["start"]) if d.get("start") else None,
            end=parse_date(d["end"]) if d.get("end") else None,
            state=d["state"],
            capacity=d.get("capacity", 0),
            carried_over=d.get("carried_over"),
        )

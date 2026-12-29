"""Velocity: the mean of the points done in a product's last closed sprints."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from scrum.model import Item, Sprint, SprintState, format_date
from scrum.report.common import DEFAULT_VELOCITY_WINDOW, done_points, round2


@dataclass
class SprintPoints:
    """What one closed sprint got done."""

    sprint_id: int
    name: str
    end: date | None
    points: int

    def to_dict(self) -> dict[str, Any]:
        return {"sprint_id": self.sprint_id, "name": self.name, "end": format_date(self.end), "points": self.points}


@dataclass
class Velocity:
    """The mean of the points done in a product's last closed sprints."""

    window: int
    """The number of sprints asked for."""
    sprints: list[SprintPoints] = field(default_factory=list)
    """Those the mean is taken over, the most recent first."""
    mean: float = 0
    """Points per sprint, 0 when no sprint is closed."""

    def to_dict(self) -> dict[str, Any]:
        return {"window": self.window, "sprints": [s.to_dict() for s in self.sprints], "velocity": self.mean}


def compute_velocity(sprints: Sequence[Sprint], items: Sequence[Item], n: int = DEFAULT_VELOCITY_WINDOW) -> Velocity:
    """Returns the velocity of the last ``n`` closed sprints of a product, given its sprints
    and its items.

    Sprints are ordered by their end date; only closed ones count, and when fewer than ``n``
    are closed the mean is over those there are.
    """
    if n <= 0:
        n = DEFAULT_VELOCITY_WINDOW
    closed = [s for s in sprints if s.state == SprintState.CLOSED]
    closed.sort(key=lambda s: (s.end or date.min, s.id), reverse=True)
    closed = closed[:n]

    v = Velocity(window=n)
    total = 0
    for s in closed:
        points = done_points(items, s.id)
        total += points
        v.sprints.append(SprintPoints(sprint_id=s.id, name=s.name, end=s.end, points=points))
    if closed:
        v.mean = round2(total / len(closed))
    return v

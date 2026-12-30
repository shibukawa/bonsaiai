"""What the reports share."""

from collections.abc import Iterable

from scrum.model import Item, Status

DEFAULT_VELOCITY_WINDOW = 3
"""How many closed sprints the velocity is the mean of."""


def in_sprint(items: Iterable[Item], sprint_id: int) -> list[Item]:
    """Returns the items planned into a sprint, leaving out those removed."""
    return [it for it in items if it.sprint_id == sprint_id and it.status != Status.REMOVED]


def done_points(items: Iterable[Item], sprint_id: int) -> int:
    """Returns the points of a sprint's items that are done."""
    return sum(it.points for it in in_sprint(items, sprint_id) if it.status == Status.DONE)


def committed_points(items: Iterable[Item], sprint_id: int) -> int:
    """Returns the points of every item planned into a sprint."""
    return sum(it.points for it in in_sprint(items, sprint_id))


def round2(x: float) -> float:
    """Rounds ``x`` to two decimals."""
    return round(x, 2)

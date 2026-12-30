"""The workflow an item's status follows, and the history of its moves."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from scrum.model.dates import format_time, parse_time


class Status(StrEnum):
    """Where an item is in its workflow."""

    NEW = "new"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    REMOVED = "removed"

    @classmethod
    def parse(cls, value: str) -> "Status | None":
        """Returns the status written as ``value``, or None if there is none."""
        try:
            return cls(value)
        except ValueError:
            return None

    @property
    def open(self) -> bool:
        """Whether work remains on an item in this status: it is neither done nor removed."""
        return self in (Status.NEW, Status.READY, Status.IN_PROGRESS)


STATUSES: tuple[Status, ...] = tuple(Status)
"""Every status, in workflow order."""

# The moves the workflow allows, besides removal, which any status but removed itself may make.
_TRANSITIONS: dict[Status, tuple[Status, ...]] = {
    Status.NEW: (Status.READY,),
    Status.READY: (Status.IN_PROGRESS,),
    Status.IN_PROGRESS: (Status.DONE,),
    Status.DONE: (Status.IN_PROGRESS,),
}


def can_transition(from_: str, to: str) -> bool:
    """Whether the workflow lets an item go from one status to another.

    It says nothing of the conditions of a move (an estimate, a sprint, a role), which the
    service checks.
    """
    src, dst = Status.parse(from_), Status.parse(to)
    if src is None or dst is None or src is Status.REMOVED:
        return False
    if dst is Status.REMOVED:
        return True
    return dst in _TRANSITIONS.get(src, ())


@dataclass
class Change:
    """One move of an item's status. An item's changes, in order, are its history."""

    item_id: int
    from_: str
    to: str
    at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {"item_id": self.item_id, "from": str(self.from_), "to": str(self.to), "at": format_time(self.at)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Change":
        return cls(item_id=d["item_id"], from_=d["from"], to=d["to"], at=parse_time(d["at"]))

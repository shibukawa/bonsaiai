"""What the service's methods are given: new records, and changes to records.

A patch changes the fields that are not None.
"""

from dataclasses import dataclass, field
from datetime import date


@dataclass
class UserInput:
    name: str
    email: str
    role: str


@dataclass
class ProductInput:
    name: str
    description: str = ""


@dataclass
class ProductPatch:
    name: str | None = None
    description: str | None = None


@dataclass
class ItemInput:
    """What a new item is made of. An empty kind is a story."""

    title: str
    description: str = ""
    kind: str = ""
    points: int = 0
    labels: list[str] = field(default_factory=list)
    assignee_id: int = 0


@dataclass
class ItemPatch:
    """A change to an item. Its status, rank and sprint change by their own methods."""

    title: str | None = None
    description: str | None = None
    kind: str | None = None
    points: int | None = None
    labels: list[str] | None = None
    assignee_id: int | None = None
    blocked: bool | None = None
    """Marks the item blocked or not; unblocking clears its reason."""
    blocked_reason: str | None = None


@dataclass
class SprintInput:
    name: str
    start: date | None = None
    end: date | None = None
    goal: str = ""
    capacity: int = 0


@dataclass
class SprintPatch:
    name: str | None = None
    goal: str | None = None
    start: date | None = None
    end: date | None = None
    capacity: int | None = None


@dataclass
class TaskInput:
    title: str
    remaining: int = 0


@dataclass
class TaskPatch:
    """A change to a task. A task marked done has no hours left, unless the same patch says
    otherwise (which is invalid)."""

    title: str | None = None
    done: bool | None = None
    remaining: int | None = None

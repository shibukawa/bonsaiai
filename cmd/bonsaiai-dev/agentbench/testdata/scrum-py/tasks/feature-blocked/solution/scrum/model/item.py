"""Backlog items: what they are made of and how they are checked."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from scrum.model.checks import (
    MAX_DESCRIPTION_LEN,
    MAX_LABEL_LEN,
    MAX_LABELS,
    MAX_TITLE_LEN,
    invalid,
    limit_text,
    require_text,
)
from scrum.model.dates import format_time, parse_time
from scrum.model.workflow import Status


class Kind(StrEnum):
    """What sort of work an item is."""

    STORY = "story"
    BUG = "bug"
    CHORE = "chore"

    @classmethod
    def parse(cls, value: str) -> "Kind | None":
        """Returns the kind written as ``value``, or None if there is none."""
        try:
            return cls(value)
        except ValueError:
            return None


KINDS: tuple[Kind, ...] = tuple(Kind)

POINT_SCALE: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21)
"""The estimates an item may have, besides 0 for "not estimated"."""


def valid_points(points: int) -> bool:
    """Whether ``points`` is 0 or on the POINT_SCALE."""
    return points == 0 or points in POINT_SCALE


@dataclass
class Item:
    """An entry of a product's backlog.

    ``rank`` is its place in the backlog (1 for the top, 0 once removed), ``sprint_id`` and
    ``assignee_id`` are 0 for none.
    """

    product_id: int
    title: str
    description: str = ""
    kind: str = Kind.STORY
    status: str = Status.NEW
    points: int = 0
    rank: int = 0
    sprint_id: int = 0
    assignee_id: int = 0
    labels: list[str] = field(default_factory=list)
    blocked: bool = False
    """Set while something outside the team holds the item up; blocked_reason says what."""
    blocked_reason: str = ""
    id: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def estimated(self) -> bool:
        """Whether the item has points."""
        return self.points > 0

    @property
    def ranked(self) -> bool:
        """Whether the item has a place in the backlog: every item has one but those removed."""
        return self.status != Status.REMOVED

    def has_label(self, label: str) -> bool:
        """Whether the item carries ``label`` (compared as normalize_labels writes it)."""
        return label.strip().lower() in self.labels

    def validate(self) -> None:
        """Checks the fields a user sets.

        It does not check the status against the workflow, nor the rank or the sprint, which
        the service keeps.
        """
        require_text("title", self.title, MAX_TITLE_LEN)
        limit_text("description", self.description, MAX_DESCRIPTION_LEN)
        if Kind.parse(self.kind) is None:
            raise invalid("kind", "must be one of story, bug, chore")
        if Status.parse(self.status) is None:
            raise invalid("status", f"unknown status {self.status!r}")
        if not valid_points(self.points):
            raise invalid("points", "must be 0 or one of 1, 2, 3, 5, 8, 13, 21")
        if self.assignee_id < 0:
            raise invalid("assignee_id", "must not be negative")
        limit_text("blocked_reason", self.blocked_reason, MAX_TITLE_LEN)
        normalize_labels(self.labels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "product_id": self.product_id,
            "title": self.title,
            "description": self.description,
            "kind": str(self.kind),
            "status": str(self.status),
            "points": self.points,
            "rank": self.rank,
            "sprint_id": self.sprint_id,
            "assignee_id": self.assignee_id,
            "labels": list(self.labels),
            "blocked": self.blocked,
            "blocked_reason": self.blocked_reason,
            "created_at": format_time(self.created_at),
            "updated_at": format_time(self.updated_at),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Item":
        return cls(
            id=d["id"],
            product_id=d["product_id"],
            title=d["title"],
            description=d.get("description", ""),
            kind=d["kind"],
            status=d["status"],
            points=d.get("points", 0),
            rank=d.get("rank", 0),
            sprint_id=d.get("sprint_id", 0),
            assignee_id=d.get("assignee_id", 0),
            labels=list(d.get("labels") or []),
            blocked=d.get("blocked", False),
            blocked_reason=d.get("blocked_reason", ""),
            created_at=parse_time(d["created_at"]),
            updated_at=parse_time(d["updated_at"]),
        )


def normalize_labels(labels: list[str]) -> list[str]:
    """Returns labels trimmed, in lower case, without duplicates and sorted.

    A label is made of letters, digits, '-' and '_'.
    """
    out: list[str] = []
    for raw in labels:
        label = raw.strip().lower()
        if not label:
            raise invalid("labels", "a label must not be empty")
        if len(label) > MAX_LABEL_LEN:
            raise invalid("labels", f"label {label!r} is longer than {MAX_LABEL_LEN} characters")
        if not all(_is_label_char(c) for c in label):
            raise invalid("labels", f"label {label!r} may hold only letters, digits, '-' and '_'")
        if label not in out:
            out.append(label)
    if len(out) > MAX_LABELS:
        raise invalid("labels", f"at most {MAX_LABELS} labels allowed")
    return sorted(out)


def _is_label_char(c: str) -> bool:
    return "a" <= c <= "z" or "0" <= c <= "9" or c in "-_"

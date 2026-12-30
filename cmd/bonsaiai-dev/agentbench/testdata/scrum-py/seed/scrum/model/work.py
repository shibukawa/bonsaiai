"""The work on an item (its tasks) and the notes about it (its comments)."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from scrum.model.checks import MAX_COMMENT_LEN, MAX_TITLE_LEN, invalid, require_text
from scrum.model.dates import format_time, parse_time

MAX_REMAINING = 1000
"""The most hours a task may have left."""


@dataclass
class Task:
    """A piece of the work on an item, with the hours that remain of it."""

    item_id: int
    title: str
    remaining: int = 0
    done: bool = False
    id: int = 0

    def validate(self) -> None:
        """Checks the task's fields."""
        require_text("title", self.title, MAX_TITLE_LEN)
        if not 0 <= self.remaining <= MAX_REMAINING:
            raise invalid("remaining", f"must be between 0 and {MAX_REMAINING} hours")
        if self.done and self.remaining != 0:
            raise invalid("remaining", "a done task has no hours left")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "item_id": self.item_id,
            "title": self.title,
            "done": self.done,
            "remaining": self.remaining,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        return cls(
            id=d["id"],
            item_id=d["item_id"],
            title=d["title"],
            done=d.get("done", False),
            remaining=d.get("remaining", 0),
        )


@dataclass
class Comment:
    """A note a user left on an item."""

    item_id: int
    author_id: int
    body: str
    id: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def validate(self) -> None:
        """Checks the comment's fields."""
        require_text("body", self.body, MAX_COMMENT_LEN)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "item_id": self.item_id,
            "author_id": self.author_id,
            "body": self.body,
            "created_at": format_time(self.created_at),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Comment":
        return cls(
            id=d["id"],
            item_id=d["item_id"],
            author_id=d["author_id"],
            body=d["body"],
            created_at=parse_time(d["created_at"]),
        )

"""Products, which backlogs are kept for."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from scrum.model.checks import MAX_DESCRIPTION_LEN, MAX_NAME_LEN, limit_text, require_text
from scrum.model.dates import format_time, parse_time


@dataclass
class Product:
    """What a backlog is kept for."""

    name: str
    description: str = ""
    id: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def validate(self) -> None:
        """Checks the product's fields."""
        require_text("name", self.name, MAX_NAME_LEN)
        limit_text("description", self.description, MAX_DESCRIPTION_LEN)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "created_at": format_time(self.created_at),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Product":
        return cls(
            id=d["id"],
            name=d["name"],
            description=d.get("description", ""),
            created_at=parse_time(d["created_at"]),
        )

"""Users, the members of the team and readers, and their roles."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from scrum.model.checks import MAX_NAME_LEN, invalid, limit_text, require_text
from scrum.model.dates import format_time, parse_time


class Role(StrEnum):
    """What a user does in the team, which decides what they may change."""

    PRODUCT_OWNER = "product_owner"
    SCRUM_MASTER = "scrum_master"
    DEVELOPER = "developer"
    VIEWER = "viewer"

    @classmethod
    def parse(cls, value: str) -> "Role | None":
        """Returns the role written as ``value``, or None if there is none."""
        try:
            return cls(value)
        except ValueError:
            return None


ROLES: tuple[Role, ...] = tuple(Role)
"""Every role, the most powerful first."""


def normalize_email(email: str) -> str:
    """Returns an address trimmed and in lower case, the form it is stored in."""
    return email.strip().lower()


@dataclass
class User:
    """A member of the team, or a reader."""

    name: str
    email: str
    role: str
    id: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def validate(self) -> None:
        """Checks the user's fields."""
        require_text("name", self.name, MAX_NAME_LEN)
        validate_email(self.email)
        if Role.parse(self.role) is None:
            raise invalid("role", "must be one of product_owner, scrum_master, developer, viewer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "role": str(self.role),
            "created_at": format_time(self.created_at),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "User":
        return cls(
            id=d["id"],
            name=d["name"],
            email=d["email"],
            role=d["role"],
            created_at=parse_time(d["created_at"]),
        )


def validate_email(email: str) -> None:
    """Does the small check worth doing on an address: one @, with text on each side and a
    dot in the domain."""
    if not email:
        raise invalid("email", "is required")
    limit_text("email", email, 254)
    local, at, domain = email.partition("@")
    if (
        not at
        or not local
        or not domain
        or "@" in domain
        or "." not in domain
        or any(c in email for c in " \t\r\n")
    ):
        raise invalid("email", f"{email!r} is not an email address")

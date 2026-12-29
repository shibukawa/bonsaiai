"""The checks of records' fields, and the error they raise."""

# Limits on the lengths of text fields, in characters.
MAX_NAME_LEN = 100
MAX_TITLE_LEN = 200
MAX_DESCRIPTION_LEN = 5000
MAX_COMMENT_LEN = 2000
MAX_LABEL_LEN = 32
MAX_LABELS = 10


class ValidationError(Exception):
    """A field whose value is not acceptable."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


def invalid(field: str, message: str) -> ValidationError:
    """Returns a ValidationError of ``field``, for the caller to raise."""
    return ValidationError(field, message)


def require_text(field: str, value: str, limit: int) -> None:
    """Checks that ``value``, once trimmed, is between 1 and ``limit`` characters long."""
    value = value.strip()
    if not value:
        raise invalid(field, "is required")
    limit_text(field, value, limit)


def limit_text(field: str, value: str, limit: int) -> None:
    """Checks that ``value`` is at most ``limit`` characters long."""
    if (n := len(value)) > limit:
        raise invalid(field, f"is {n} characters long, at most {limit} allowed")

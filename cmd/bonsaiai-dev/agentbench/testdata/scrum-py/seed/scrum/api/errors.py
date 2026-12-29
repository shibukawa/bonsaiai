"""Error responses: which status and code each error gives."""

import json
from http import HTTPStatus
from typing import Any

from scrum.auth import ForbiddenError
from scrum.model import ValidationError
from scrum.service import ConflictError, UnknownUserError
from scrum.store import DuplicateError, NotFoundError

# The codes of error responses.
CODE_BAD_REQUEST = "bad_request"
CODE_UNAUTHORIZED = "unauthorized"
CODE_FORBIDDEN = "forbidden"
CODE_NOT_FOUND = "not_found"
CODE_CONFLICT = "conflict"
CODE_INVALID = "invalid"
CODE_INTERNAL = "internal"


class HTTPError(Exception):
    """An error with the response it gives."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def bad_request(message: str) -> HTTPError:
    """A 400 error: a body that is not the JSON expected."""
    return HTTPError(HTTPStatus.BAD_REQUEST, CODE_BAD_REQUEST, message)


def unauthorized() -> HTTPError:
    """The 401 error of a request without a valid token."""
    return HTTPError(HTTPStatus.UNAUTHORIZED, CODE_UNAUTHORIZED, "log in first: send Authorization: Bearer TOKEN")


def no_route() -> HTTPError:
    """The 404 error of a path the API does not have."""
    return HTTPError(HTTPStatus.NOT_FOUND, CODE_NOT_FOUND, "no such API route")


def error_body(code: str, message: str, field: str = "") -> dict[str, Any]:
    """Returns the JSON of an error response. ``field`` is the field whose value was not
    accepted, for a 422."""
    detail = {"code": code, "message": message}
    if field:
        detail["field"] = field
    return {"error": detail}


def describe(err: BaseException) -> tuple[int, dict[str, Any]]:
    """Returns the status and body of the response to an error."""
    match err:
        case HTTPError():
            return err.status, error_body(err.code, err.message)
        case ValidationError():
            return HTTPStatus.UNPROCESSABLE_ENTITY, error_body(CODE_INVALID, str(err), err.field)
        case ForbiddenError():
            return HTTPStatus.FORBIDDEN, error_body(CODE_FORBIDDEN, str(err))
        case UnknownUserError():
            return HTTPStatus.UNAUTHORIZED, error_body(CODE_UNAUTHORIZED, str(err))
        case NotFoundError():
            return HTTPStatus.NOT_FOUND, error_body(CODE_NOT_FOUND, str(err))
        case DuplicateError() | ConflictError():
            return HTTPStatus.CONFLICT, error_body(CODE_CONFLICT, str(err))
    return HTTPStatus.INTERNAL_SERVER_ERROR, error_body(CODE_INTERNAL, "internal error")


def internal_error_bytes() -> bytes:
    """The body of a 500 response."""
    return json.dumps(error_body(CODE_INTERNAL, "internal error"), indent=2).encode() + b"\n"

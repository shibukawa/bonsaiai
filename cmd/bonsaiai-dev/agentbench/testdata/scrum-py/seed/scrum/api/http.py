"""Requests and responses as the handlers see them: their JSON bodies and their parameters."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from scrum.api.errors import CODE_NOT_FOUND, HTTPError, bad_request
from scrum.model import invalid, parse_date

MAX_BODY = 1 << 20
"""The largest request body read, in bytes."""


@dataclass
class Request:
    """An HTTP request."""

    method: str
    path: str
    query: dict[str, list[str]] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    """The headers, by their names in lower case."""
    body: bytes = b""
    params: dict[str, str] = field(default_factory=dict)
    """The values of the path's parameters, which routing sets."""

    @classmethod
    def from_environ(cls, environ: dict[str, Any]) -> "Request":
        """Reads a request from a WSGI environment."""
        headers = {
            key[5:].replace("_", "-").lower(): value for key, value in environ.items() if key.startswith("HTTP_")
        }
        if ctype := environ.get("CONTENT_TYPE"):
            headers["content-type"] = ctype
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = 0
        body = environ["wsgi.input"].read(min(length, MAX_BODY + 1)) if length > 0 else b""
        return cls(
            method=environ.get("REQUEST_METHOD", "GET").upper(),
            path=environ.get("PATH_INFO") or "/",
            query=parse_qs(environ.get("QUERY_STRING", ""), keep_blank_values=True),
            headers=headers,
            body=body,
        )

    def arg(self, name: str) -> str:
        """Returns the first value of a query parameter, "" if it is absent."""
        values = self.query.get(name)
        return values[0] if values else ""

    def header(self, name: str) -> str:
        """Returns a header's value, "" if it is absent."""
        return self.headers.get(name.lower(), "")


@dataclass
class Response:
    """An HTTP response."""

    status: int
    body: bytes = b""
    headers: list[tuple[str, str]] = field(default_factory=list)

    @property
    def status_line(self) -> str:
        """The status as WSGI writes it, such as "404 Not Found"."""
        try:
            return f"{self.status} {HTTPStatus(self.status).phrase}"
        except ValueError:
            return f"{self.status} Unknown"

    def header(self, name: str) -> str:
        """Returns a header's value, "" if it is absent."""
        return next((v for k, v in self.headers if k.lower() == name.lower()), "")


Handler = Callable[[Request], Response]
"""What serves a request."""


# The types of the fields of a request body.
STR = "string"
INT = "number"
BOOL = "boolean"
STR_LIST = "list of strings"

_PYTHON_TYPES = {
    str: "a string",
    int: "a number",
    float: "a number",
    bool: "a boolean",
    list: "a list",
    dict: "an object",
}


def decode(req: Request, fields: Mapping[str, str]) -> dict[str, Any]:
    """Reads the JSON object of a request's body, whose fields and their types are ``fields``.

    It returns the fields the body has (a null is as if the field were absent). Unknown
    fields, trailing data and anything but an object are a 400; a value of the wrong type is
    a 422 of its field.
    """
    if len(req.body) > MAX_BODY:
        raise bad_request(f"the request body is larger than {MAX_BODY} bytes")
    try:
        text = req.body.decode("utf-8")
    except UnicodeDecodeError:
        raise bad_request("invalid JSON: the body is not UTF-8") from None
    if not text.strip():
        raise bad_request("the request has no body: a JSON object is expected")
    decoder = json.JSONDecoder()
    try:
        value, end = decoder.raw_decode(text, len(text) - len(text.lstrip()))
    except json.JSONDecodeError as err:
        raise bad_request(f"invalid JSON: {err.msg}") from None
    if text[end:].strip():
        raise bad_request("invalid JSON: one value expected")
    if not isinstance(value, dict):
        raise bad_request("invalid JSON: an object is expected")
    out: dict[str, Any] = {}
    for name, v in value.items():
        if name not in fields:
            raise bad_request(f"invalid JSON: unknown field {name!r}")
        if v is not None:
            out[name] = _check(name, v, fields[name])
    return out


def _check(name: str, value: Any, kind: str) -> Any:
    """Returns ``value`` if it is of the type ``kind``; raises a 422 of the field otherwise."""
    match kind:
        case "string" if isinstance(value, str):
            return value
        case "number" if isinstance(value, int) and not isinstance(value, bool):
            return value
        case "boolean" if isinstance(value, bool):
            return value
        case "list of strings" if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return value
    got = _PYTHON_TYPES.get(type(value), type(value).__name__)
    if kind == INT and isinstance(value, float):
        got = "a fraction"
    raise invalid(name, f"must be a {kind}, not {got}")


def encode(value: Any) -> bytes:
    """Returns ``value`` as indented JSON, with a final newline."""
    return json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"


def json_response(status: int, value: Any) -> Response:
    """Returns a response whose body is ``value`` as JSON."""
    return Response(status, encode(value), [("Content-Type", "application/json; charset=utf-8")])


def ok(value: Any) -> Response:
    """A 200 response with a JSON body."""
    return json_response(HTTPStatus.OK, value)


def created(value: Any) -> Response:
    """A 201 response with a JSON body."""
    return json_response(HTTPStatus.CREATED, value)


def no_content() -> Response:
    """An empty 204 response."""
    return Response(HTTPStatus.NO_CONTENT)


def path_id(req: Request, name: str = "id") -> int:
    """Returns the ID in a path parameter. An ID that is not a positive number names no
    record: it is a 404."""
    text = req.params.get(name, "")
    if not text.isdigit() or int(text) <= 0:
        raise HTTPError(HTTPStatus.NOT_FOUND, CODE_NOT_FOUND, f"{text!r} is not an ID")
    return int(text)


def query_int(req: Request, name: str) -> int:
    """Returns the whole number in a query parameter, 0 if it is absent."""
    text = req.arg(name)
    if text == "":
        return 0
    try:
        return int(text, 10)
    except ValueError:
        raise invalid(name, f"{text!r} is not a number") from None


def date_field(field: str, text: str) -> date | None:
    """Reads a date field of a request, "" being no date."""
    if text == "":
        return None
    try:
        return parse_date(text)
    except ValueError as err:
        raise invalid(field, str(err)) from None

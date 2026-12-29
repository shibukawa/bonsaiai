"""The service's HTTP interface: JSON in and out under /api, and the page at /.

A client logs in with ``POST /api/login`` and sends the token it gets back as
``Authorization: Bearer TOKEN``. Errors come as ``{"error": {"code": ..., "message": ...}}``.
:class:`Server` is a WSGI application.
"""

from scrum.api.errors import HTTPError, describe
from scrum.api.http import Request, Response
from scrum.api.server import Server

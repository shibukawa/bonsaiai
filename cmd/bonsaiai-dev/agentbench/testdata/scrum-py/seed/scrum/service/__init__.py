"""The rules of the backlog: who may do what, how items are ranked, estimated and planned,
and how sprints start and close.

The API calls the :class:`Service` with the user a request comes from; it keeps its records
in a store.
"""

from scrum.service.core import Service
from scrum.service.base import ConflictError, UnknownUserError
from scrum.service.inputs import (
    ItemInput,
    ItemPatch,
    ProductInput,
    ProductPatch,
    SprintInput,
    SprintPatch,
    TaskInput,
    TaskPatch,
    UserInput,
)
from scrum.service.query import DEFAULT_LIMIT, MAX_LIMIT, ItemPage, ItemQuery
from scrum.service.reports import MAX_VELOCITY_WINDOW

"""Where the service's records are kept.

:class:`Store` is what the service asks of a store; :class:`MemoryStore` keeps the records in
memory, and :func:`save_file` and :func:`load_file` write and read all of them as one JSON
file.
"""

from scrum.store.base import DuplicateError, NotFoundError, Store, StoreError
from scrum.store.file import load_file, restore, save_file, snapshot
from scrum.store.memory import MemoryStore

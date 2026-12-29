"""A store that keeps everything in dictionaries."""

import copy
import threading
from collections.abc import Callable

from scrum.model import Change, Comment, Item, Product, Sprint, Task, User, normalize_email
from scrum.store.base import DuplicateError, NotFoundError

# The kinds of record, each with its own sequence of IDs.
USER, PRODUCT, ITEM, SPRINT, TASK, COMMENT = "user", "product", "item", "sprint", "task", "comment"


class Sequence:
    """Hands out increasing IDs, one counter per kind of record, from 1."""

    def __init__(self) -> None:
        self.last: dict[str, int] = {}

    def next(self, kind: str) -> int:
        """Returns the next ID of ``kind``."""
        self.last[kind] = self.last.get(kind, 0) + 1
        return self.last[kind]

    def at_least(self, kind: str, id_: int) -> None:
        """Makes sure the IDs of ``kind`` handed out from now on are above ``id_``."""
        self.last[kind] = max(self.last.get(kind, 0), id_)


def _values[T](records: dict[int, T], keep: Callable[[T], bool] | None = None) -> list[T]:
    """Returns copies of the records that ``keep`` says to (all, if it is None), in ID order."""
    return [copy.deepcopy(records[i]) for i in sorted(records) if keep is None or keep(records[i])]


def _get[T](records: dict[int, T], kind: str, id_: int) -> T:
    """Returns a copy of the record with the ID."""
    if id_ not in records:
        raise NotFoundError(kind, id_)
    return copy.deepcopy(records[id_])


def _replace[T](records: dict[int, T], kind: str, record: T) -> None:
    """Replaces a stored record by ``record`` (a copy of it)."""
    id_ = record.id  # type: ignore[attr-defined]
    if id_ not in records:
        raise NotFoundError(kind, id_)
    records[id_] = copy.deepcopy(record)


class MemoryStore:
    """A store that keeps everything in memory. It is safe to share between threads."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.ids = Sequence()
        self.users_: dict[int, User] = {}
        self.products_: dict[int, Product] = {}
        self.items_: dict[int, Item] = {}
        self.sprints_: dict[int, Sprint] = {}
        self.tasks_: dict[int, Task] = {}
        self.comments_: dict[int, Comment] = {}
        self.changes_: dict[int, list[Change]] = {}  # by item

    def _add[T](self, records: dict[int, T], kind: str, record: T) -> T:
        """Gives a copy of ``record`` the next ID of its kind and stores it."""
        record = copy.deepcopy(record)
        record.id = self.ids.next(kind)  # type: ignore[attr-defined]
        records[record.id] = record  # type: ignore[attr-defined]
        return copy.deepcopy(record)

    # Users.

    def create_user(self, u: User) -> User:
        """Stores a new user. Two users may not have the same email address."""
        with self.lock:
            u = copy.deepcopy(u)
            u.email = normalize_email(u.email)
            if any(other.email == u.email for other in self.users_.values()):
                raise DuplicateError(f"user with email {u.email}")
            return self._add(self.users_, USER, u)

    def user(self, id_: int) -> User:
        with self.lock:
            return _get(self.users_, USER, id_)

    def user_by_email(self, email: str) -> User:
        """Returns the user with the address, compared as normalize_email writes it."""
        email = normalize_email(email)
        with self.lock:
            for u in self.users_.values():
                if u.email == email:
                    return copy.deepcopy(u)
        raise NotFoundError("user with email", email)

    def users(self) -> list[User]:
        with self.lock:
            return _values(self.users_)

    # Products.

    def create_product(self, p: Product) -> Product:
        with self.lock:
            return self._add(self.products_, PRODUCT, p)

    def product(self, id_: int) -> Product:
        with self.lock:
            return _get(self.products_, PRODUCT, id_)

    def products(self) -> list[Product]:
        with self.lock:
            return _values(self.products_)

    def update_product(self, p: Product) -> None:
        with self.lock:
            _replace(self.products_, PRODUCT, p)

    def delete_product(self, id_: int) -> None:
        """Deletes a product and every record that belongs to it."""
        with self.lock:
            if id_ not in self.products_:
                raise NotFoundError(PRODUCT, id_)
            gone = {i for i, it in self.items_.items() if it.product_id == id_}
            self.tasks_ = {i: t for i, t in self.tasks_.items() if t.item_id not in gone}
            self.comments_ = {i: c for i, c in self.comments_.items() if c.item_id not in gone}
            for item_id in gone:
                self.changes_.pop(item_id, None)
                del self.items_[item_id]
            self.sprints_ = {i: s for i, s in self.sprints_.items() if s.product_id != id_}
            del self.products_[id_]

    # Items and their history.

    def create_item(self, it: Item) -> Item:
        with self.lock:
            if it.product_id not in self.products_:
                raise NotFoundError(PRODUCT, it.product_id)
            return self._add(self.items_, ITEM, it)

    def item(self, id_: int) -> Item:
        with self.lock:
            return _get(self.items_, ITEM, id_)

    def items(self, product_id: int) -> list[Item]:
        """Returns the items of a product."""
        with self.lock:
            return _values(self.items_, lambda it: it.product_id == product_id)

    def update_item(self, it: Item) -> None:
        self.update_items([it])

    def update_items(self, items: list[Item]) -> None:
        """Replaces several stored items. If one of them is not stored, none is changed."""
        with self.lock:
            for it in items:
                if it.id not in self.items_:
                    raise NotFoundError(ITEM, it.id)
            for it in items:
                self.items_[it.id] = copy.deepcopy(it)

    def add_change(self, c: Change) -> None:
        with self.lock:
            if c.item_id not in self.items_:
                raise NotFoundError(ITEM, c.item_id)
            self.changes_.setdefault(c.item_id, []).append(copy.copy(c))

    def changes(self, item_id: int) -> list[Change]:
        with self.lock:
            return [copy.copy(c) for c in self.changes_.get(item_id, [])]

    # Sprints.

    def create_sprint(self, s: Sprint) -> Sprint:
        with self.lock:
            if s.product_id not in self.products_:
                raise NotFoundError(PRODUCT, s.product_id)
            return self._add(self.sprints_, SPRINT, s)

    def sprint(self, id_: int) -> Sprint:
        with self.lock:
            return _get(self.sprints_, SPRINT, id_)

    def sprints(self, product_id: int) -> list[Sprint]:
        """Returns the sprints of a product."""
        with self.lock:
            return _values(self.sprints_, lambda s: s.product_id == product_id)

    def update_sprint(self, s: Sprint) -> None:
        with self.lock:
            _replace(self.sprints_, SPRINT, s)

    # Tasks and comments.

    def create_task(self, t: Task) -> Task:
        with self.lock:
            if t.item_id not in self.items_:
                raise NotFoundError(ITEM, t.item_id)
            return self._add(self.tasks_, TASK, t)

    def task(self, id_: int) -> Task:
        with self.lock:
            return _get(self.tasks_, TASK, id_)

    def tasks(self, item_id: int) -> list[Task]:
        """Returns the tasks of an item."""
        with self.lock:
            return _values(self.tasks_, lambda t: t.item_id == item_id)

    def update_task(self, t: Task) -> None:
        with self.lock:
            _replace(self.tasks_, TASK, t)

    def delete_task(self, id_: int) -> None:
        with self.lock:
            if id_ not in self.tasks_:
                raise NotFoundError(TASK, id_)
            del self.tasks_[id_]

    def create_comment(self, c: Comment) -> Comment:
        with self.lock:
            if c.item_id not in self.items_:
                raise NotFoundError(ITEM, c.item_id)
            return self._add(self.comments_, COMMENT, c)

    def comments(self, item_id: int) -> list[Comment]:
        """Returns the comments of an item, oldest first (IDs grow with time)."""
        with self.lock:
            return _values(self.comments_, lambda c: c.item_id == item_id)

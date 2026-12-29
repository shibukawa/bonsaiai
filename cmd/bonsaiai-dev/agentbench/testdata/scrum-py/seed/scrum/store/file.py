"""Writing a MemoryStore to a JSON file and reading it back."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from scrum.model import Change, Comment, Item, Product, Sprint, Task, User
from scrum.store.base import NotFoundError
from scrum.store.memory import COMMENT, ITEM, PRODUCT, SPRINT, TASK, USER, MemoryStore

SNAPSHOT_VERSION = 1
"""The version of the file format save_file writes."""


def snapshot(m: MemoryStore) -> dict[str, Any]:
    """Returns every record of ``m`` as the JSON object written to a file."""
    with m.lock:
        items = [m.items_[i] for i in sorted(m.items_)]
        return {
            "version": SNAPSHOT_VERSION,
            "next_ids": dict(m.ids.last),
            "users": [m.users_[i].to_dict() for i in sorted(m.users_)],
            "products": [m.products_[i].to_dict() for i in sorted(m.products_)],
            "items": [it.to_dict() for it in items],
            "sprints": [m.sprints_[i].to_dict() for i in sorted(m.sprints_)],
            "tasks": [m.tasks_[i].to_dict() for i in sorted(m.tasks_)],
            "comments": [m.comments_[i].to_dict() for i in sorted(m.comments_)],
            "changes": [c.to_dict() for it in items for c in m.changes_.get(it.id, [])],
        }


def restore(data: dict[str, Any]) -> MemoryStore:
    """Returns a MemoryStore that holds the records of a snapshot."""
    if (version := data.get("version")) != SNAPSHOT_VERSION:
        raise ValueError(f"snapshot version {version}, want {SNAPSHOT_VERSION}")
    m = MemoryStore()
    for kind, id_ in (data.get("next_ids") or {}).items():
        m.ids.at_least(kind, id_)
    for u in map(User.from_dict, data.get("users") or []):
        m.users_[u.id] = u
        m.ids.at_least(USER, u.id)
    for p in map(Product.from_dict, data.get("products") or []):
        m.products_[p.id] = p
        m.ids.at_least(PRODUCT, p.id)
    for it in map(Item.from_dict, data.get("items") or []):
        if it.product_id not in m.products_:
            raise ValueError(f"item {it.id}: {NotFoundError(PRODUCT, it.product_id)}")
        m.items_[it.id] = it
        m.ids.at_least(ITEM, it.id)
    for s in map(Sprint.from_dict, data.get("sprints") or []):
        m.sprints_[s.id] = s
        m.ids.at_least(SPRINT, s.id)
    for t in map(Task.from_dict, data.get("tasks") or []):
        m.tasks_[t.id] = t
        m.ids.at_least(TASK, t.id)
    for c in map(Comment.from_dict, data.get("comments") or []):
        m.comments_[c.id] = c
        m.ids.at_least(COMMENT, c.id)
    for ch in map(Change.from_dict, data.get("changes") or []):
        m.changes_.setdefault(ch.item_id, []).append(ch)
    return m


def save_file(m: MemoryStore, path: str | os.PathLike[str]) -> None:
    """Writes every record of ``m`` to ``path`` as JSON.

    It writes a temporary file beside ``path`` and renames it, so that a reader never sees
    half a file.
    """
    path = Path(path)
    text = json.dumps(snapshot(m), indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_file(path: str | os.PathLike[str]) -> MemoryStore:
    """Reads a file save_file wrote. A file that does not exist gives an empty store."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return MemoryStore()
    try:
        return restore(json.loads(text))
    except (ValueError, KeyError, TypeError) as err:
        raise ValueError(f"load {path}: {err}") from err

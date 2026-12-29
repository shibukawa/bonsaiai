"""The memory store, and writing it to a file and reading it back."""

from datetime import UTC, date, datetime
import json
from pathlib import Path
import tempfile
import threading
import unittest

from scrum.model import Change, Comment, Item, Product, Sprint, Task, User
from scrum.store import DuplicateError, MemoryStore, NotFoundError, load_file, restore, save_file, snapshot


AT = datetime(2025, 3, 3, 9, 0, tzinfo=UTC)


class MemoryStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = MemoryStore()
        self.shop = self.m.create_product(Product(name="Shop"))

    def test_users(self) -> None:
        u = self.m.create_user(User(name="Dana", email=" Dana@Example.com", role="developer"))
        self.assertEqual((u.id, u.email), (1, "dana@example.com"))
        self.assertEqual(self.m.user_by_email("DANA@example.com").id, u.id)
        with self.assertRaises(DuplicateError):
            self.m.create_user(User(name="Other", email="dana@example.com", role="viewer"))
        with self.assertRaises(NotFoundError):
            self.m.user(99)
        with self.assertRaises(NotFoundError):
            self.m.user_by_email("nobody@example.com")
        self.assertEqual([x.id for x in self.m.users()], [1])

    def test_ids_per_kind(self) -> None:
        blog = self.m.create_product(Product(name="Blog"))
        it = self.m.create_item(Item(product_id=blog.id, title="Post"))
        self.assertEqual((self.shop.id, blog.id, it.id), (1, 2, 1))

    def test_records_are_copies(self) -> None:
        it = self.m.create_item(Item(product_id=self.shop.id, title="Cart", labels=["ui"]))
        it.labels.append("api")
        it.title = "Changed"
        got = self.m.item(it.id)
        self.assertEqual((got.title, got.labels), ("Cart", ["ui"]))
        got.labels.clear()
        self.assertEqual(self.m.items(self.shop.id)[0].labels, ["ui"])
        p = self.m.product(self.shop.id)
        p.name = "Changed"
        self.assertEqual(self.m.product(self.shop.id).name, "Shop")

    def test_items_need_a_product(self) -> None:
        with self.assertRaises(NotFoundError):
            self.m.create_item(Item(product_id=99, title="x"))

    def test_update_items_is_all_or_nothing(self) -> None:
        a = self.m.create_item(Item(product_id=self.shop.id, title="A"))
        a.title = "A2"
        with self.assertRaises(NotFoundError):
            self.m.update_items([a, Item(id=99, product_id=self.shop.id, title="ghost")])
        self.assertEqual(self.m.item(a.id).title, "A")
        self.m.update_items([a])
        self.assertEqual(self.m.item(a.id).title, "A2")

    def test_items_of_a_product(self) -> None:
        blog = self.m.create_product(Product(name="Blog"))
        a = self.m.create_item(Item(product_id=self.shop.id, title="A"))
        self.m.create_item(Item(product_id=blog.id, title="B"))
        c = self.m.create_item(Item(product_id=self.shop.id, title="C"))
        self.assertEqual([it.id for it in self.m.items(self.shop.id)], [a.id, c.id])

    def test_changes(self) -> None:
        it = self.m.create_item(Item(product_id=self.shop.id, title="A"))
        self.m.add_change(Change(item_id=it.id, from_="new", to="ready", at=AT))
        self.m.add_change(Change(item_id=it.id, from_="ready", to="in_progress", at=AT))
        self.assertEqual([c.to for c in self.m.changes(it.id)], ["ready", "in_progress"])
        self.assertEqual(self.m.changes(99), [])
        with self.assertRaises(NotFoundError):
            self.m.add_change(Change(item_id=99, from_="new", to="ready", at=AT))

    def test_sprints(self) -> None:
        sp = self.m.create_sprint(Sprint(product_id=self.shop.id, name="S1", capacity=5))
        sp.state = "active"
        self.m.update_sprint(sp)
        self.assertEqual(self.m.sprint(sp.id).state, "active")
        self.assertEqual([s.id for s in self.m.sprints(self.shop.id)], [sp.id])
        with self.assertRaises(NotFoundError):
            self.m.create_sprint(Sprint(product_id=99, name="S"))
        with self.assertRaises(NotFoundError):
            self.m.update_sprint(Sprint(id=99, product_id=self.shop.id, name="S"))

    def test_tasks_and_comments(self) -> None:
        it = self.m.create_item(Item(product_id=self.shop.id, title="A"))
        t = self.m.create_task(Task(item_id=it.id, title="Handler", remaining=3))
        t.done, t.remaining = True, 0
        self.m.update_task(t)
        self.assertTrue(self.m.task(t.id).done)
        self.m.delete_task(t.id)
        self.assertEqual(self.m.tasks(it.id), [])
        with self.assertRaises(NotFoundError):
            self.m.delete_task(t.id)
        first = self.m.create_comment(Comment(item_id=it.id, author_id=1, body="first"))
        second = self.m.create_comment(Comment(item_id=it.id, author_id=1, body="second"))
        self.assertEqual([c.id for c in self.m.comments(it.id)], [first.id, second.id])

    def test_delete_product(self) -> None:
        blog = self.m.create_product(Product(name="Blog"))
        it = self.m.create_item(Item(product_id=self.shop.id, title="A"))
        kept = self.m.create_item(Item(product_id=blog.id, title="B"))
        self.m.create_task(Task(item_id=it.id, title="T"))
        self.m.create_comment(Comment(item_id=it.id, author_id=1, body="c"))
        self.m.create_sprint(Sprint(product_id=self.shop.id, name="S1"))
        self.m.add_change(Change(item_id=it.id, from_="new", to="ready", at=AT))

        self.m.delete_product(self.shop.id)
        with self.assertRaises(NotFoundError):
            self.m.item(it.id)
        self.assertEqual(self.m.tasks(it.id), [])
        self.assertEqual(self.m.comments(it.id), [])
        self.assertEqual(self.m.changes(it.id), [])
        self.assertEqual(self.m.sprints(self.shop.id), [])
        self.assertEqual(self.m.item(kept.id).title, "B")
        with self.assertRaises(NotFoundError):
            self.m.delete_product(self.shop.id)

    def test_concurrent_creates(self) -> None:
        def add() -> None:
            for _ in range(50):
                self.m.create_item(Item(product_id=self.shop.id, title="x"))

        threads = [threading.Thread(target=add) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ids = [it.id for it in self.m.items(self.shop.id)]
        self.assertEqual(ids, list(range(1, 201)))


def filled() -> MemoryStore:
    m = MemoryStore()
    m.create_user(User(name="Dana", email="dana@example.com", role="developer", created_at=AT))
    shop = m.create_product(Product(name="Shop", created_at=AT))
    sp = m.create_sprint(
        Sprint(product_id=shop.id, name="S1", start=date(2025, 3, 3), end=date(2025, 3, 14), capacity=10)
    )
    it = m.create_item(
        Item(product_id=shop.id, title="Cart", points=3, rank=1, sprint_id=sp.id, labels=["ui"], created_at=AT, updated_at=AT)
    )
    m.create_task(Task(item_id=it.id, title="Handler", remaining=2))
    m.create_comment(Comment(item_id=it.id, author_id=1, body="Soon", created_at=AT))
    m.add_change(Change(item_id=it.id, from_="new", to="ready", at=AT))
    return m


class FileTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scrum.json"
            m = filled()
            save_file(m, path)
            again = load_file(path)
            self.assertEqual(snapshot(again), snapshot(m))
            self.assertEqual(again.item(1).labels, ["ui"])
            self.assertEqual(again.sprint(1).end, date(2025, 3, 14))
            self.assertEqual([c.to for c in again.changes(1)], ["ready"])
            # IDs go on from where they were.
            self.assertEqual(again.create_product(Product(name="Blog")).id, 2)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["scrum.json"])

    def test_file_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scrum.json"
            save_file(filled(), path)
            data = json.loads(path.read_text())
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["items"][0]["created_at"], "2025-03-03T09:00:00Z")
        self.assertEqual(data["next_ids"]["item"], 1)

    def test_missing_file_is_an_empty_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_file(Path(tmp) / "none.json").products(), [])

    def test_bad_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scrum.json"
            for text in ("{", '{"version": 2}', '{"version": 1, "items": [{"id": 1}]}'):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        load_file(path)

    def test_restore_checks_products(self) -> None:
        data = snapshot(filled())
        data["products"] = []
        with self.assertRaises(ValueError):
            restore(data)

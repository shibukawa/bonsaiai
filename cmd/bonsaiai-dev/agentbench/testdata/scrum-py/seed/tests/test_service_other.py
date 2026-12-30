"""Users, products, tasks, comments and reports, as the service keeps them."""

from datetime import timedelta

from scrum.model import Role
from scrum.service import (
    ProductInput,
    ProductPatch,
    TaskInput,
    TaskPatch,
    UnknownUserError,
    UserInput,
)
from scrum.store import DuplicateError, NotFoundError
from tests.support import ServiceTestCase


class UsersTest(ServiceTestCase):
    def test_login(self) -> None:
        self.assertEqual(self.svc.login(" DANA@example.com").id, self.dev.id)
        with self.assertRaises(UnknownUserError):
            self.svc.login("nobody@example.com")

    def test_ensure_owner_adds_one_only_once(self) -> None:
        owner, added = self.svc.ensure_owner("Other", "other@example.com")
        self.assertEqual((owner.id, added), (self.owner.id, False))
        self.assertEqual(self.owner.role, Role.PRODUCT_OWNER)

    def test_create_user(self) -> None:
        with self.assertRaises(DuplicateError):
            self.svc.create_user(self.owner, UserInput("Dana Two", "dana@example.com", "developer"))
        with self.assertForbidden():
            self.svc.create_user(self.master, UserInput("Nia", "nia@example.com", "developer"))
        self.assertEqual(len(self.svc.users(self.viewer)), 4)


class ProductsTest(ServiceTestCase):
    def test_products(self) -> None:
        blog = self.svc.create_product(self.owner, ProductInput("  Blog ", "Posts"))
        self.assertEqual(blog.name, "Blog")
        got = self.svc.update_product(self.owner, blog.id, ProductPatch(description="Pages"))
        self.assertEqual((got.name, got.description), ("Blog", "Pages"))
        with self.assertInvalid("name"):
            self.svc.update_product(self.owner, blog.id, ProductPatch(name=""))
        with self.assertForbidden():
            self.svc.create_product(self.master, ProductInput("X"))
        self.svc.delete_product(self.owner, blog.id)
        with self.assertRaises(NotFoundError):
            self.svc.product(self.viewer, blog.id)
        self.assertEqual([p.id for p in self.svc.products(self.viewer)], [self.product.id])


class TasksTest(ServiceTestCase):
    def test_tasks(self) -> None:
        it = self.item("Cart")
        t = self.svc.create_task(self.dev, it.id, TaskInput(" Handler ", 4))
        self.assertEqual((t.title, t.remaining), ("Handler", 4))
        t = self.svc.update_task(self.dev, t.id, TaskPatch(done=True))
        self.assertEqual((t.done, t.remaining), (True, 0))
        t = self.svc.update_task(self.dev, t.id, TaskPatch(done=False, remaining=2))
        self.assertEqual((t.done, t.remaining), (False, 2))
        with self.assertInvalid("remaining"):
            self.svc.update_task(self.dev, t.id, TaskPatch(done=True, remaining=1))
        with self.assertForbidden():
            self.svc.create_task(self.viewer, it.id, TaskInput("x"))
        self.svc.delete_task(self.dev, t.id)
        self.assertEqual(self.svc.tasks(self.viewer, it.id), [])

    def test_no_tasks_on_a_removed_item(self) -> None:
        it = self.item("Cart")
        self.svc.delete_item(self.owner, it.id)
        with self.assertConflict():
            self.svc.create_task(self.dev, it.id, TaskInput("x"))


class CommentsTest(ServiceTestCase):
    def test_comments(self) -> None:
        it = self.item("Cart")
        first = self.svc.add_comment(self.dev, it.id, "  First  ")
        self.clock.advance(timedelta(minutes=1))
        self.svc.add_comment(self.owner, it.id, "Second")
        self.assertEqual(first.body, "First")
        self.assertEqual(first.author_id, self.dev.id)
        self.assertEqual([c.body for c in self.svc.comments(self.viewer, it.id)], ["First", "Second"])
        with self.assertInvalid("body"):
            self.svc.add_comment(self.dev, it.id, "")
        with self.assertRaises(NotFoundError):
            self.svc.comments(self.viewer, 99)


class ReportsTest(ServiceTestCase):
    def test_velocity_window(self) -> None:
        for points in (3, 5, 8, 13):
            it = self.ready("story", points)
            sp = self.started(it)
            self.status(it, "in_progress")
            self.status(it, "done")
            self.svc.close_sprint(self.master, sp.id)
            self.clock.advance(timedelta(days=14))
        self.assertEqual(self.svc.velocity(self.viewer, self.product.id).mean, 8.67)
        self.assertEqual(self.svc.velocity(self.viewer, self.product.id, 4).mean, 7.25)
        self.assertEqual(self.svc.velocity(self.viewer, self.product.id, 2).mean, 10.5)
        for n in (-1, 21):
            with self.subTest(n=n), self.assertInvalid("sprints"):
                self.svc.velocity(self.viewer, self.product.id, n)

    def test_burndown_up_to_today(self) -> None:
        a, b = self.ready("A", 5), self.ready("B", 3)
        sp = self.started(a, b)
        self.status(a, "in_progress")
        self.clock.advance(timedelta(days=1))
        self.status(a, "done")
        bd = self.svc.burndown(self.viewer, sp.id)
        self.assertEqual([d.remaining for d in bd.days[:3]], [8, 3, None])

    def test_summary_counts_tasks(self) -> None:
        a = self.ready("A", 5)
        sp = self.started(a)
        self.svc.create_task(self.dev, a.id, TaskInput("one", 3))
        self.svc.create_task(self.dev, a.id, TaskInput("two", 4))
        s = self.svc.summary(self.viewer, sp.id)
        self.assertEqual((s.hours_left, s.items[0].tasks_open, s.percent), (7, 2, 0))

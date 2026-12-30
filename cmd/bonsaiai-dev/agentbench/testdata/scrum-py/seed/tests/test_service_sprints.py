"""The life of a sprint, and planning items into it."""

from datetime import date, timedelta

from scrum.model import SprintState
from scrum.service import ItemInput, ProductInput, SprintInput, SprintPatch
from tests.support import ServiceTestCase


class SprintsTest(ServiceTestCase):
    def test_create(self) -> None:
        sp = self.sprint("S1", capacity=13)
        self.assertEqual((sp.state, sp.capacity, sp.start), (SprintState.PLANNED, 13, date(2025, 3, 3)))
        with self.assertInvalid("capacity"):
            self.svc.create_sprint(
                self.master, self.product.id, SprintInput(name="S", start=sp.start, end=sp.end, capacity=0)
            )
        with self.assertForbidden():
            self.svc.create_sprint(self.dev, self.product.id, SprintInput(name="S"))

    def test_listed_by_start(self) -> None:
        later = self.svc.create_sprint(
            self.master,
            self.product.id,
            SprintInput(name="Later", start=date(2025, 4, 1), end=date(2025, 4, 10), capacity=5),
        )
        first = self.sprint("First")
        self.assertEqual([s.id for s in self.svc.sprints(self.viewer, self.product.id)], [first.id, later.id])

    def test_update(self) -> None:
        sp = self.sprint(capacity=10)
        self.svc.add_to_sprint(self.master, sp.id, self.ready("A", 8).id)
        got = self.svc.update_sprint(self.master, sp.id, SprintPatch(goal="Pay", end=sp.start + timedelta(days=4)))
        self.assertEqual((got.goal, got.end, got.capacity), ("Pay", date(2025, 3, 7), 10))
        with self.assertConflict():
            self.svc.update_sprint(self.master, sp.id, SprintPatch(capacity=5))
        with self.assertInvalid("end"):
            self.svc.update_sprint(self.master, sp.id, SprintPatch(end=date(2025, 3, 1)))

    def test_start(self) -> None:
        sp, other = self.sprint("S1"), self.sprint("S2")
        self.assertEqual(self.svc.start_sprint(self.master, sp.id).state, SprintState.ACTIVE)
        with self.assertConflict():
            self.svc.start_sprint(self.master, other.id)  # one active sprint per product
        with self.assertConflict():
            self.svc.start_sprint(self.master, sp.id)  # already active

    def test_close_with_everything_done(self) -> None:
        a, b, top = self.ready("A", 3), self.ready("B", 2), self.item("Top")
        self.svc.move_item(self.owner, top.id, 1)
        sp = self.started(a, b)
        for it in (a, b):
            self.status(it, "in_progress")
            self.status(it, "done")
        closed = self.svc.close_sprint(self.master, sp.id)
        self.assertEqual(closed.state, SprintState.CLOSED)
        self.assertEqual(self.order(), [top.id, a.id, b.id])
        self.assertEqual(self.get(a.id).sprint_id, sp.id)
        with self.assertConflict():
            self.svc.close_sprint(self.master, sp.id)
        with self.assertConflict():
            self.svc.update_sprint(self.master, sp.id, SprintPatch(goal="again"))

    def test_close_sends_the_unfinished_item_back(self) -> None:
        top, done, left = self.item("Top"), self.ready("Done", 5), self.ready("Left", 3)
        sp = self.started(done, left)
        self.status(done, "in_progress")
        self.status(done, "done")
        self.status(left, "in_progress")
        self.svc.close_sprint(self.master, sp.id)
        back = self.get(left.id)
        self.assertEqual((back.status, back.sprint_id, back.rank), ("ready", 0, 1))
        self.assertEqual(self.order(), [left.id, top.id, done.id])
        self.assertEqual(self.store.changes(left.id)[-1].to, "ready")

    def test_delete_product_with_an_active_sprint(self) -> None:
        self.started()
        with self.assertConflict():
            self.svc.delete_product(self.owner, self.product.id)


class PlanningTest(ServiceTestCase):
    def test_add_and_remove(self) -> None:
        sp = self.sprint(capacity=8)
        a, b = self.ready("A", 5), self.ready("B", 3)
        self.svc.add_to_sprint(self.master, sp.id, b.id)
        self.svc.add_to_sprint(self.master, sp.id, a.id)
        self.assertEqual([it.id for it in self.svc.sprint_items(self.viewer, sp.id)], [a.id, b.id])
        self.assertEqual(self.get(a.id).sprint_id, sp.id)
        left = self.svc.remove_from_sprint(self.master, sp.id, a.id)
        self.assertEqual(left.sprint_id, 0)
        self.assertEqual([it.id for it in self.svc.sprint_items(self.viewer, sp.id)], [b.id])

    def test_conflicts(self) -> None:
        sp = self.sprint(capacity=8)
        other = self.sprint("S2")
        a, b = self.ready("A", 5), self.ready("B", 5)
        fresh = self.item("New", 2)
        self.svc.add_to_sprint(self.master, sp.id, a.id)
        with self.assertConflict():
            self.svc.add_to_sprint(self.master, sp.id, b.id)  # over the capacity
        with self.assertConflict():
            self.svc.add_to_sprint(self.master, sp.id, fresh.id)  # not ready
        with self.assertConflict():
            self.svc.add_to_sprint(self.master, sp.id, a.id)  # already in it
        with self.assertConflict():
            self.svc.add_to_sprint(self.master, other.id, a.id)  # in another sprint
        blog = self.svc.create_product(self.owner, ProductInput("Blog"))
        post = self.svc.create_item(self.owner, blog.id, ItemInput(title="Post", points=1))
        post = self.svc.change_status(self.dev, post.id, "ready")
        with self.assertConflict():
            self.svc.add_to_sprint(self.master, sp.id, post.id)  # another product
        with self.assertForbidden():
            self.svc.add_to_sprint(self.dev, other.id, b.id)

    def test_only_a_ready_item_leaves(self) -> None:
        a = self.ready("A", 3)
        sp = self.started(a)
        self.status(a, "in_progress")
        with self.assertConflict():
            self.svc.remove_from_sprint(self.master, sp.id, a.id)
        b = self.ready("B", 2)
        with self.assertConflict():
            self.svc.remove_from_sprint(self.master, sp.id, b.id)  # not in it

    def test_planning_into_the_active_sprint(self) -> None:
        sp = self.started(self.ready("A", 3))
        b = self.ready("B", 2)
        self.svc.add_to_sprint(self.master, sp.id, b.id)
        self.assertEqual(self.status(b, "in_progress").status, "in_progress")

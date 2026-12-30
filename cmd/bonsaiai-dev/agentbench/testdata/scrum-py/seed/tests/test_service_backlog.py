"""The backlog's rules: creating and changing items, ranking, listing and the workflow."""

from datetime import timedelta

from scrum.model import Item, Status
from scrum.service import DEFAULT_LIMIT, ItemInput, ItemPatch, ItemQuery, ProductInput
from scrum.service.query import page
from scrum.service.ranking import close_gap, lift_to_top
from tests.support import START, ServiceTestCase


class CreateItemTest(ServiceTestCase):
    def test_new_items_go_to_the_bottom(self) -> None:
        a = self.item("A")
        b = self.svc.create_item(
            self.owner,
            self.product.id,
            ItemInput(title="  Crash  ", kind="bug", labels=["UI", "ui", "api"], assignee_id=self.dev.id),
        )
        self.assertEqual((a.rank, b.rank), (1, 2))
        self.assertEqual((a.kind, a.status, a.created_at), ("story", "new", START))
        self.assertEqual((b.title, b.kind, b.labels, b.assignee_id), ("Crash", "bug", ["api", "ui"], self.dev.id))

    def test_create_errors(self) -> None:
        with self.assertForbidden():
            self.svc.create_item(self.master, self.product.id, ItemInput(title="x"))
        with self.assertInvalid("title"):
            self.item("")
        with self.assertInvalid("assignee_id"):
            self.item("x", assignee_id=self.viewer.id)
        with self.assertInvalid("assignee_id"):
            self.item("x", assignee_id=99)
        from scrum.store import NotFoundError

        with self.assertRaises(NotFoundError):
            self.svc.create_item(self.owner, 99, ItemInput(title="x"))

    def test_a_removed_item_leaves_the_ranking(self) -> None:
        a, b, c = self.item("A"), self.item("B"), self.item("C")
        self.svc.delete_item(self.owner, b.id)
        self.assertEqual(self.order(), [a.id, c.id])
        self.assertEqual(self.get(c.id).rank, 2)
        self.assertEqual(self.item("D").rank, 3)


class UpdateItemTest(ServiceTestCase):
    def test_patch(self) -> None:
        it = self.item("Cart", labels=["ui"])
        self.clock.advance(timedelta(minutes=5))
        got = self.svc.update_item(self.owner, it.id, ItemPatch(points=5, labels=["API", "ui"]))
        self.assertEqual((got.points, got.labels, got.title), (5, ["api", "ui"], "Cart"))
        self.assertEqual(got.updated_at, START + timedelta(minutes=5))
        self.assertEqual(self.get(it.id).points, 5)

    def test_a_story_past_new_stays_estimated(self) -> None:
        it = self.ready("Cart", 3)
        with self.assertConflict():
            self.svc.update_item(self.owner, it.id, ItemPatch(points=0))
        bug = self.status(self.item("Crash", kind="bug"), "ready")
        self.assertEqual(self.svc.update_item(self.owner, bug.id, ItemPatch(points=0)).points, 0)

    def test_capacity(self) -> None:
        sp = self.sprint(capacity=10)
        a = self.ready("A", 5)
        self.svc.add_to_sprint(self.master, sp.id, a.id)
        with self.assertConflict():
            self.svc.update_item(self.owner, a.id, ItemPatch(points=13))
        self.assertEqual(self.svc.update_item(self.owner, a.id, ItemPatch(points=8)).points, 8)
        self.assertEqual(self.svc.update_item(self.owner, a.id, ItemPatch(points=2)).points, 2)

    def test_errors(self) -> None:
        it = self.item("Cart")
        with self.assertForbidden():
            self.svc.update_item(self.dev, it.id, ItemPatch(title="x"))
        with self.assertInvalid("kind"):
            self.svc.update_item(self.owner, it.id, ItemPatch(kind="epic"))
        self.svc.delete_item(self.owner, it.id)
        with self.assertConflict():
            self.svc.update_item(self.owner, it.id, ItemPatch(title="x"))


HALF_HOUR = timedelta(minutes=30)


class MoveItemTest(ServiceTestCase):
    def test_move_item_up(self) -> None:
        a, b, c, d, e = (self.item(t) for t in "ABCDE")
        cases = [
            (d.id, 1, [d.id, a.id, b.id, c.id, e.id]),
            (c.id, 2, [d.id, c.id, a.id, b.id, e.id]),
            (e.id, 4, [d.id, c.id, a.id, e.id, b.id]),
            (a.id, 3, [d.id, c.id, a.id, e.id, b.id]),  # already there
        ]
        for id_, rank, want in cases:
            self.clock.advance(HALF_HOUR)
            got = self.svc.move_item(self.owner, id_, rank)
            self.assertEqual(got.rank, rank)
            self.assertEqual(self.order(), want, f"after moving {id_} to {rank}")
        self.assertEqual(self.get(d.id).updated_at, START + HALF_HOUR)
        self.assertEqual(self.get(b.id).updated_at, START, "an item moved aside keeps its updated_at")

    def test_move_item_errors(self) -> None:
        a, b, _ = self.item("A"), self.item("B"), self.item("C")
        for rank in (0, -1, 4):
            with self.subTest(rank=rank), self.assertInvalid("rank"):
                self.svc.move_item(self.owner, b.id, rank)
        with self.assertForbidden():
            self.svc.move_item(self.master, b.id, 1)
        self.svc.delete_item(self.owner, a.id)
        with self.assertConflict():
            self.svc.move_item(self.owner, a.id, 1)

    def test_ranks_are_per_product(self) -> None:
        self.item("A")
        blog = self.svc.create_product(self.owner, ProductInput("Blog"))
        from scrum.service import ItemInput

        self.assertEqual(self.svc.create_item(self.owner, blog.id, ItemInput(title="Posts")).rank, 1)


def ranked(n: int) -> list[Item]:
    return [Item(id=i, product_id=1, title=str(i), rank=i) for i in range(1, n + 1)]


class RankingHelpersTest(ServiceTestCase):
    def test_lift_to_top(self) -> None:
        got = lift_to_top(ranked(3), lambda it: it.id == 3)
        self.assertEqual([it.id for it in got], [3, 1, 2])
        self.assertEqual([it.rank for it in got], [1, 2, 3])

    def test_lift_nothing(self) -> None:
        got = lift_to_top(ranked(3), lambda it: False)
        self.assertEqual([(it.id, it.rank) for it in got], [(1, 1), (2, 2), (3, 3)])

    def test_close_gap(self) -> None:
        items = ranked(4)
        del items[1]
        changed = close_gap(items, 2)
        self.assertEqual([it.id for it in changed], [3, 4])
        self.assertEqual([it.rank for it in items], [1, 2, 3])


class ListItemsTest(ServiceTestCase):
    def test_filters(self) -> None:
        cart = self.item("Cart", 3, description="Keep what the shopper picked", labels=["ui", "checkout"])
        pay = self.item("Payment", 3, description="Card and invoice", labels=["checkout"])
        search = self.item("Search", 3, description="Find products by name", labels=["ui"])
        gone = self.item("Wishlist", 3, labels=["ui"])
        self.svc.delete_item(self.owner, gone.id)
        self.status(pay, "ready")
        self.svc.move_item(self.owner, search.id, 1)

        cases = [
            ("all, by rank", ItemQuery(), [search.id, cart.id, pay.id]),
            ("by status", ItemQuery(status="new"), [search.id, cart.id]),
            ("removed", ItemQuery(status="removed"), [gone.id]),
            ("by label", ItemQuery(label=" UI"), [search.id, cart.id]),
            ("by text in title", ItemQuery(q="pay"), [pay.id]),
            ("by text in description", ItemQuery(q="SHOPPER"), [cart.id]),
            ("label and status", ItemQuery(label="checkout", status="ready"), [pay.id]),
            ("nothing", ItemQuery(q="refund"), []),
        ]
        for name, query, want in cases:
            with self.subTest(name):
                p = self.svc.list_items(self.viewer, self.product.id, query)
                self.assertEqual([it.id for it in p.items], want)
                self.assertEqual((p.total, p.limit), (len(want), DEFAULT_LIMIT))

    def test_pages(self) -> None:
        ids = [self.item(t).id for t in "ABCDE"]
        cases = [(2, 0, ids[0:2]), (2, 2, ids[2:4]), (2, 4, ids[4:5]), (10, 1, ids[1:5])]
        for limit, offset, want in cases:
            with self.subTest(limit=limit, offset=offset):
                p = self.svc.list_items(self.viewer, self.product.id, ItemQuery(limit=limit, offset=offset))
                self.assertEqual([it.id for it in p.items], want)
                self.assertEqual((p.total, p.limit, p.offset), (5, limit, offset))

    def test_bad_queries(self) -> None:
        for field, query in [
            ("status", ItemQuery(status="doing")),
            ("limit", ItemQuery(limit=201)),
            ("limit", ItemQuery(limit=-1)),
            ("offset", ItemQuery(offset=-1)),
        ]:
            with self.subTest(field=field), self.assertInvalid(field):
                self.svc.list_items(self.viewer, self.product.id, query)

    def test_page_helper(self) -> None:
        self.assertEqual(page([1, 2, 3, 4], 1, 2), [2, 3])
        self.assertEqual(page([1, 2, 3, 4], 2, 10), [3, 4])
        self.assertEqual(page([], 0, 5), [])


class ChangeStatusTest(ServiceTestCase):
    def test_full_cycle(self) -> None:
        it = self.ready("Cart", 3)
        self.started(it)
        self.clock.advance(timedelta(hours=1))
        self.status(it, "in_progress")
        self.status(it, "done")
        self.status(it, "in_progress")  # reopened
        moves = [(c.from_, c.to) for c in self.store.changes(it.id)]
        self.assertEqual(
            moves, [("new", "ready"), ("ready", "in_progress"), ("in_progress", "done"), ("done", "in_progress")]
        )
        self.assertEqual(self.store.changes(it.id)[1].at, START + timedelta(hours=1))
        self.assertEqual(self.get(it.id).status, Status.IN_PROGRESS)

    def test_conflicts(self) -> None:
        story = self.item("Cart")
        with self.assertConflict():
            self.status(story, "ready")  # not estimated
        ready = self.ready("Pay", 2)
        with self.assertConflict():
            self.status(ready, "ready")  # already ready
        with self.assertConflict():
            self.status(ready, "in_progress")  # in no sprint
        with self.assertConflict():
            self.status(ready, "done")  # not in progress
        sp = self.sprint()
        self.svc.add_to_sprint(self.master, sp.id, ready.id)
        with self.assertConflict():
            self.status(ready, "in_progress")  # the sprint is not active

    def test_unknown_status(self) -> None:
        with self.assertInvalid("status"):
            self.status(self.item("Cart"), "doing")

    def test_roles(self) -> None:
        it = self.item("Cart", kind="chore")
        with self.assertForbidden():
            self.svc.change_status(self.viewer, it.id, "ready")
        with self.assertForbidden():
            self.svc.change_status(self.master, it.id, "removed")
        self.assertEqual(self.svc.change_status(self.master, it.id, "ready").status, "ready")

    def test_remove(self) -> None:
        a, b, c = self.ready("A", 2), self.ready("B", 3), self.ready("C", 5)
        sp = self.sprint()
        self.svc.add_to_sprint(self.master, sp.id, b.id)
        gone = self.svc.change_status(self.owner, b.id, "removed")
        self.assertEqual((gone.status, gone.rank, gone.sprint_id), ("removed", 0, 0))
        self.assertEqual(self.order(), [a.id, c.id])
        self.assertEqual(self.get(c.id).rank, 2)
        self.assertEqual(self.svc.sprint_items(self.viewer, sp.id), [])
        with self.assertConflict():
            self.svc.change_status(self.owner, b.id, "ready")

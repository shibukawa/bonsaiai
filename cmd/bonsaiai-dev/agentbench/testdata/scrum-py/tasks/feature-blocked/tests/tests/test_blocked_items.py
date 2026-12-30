"""Blocked items: the fields, the rule and the filter."""

from typing import Any

from scrum.api.errors import CODE_CONFLICT, CODE_FORBIDDEN, CODE_INVALID
from tests.support import DEV, OWNER, VIEWER, ApiTestCase


class BlockedTestCase(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.shop = self.ts.product("Shop")

    def assertBlocked(self, it: dict[str, Any], blocked: bool, reason: str) -> None:
        self.assertIn("blocked", it, f"no blocked in {it}")
        self.assertIn("blocked_reason", it, f"no blocked_reason in {it}")
        self.assertEqual((it["blocked"], it["blocked_reason"]), (blocked, reason))

    def patch(self, item_id: int, body: dict[str, Any], role: str = OWNER) -> Any:
        return self.ts.as_(role, "PATCH", f"/api/items/{item_id}", body)

    def get(self, item_id: int) -> dict[str, Any]:
        resp = self.ts.as_(VIEWER, "GET", f"/api/items/{item_id}")
        self.assertStatus(resp, 200)
        return resp.json()


class BlockingAnItemTest(BlockedTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.it = self.ts.item(self.shop["id"], title="Pay by card", points=5)

    def block(self) -> None:
        self.assertStatus(self.patch(self.it["id"], {"blocked": True, "blocked_reason": "  Waiting for the keys "}), 200)

    def test_a_new_item_is_not_blocked(self) -> None:
        self.assertBlocked(self.ts.item(self.shop["id"], title="Other"), False, "")
        self.assertBlocked(self.get(self.it["id"]), False, "")

    def test_block_with_a_reason(self) -> None:
        resp = self.patch(self.it["id"], {"blocked": True, "blocked_reason": "  Waiting for the keys "})
        self.assertStatus(resp, 200)
        self.assertBlocked(resp.json(), True, "Waiting for the keys")
        got = self.get(self.it["id"])
        self.assertBlocked(got, True, "Waiting for the keys")
        self.assertEqual((got["title"], got["points"]), ("Pay by card", 5))

    def test_the_backlog_shows_it(self) -> None:
        self.block()
        items = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop['id']}/items").json()["items"]
        self.assertBlocked(items[0], True, "Waiting for the keys")

    def test_other_fields_keep_it_blocked(self) -> None:
        self.block()
        resp = self.patch(self.it["id"], {"title": "Pay by card or bank"})
        self.assertStatus(resp, 200)
        self.assertBlocked(resp.json(), True, "Waiting for the keys")

    def test_changing_the_reason_keeps_it_blocked(self) -> None:
        self.block()
        resp = self.patch(self.it["id"], {"blocked_reason": "Waiting for legal"})
        self.assertStatus(resp, 200)
        self.assertBlocked(resp.json(), True, "Waiting for legal")

    def test_unblocking_clears_the_reason(self) -> None:
        self.block()
        resp = self.patch(self.it["id"], {"blocked": False})
        self.assertStatus(resp, 200)
        self.assertBlocked(resp.json(), False, "")
        self.assertBlocked(self.get(self.it["id"]), False, "")

    def test_a_reason_too_long(self) -> None:
        self.assertError(self.patch(self.it["id"], {"blocked": True, "blocked_reason": "x" * 201}), 422, CODE_INVALID)
        self.assertBlocked(self.get(self.it["id"]), False, "")

    def test_a_reason_of_200_characters(self) -> None:
        self.assertStatus(self.patch(self.it["id"], {"blocked": True, "blocked_reason": "x" * 200}), 200)

    def test_blocked_must_be_a_boolean(self) -> None:
        self.assertError(self.patch(self.it["id"], {"blocked": "yes"}), 422, CODE_INVALID)

    def test_a_developer_may_not_block(self) -> None:
        self.assertError(self.patch(self.it["id"], {"blocked": True}, DEV), 403, CODE_FORBIDDEN)
        self.assertBlocked(self.get(self.it["id"]), False, "")


class BlockedItemCannotBeDoneTest(BlockedTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        sp = ts.sprint(self.shop["id"], "S1", 20)
        self.a = ts.ready_item(self.shop["id"], "A", 3)
        ts.plan(sp["id"], self.a["id"])
        ts.sprint_action(sp["id"], "start")
        ts.set_status(self.a["id"], "in_progress")
        self.assertStatus(self.patch(self.a["id"], {"blocked": True, "blocked_reason": "Needs a decision"}), 200)

    def test_blocked_item_cannot_be_done(self) -> None:
        resp = self.ts.as_(DEV, "POST", f"/api/items/{self.a['id']}/status", {"status": "done"})
        self.assertError(resp, 409, CODE_CONFLICT)
        self.assertEqual(self.get(self.a["id"])["status"], "in_progress")

    def test_unblocked_item_can_be_done(self) -> None:
        self.assertStatus(self.patch(self.a["id"], {"blocked": False}), 200)
        self.assertEqual(self.ts.set_status(self.a["id"], "done")["status"], "done")

    def test_other_moves_are_not_affected(self) -> None:
        b = self.ts.item(self.shop["id"], title="B", points=2)
        self.assertStatus(self.patch(b["id"], {"blocked": True}), 200)
        self.assertEqual(self.ts.set_status(b["id"], "ready")["status"], "ready")


class BacklogBlockedFilterTest(BlockedTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        self.a = ts.item(self.shop["id"], title="A", labels=["ui"])["id"]
        self.b = ts.item(self.shop["id"], title="B", points=3)["id"]
        self.c = ts.item(self.shop["id"], title="C", labels=["ui"])["id"]
        self.d = ts.item(self.shop["id"], title="D")["id"]
        for it in (self.b, self.c):
            self.assertStatus(self.patch(it, {"blocked": True}), 200)
        ts.set_status(self.b, "ready")

    def ids(self, query: str) -> tuple[list[int], int]:
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop['id']}/items{query}")
        self.assertStatus(resp, 200)
        page = resp.json()
        return [it["id"] for it in page["items"]], page["total"]

    def test_without_the_filter(self) -> None:
        self.assertEqual(self.ids(""), ([self.a, self.b, self.c, self.d], 4))

    def test_blocked_only(self) -> None:
        self.assertEqual(self.ids("?blocked=true"), ([self.b, self.c], 2))

    def test_not_blocked_only(self) -> None:
        self.assertEqual(self.ids("?blocked=false"), ([self.a, self.d], 2))

    def test_with_a_label(self) -> None:
        self.assertEqual(self.ids("?blocked=true&label=ui"), ([self.c], 1))

    def test_with_a_status(self) -> None:
        self.assertEqual(self.ids("?blocked=true&status=ready"), ([self.b], 1))

    def test_pages_count_what_the_filter_keeps(self) -> None:
        self.assertEqual(self.ids("?blocked=false&limit=1&offset=1"), ([self.d], 2))

    def test_a_bad_value(self) -> None:
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop['id']}/items?blocked=maybe")
        self.assertError(resp, 422, CODE_INVALID)

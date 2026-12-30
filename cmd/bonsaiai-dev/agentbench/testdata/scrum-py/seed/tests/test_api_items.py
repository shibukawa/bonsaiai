"""The API of backlog items."""

from datetime import timedelta

from scrum.api.errors import CODE_BAD_REQUEST, CODE_CONFLICT, CODE_FORBIDDEN, CODE_INVALID, CODE_NOT_FOUND
from scrum.model import parse_time
from tests.support import DEV, MASTER, OWNER, VIEWER, ApiTestCase


class CreateItemTest(ApiTestCase):
    def test_create_and_get_item(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        first = ts.item(shop["id"], title="Cart")
        second = ts.item(
            shop["id"],
            title="Crash on checkout",
            kind="bug",
            points=3,
            labels=["Checkout"],
            assignee_id=ts.users[DEV].id,
        )
        self.assertEqual((first["rank"], second["rank"]), (1, 2))
        self.assertEqual((first["kind"], first["status"]), ("story", "new"))
        self.assertEqual(second["labels"], ["checkout"])
        self.assertEqual(second["assignee_id"], ts.users[DEV].id)

        resp = ts.as_(VIEWER, "GET", f"/api/items/{second['id']}")
        self.assertStatus(resp, 200)
        got = resp.json()
        self.assertEqual((got["title"], got["product_id"]), ("Crash on checkout", shop["id"]))
        self.assertIn('"labels": [', resp.text)
        self.assertIn('"sprint_id": 0', resp.text)
        self.assertIn('"labels": []', ts.as_(VIEWER, "GET", f"/api/items/{first['id']}").text)

    def test_create_item_errors(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        path = f"/api/products/{shop['id']}/items"
        cases = [
            (OWNER, {"title": ""}, 422, "title"),
            (OWNER, {"title": "x", "points": 4}, 422, "points"),
            (OWNER, {"title": "x", "points": "five"}, 422, "points"),
            (OWNER, {"title": "x", "points": 2.5}, 422, "points"),
            (OWNER, {"title": "x", "kind": "epic"}, 422, "kind"),
            (OWNER, {"title": "x", "labels": "ui"}, 422, "labels"),
            (OWNER, {"title": "x", "labels": ["no spaces"]}, 422, "labels"),
            (OWNER, {"title": "x", "assignee_id": 99}, 422, "assignee_id"),
            (OWNER, {"title": "x", "assignee_id": self.ts.users[VIEWER].id}, 422, "assignee_id"),
            (OWNER, {"title": "x", "status": "done"}, 400, None),
            (OWNER, '{"title": ', 400, None),
            (OWNER, "[1, 2]", 400, None),
            (DEV, {"title": "x"}, 403, None),
        ]
        for role, body, status, field in cases:
            with self.subTest(body=body):
                resp = ts.as_(role, "POST", path, body)
                self.assertStatus(resp, status)
                self.assertEqual(resp.json()["error"].get("field"), field)
        self.assertError(ts.as_(OWNER, "POST", "/api/products/999/items", {"title": "x"}), 404, CODE_NOT_FOUND)


class UpdateItemTest(ApiTestCase):
    def test_update_item(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        it = ts.item(shop["id"], title="Cart", labels=["ui"])
        path = f"/api/items/{it['id']}"

        ts.clock.advance(timedelta(minutes=1))
        resp = ts.as_(OWNER, "PATCH", path, {"points": 8, "description": "Keep picks"})
        self.assertStatus(resp, 200)
        got = resp.json()
        self.assertEqual(
            (got["points"], got["description"], got["title"], got["labels"]), (8, "Keep picks", "Cart", ["ui"])
        )
        self.assertGreater(parse_time(got["updated_at"]), parse_time(got["created_at"]))
        self.assertError(ts.as_(DEV, "PATCH", path, {"title": "x"}), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(OWNER, "PATCH", path, {"rank": 1}), 400, CODE_BAD_REQUEST)

        ts.set_status(it["id"], "ready")
        self.assertError(ts.as_(OWNER, "PATCH", path, {"points": 0}), 409, CODE_CONFLICT)

    def test_points_of_a_planned_item_stay_within_the_capacity(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 8)
        it = ts.ready_item(shop["id"], "Cart", 5)
        ts.plan(sp["id"], it["id"])
        self.assertError(ts.as_(OWNER, "PATCH", f"/api/items/{it['id']}", {"points": 13}), 409, CODE_CONFLICT)
        self.assertStatus(ts.as_(OWNER, "PATCH", f"/api/items/{it['id']}", {"points": 8}), 200)


class ListItemsTest(ApiTestCase):
    def test_list_items(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        cart = ts.item(shop["id"], title="Cart", labels=["ui"])
        pay = ts.item(shop["id"], title="Payment", points=5, description="Cards first")
        search = ts.item(shop["id"], title="Search", labels=["ui"])
        ts.item(ts.product("Blog")["id"], title="Posts")
        ts.set_status(pay["id"], "ready")

        cases = {
            "": [cart["id"], pay["id"], search["id"]],
            "?status=ready": [pay["id"]],
            "?label=ui": [cart["id"], search["id"]],
            "?q=cards": [pay["id"]],
            "?q=CART&label=ui": [cart["id"]],
            "?limit=2": [cart["id"], pay["id"]],
            "?limit=2&offset=2": [search["id"]],
            "?offset=1": [pay["id"], search["id"]],
        }
        for query, want in cases.items():
            with self.subTest(query=query):
                resp = ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/items{query}")
                self.assertStatus(resp, 200)
                self.assertEqual([it["id"] for it in resp.json()["items"]], want)

    def test_page_fields(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        for title in ("A", "B", "C"):
            ts.item(shop["id"], title=title)
        page = ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/items?limit=1&offset=1").json()
        self.assertEqual((page["total"], page["limit"], page["offset"]), (3, 1, 1))

    def test_bad_parameters(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        for query in ("?status=doing", "?limit=x", "?limit=1000", "?limit=-1", "?offset=-1"):
            with self.subTest(query=query):
                self.assertError(ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/items{query}"), 422, CODE_INVALID)
        self.assertError(ts.as_(VIEWER, "GET", "/api/products/999/items"), 404, CODE_NOT_FOUND)


class MoveItemTest(ApiTestCase):
    def test_move_item_up(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        a, b, c, d = (ts.item(shop["id"], title=t)["id"] for t in "ABCD")

        resp = ts.as_(OWNER, "POST", f"/api/items/{c}/move", {"rank": 1})
        self.assertStatus(resp, 200)
        self.assertEqual(resp.json()["rank"], 1)
        self.assertEqual(ts.backlog(shop["id"]), [c, a, b, d])

        self.assertStatus(ts.as_(OWNER, "POST", f"/api/items/{d}/move", {"rank": 3}), 200)
        self.assertEqual(ts.backlog(shop["id"]), [c, a, d, b])

    def test_move_item_errors(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        a = ts.item(shop["id"], title="A")["id"]
        ts.item(shop["id"], title="B")
        path = f"/api/items/{a}/move"
        self.assertError(ts.as_(OWNER, "POST", path, {"rank": 0}), 422, CODE_INVALID)
        self.assertError(ts.as_(OWNER, "POST", path, {"rank": 3}), 422, CODE_INVALID)
        self.assertError(ts.as_(OWNER, "POST", path, {"rank": "top"}), 422, CODE_INVALID)
        self.assertError(ts.as_(MASTER, "POST", path, {"rank": 1}), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(OWNER, "POST", "/api/items/999/move", {"rank": 1}), 404, CODE_NOT_FOUND)


class ItemStatusTest(ApiTestCase):
    def test_item_status(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 20)
        story = ts.ready_item(shop["id"], "Cart", 5)
        unestimated = ts.item(shop["id"], title="Search")

        def path(id_: int) -> str:
            return f"/api/items/{id_}/status"

        self.assertError(ts.as_(DEV, "POST", path(story["id"]), {"status": "in_progress"}), 409, CODE_CONFLICT)
        ts.plan(sp["id"], story["id"])
        ts.sprint_action(sp["id"], "start")
        self.assertEqual(ts.set_status(story["id"], "in_progress")["status"], "in_progress")
        ts.set_status(story["id"], "done")

        u = unestimated["id"]
        self.assertError(ts.as_(DEV, "POST", path(u), {"status": "ready"}), 409, CODE_CONFLICT)
        self.assertError(ts.as_(DEV, "POST", path(u), {"status": "doing"}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "POST", path(u), {}), 422, CODE_INVALID)
        self.assertError(ts.as_(VIEWER, "POST", path(u), {"status": "ready"}), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(DEV, "POST", path(u), {"status": "removed"}), 403, CODE_FORBIDDEN)

        resp = ts.as_(OWNER, "POST", path(u), {"status": "removed"})
        self.assertStatus(resp, 200)
        self.assertEqual((resp.json()["status"], resp.json()["rank"]), ("removed", 0))

    def test_a_bug_needs_no_estimate(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        bug = ts.item(shop["id"], title="Crash", kind="bug")
        self.assertEqual(ts.set_status(bug["id"], "ready")["status"], "ready")


class DeleteItemTest(ApiTestCase):
    def test_delete_item(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        a, b, c = (ts.item(shop["id"], title=t)["id"] for t in "ABC")
        self.assertError(ts.as_(MASTER, "DELETE", f"/api/items/{b}"), 403, CODE_FORBIDDEN)
        self.assertStatus(ts.as_(OWNER, "DELETE", f"/api/items/{b}"), 204)
        self.assertEqual(ts.backlog(shop["id"]), [a, c])
        removed = ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/items?status=removed").json()["items"]
        self.assertEqual([it["id"] for it in removed], [b])
        self.assertError(ts.as_(OWNER, "DELETE", f"/api/items/{b}"), 409, CODE_CONFLICT)
        self.assertError(ts.as_(OWNER, "PATCH", f"/api/items/{b}", {"title": "Back"}), 409, CODE_CONFLICT)

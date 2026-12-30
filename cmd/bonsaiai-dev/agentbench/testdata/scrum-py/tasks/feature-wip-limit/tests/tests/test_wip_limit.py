"""A product's WIP limit: the field and the rule."""

from typing import Any

from scrum.api.errors import CODE_CONFLICT, CODE_INVALID
from tests.support import DEV, OWNER, VIEWER, ApiTestCase


class ProductWIPLimitFieldTest(ApiTestCase):
    def create(self, body: dict[str, Any]) -> Any:
        return self.ts.as_(OWNER, "POST", "/api/products", body)

    def shop(self) -> dict[str, Any]:
        resp = self.create({"name": "Shop", "wip_limit": 2})
        self.assertStatus(resp, 201)
        return resp.json()

    def test_create_with_a_limit(self) -> None:
        p = self.shop()
        self.assertEqual(p.get("wip_limit"), 2, p)
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{p['id']}")
        self.assertStatus(resp, 200)
        self.assertEqual(resp.json().get("wip_limit"), 2)

    def test_the_default_is_no_limit(self) -> None:
        resp = self.create({"name": "Blog"})
        self.assertStatus(resp, 201)
        self.assertEqual(resp.json().get("wip_limit"), 0, resp.text)

    def test_change_the_limit(self) -> None:
        p = self.shop()
        resp = self.ts.as_(OWNER, "PATCH", f"/api/products/{p['id']}", {"wip_limit": 3})
        self.assertStatus(resp, 200)
        self.assertEqual(resp.json().get("wip_limit"), 3)

    def test_other_changes_keep_the_limit(self) -> None:
        p = self.shop()
        self.ts.product("Blog")
        resp = self.ts.as_(OWNER, "PATCH", f"/api/products/{p['id']}", {"name": "Shop 2"})
        self.assertStatus(resp, 200)
        self.assertEqual(resp.json().get("wip_limit"), 2)
        products = self.ts.as_(VIEWER, "GET", "/api/products").json()["products"]
        self.assertEqual([x.get("wip_limit") for x in products], [2, 0])

    def test_negative_on_create(self) -> None:
        self.assertError(self.create({"name": "X", "wip_limit": -1}), 422, CODE_INVALID)

    def test_negative_on_change(self) -> None:
        p = self.shop()
        resp = self.ts.as_(OWNER, "PATCH", f"/api/products/{p['id']}", {"wip_limit": -2})
        self.assertError(resp, 422, CODE_INVALID)


class WIPLimitStopsStartingWorkTest(ApiTestCase):
    def setup(self, limit: int, n: int) -> tuple[int, list[int]]:
        """Makes a product with the limit and n ready items in its active sprint."""
        ts = self.ts
        resp = ts.as_(OWNER, "POST", "/api/products", {"name": "Shop", "wip_limit": limit})
        self.assertStatus(resp, 201)
        shop = resp.json()["id"]
        sp = ts.sprint(shop, "S1", 40)
        items = []
        for i in range(n):
            it = ts.ready_item(shop, f"Story {i + 1}", 2)["id"]
            ts.plan(sp["id"], it)
            items.append(it)
        ts.sprint_action(sp["id"], "start")
        return shop, items

    def start(self, item_id: int) -> Any:
        return self.ts.as_(DEV, "POST", f"/api/items/{item_id}/status", {"status": "in_progress"})

    def test_at_the_limit(self) -> None:
        _, items = self.setup(2, 3)
        self.ts.set_status(items[0], "in_progress")
        self.ts.set_status(items[1], "in_progress")
        self.assertError(self.start(items[2]), 409, CODE_CONFLICT)
        self.assertEqual(self.ts.as_(VIEWER, "GET", f"/api/items/{items[2]}").json()["status"], "ready")

    def test_done_frees_a_place(self) -> None:
        _, items = self.setup(2, 3)
        self.ts.set_status(items[0], "in_progress")
        self.ts.set_status(items[1], "in_progress")
        self.ts.set_status(items[0], "done")
        self.assertStatus(self.start(items[2]), 200)

    def test_reopening_counts(self) -> None:
        _, items = self.setup(1, 2)
        self.ts.set_status(items[0], "in_progress")
        self.ts.set_status(items[0], "done")
        self.ts.set_status(items[1], "in_progress")
        self.assertError(self.start(items[0]), 409, CODE_CONFLICT)

    def test_raised_limit(self) -> None:
        shop, items = self.setup(1, 2)
        self.ts.set_status(items[0], "in_progress")
        self.assertError(self.start(items[1]), 409, CODE_CONFLICT)
        self.assertStatus(self.ts.as_(OWNER, "PATCH", f"/api/products/{shop}", {"wip_limit": 2}), 200)
        self.assertStatus(self.start(items[1]), 200)

    def test_no_limit(self) -> None:
        _, items = self.setup(0, 4)
        for it in items:
            self.assertStatus(self.start(it), 200)

    def test_other_products_do_not_count(self) -> None:
        _, items = self.setup(1, 1)
        ts = self.ts
        blog = ts.product("Blog")["id"]
        sp = ts.sprint(blog, "B1", 40)
        posts = []
        for i in range(2):
            it = ts.ready_item(blog, f"Post {i}", 2)["id"]
            ts.plan(sp["id"], it)
            posts.append(it)
        ts.sprint_action(sp["id"], "start")
        for it in posts:
            ts.set_status(it, "in_progress")
        self.assertStatus(self.start(items[0]), 200)

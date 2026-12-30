"""Pages of the backlog that start at or past its end."""

from tests.support import VIEWER, ApiTestCase


class BacklogPagePastTheEndTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.shop = self.ts.product("Shop")
        for title in "ABC":
            self.ts.item(self.shop["id"], title=title)

    def page(self, product_id: int, query: str, items: int, total: int, limit: int, offset: int) -> None:
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{product_id}/items{query}")
        self.assertStatus(resp, 200)
        page = resp.json()
        self.assertEqual(
            (len(page["items"]), page["total"], page["limit"], page["offset"]), (items, total, limit, offset), resp.text
        )

    def test_last_item(self) -> None:
        self.page(self.shop["id"], "?offset=2", 1, 3, 50, 2)

    def test_offset_at_the_end(self) -> None:
        self.page(self.shop["id"], "?offset=3", 0, 3, 50, 3)

    def test_offset_past_the_end_with_a_limit(self) -> None:
        self.page(self.shop["id"], "?limit=2&offset=4", 0, 3, 2, 4)

    def test_offset_far_past_the_end(self) -> None:
        self.page(self.shop["id"], "?offset=10", 0, 3, 50, 10)

    def test_empty_backlog(self) -> None:
        self.page(self.ts.product("Empty")["id"], "?offset=5", 0, 0, 50, 5)

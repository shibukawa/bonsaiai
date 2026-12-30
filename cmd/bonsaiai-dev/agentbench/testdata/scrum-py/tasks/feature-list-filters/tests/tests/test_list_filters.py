"""Filtering the backlog by assignee and by kind."""

from scrum.api.errors import CODE_INVALID
from tests.support import DEV, MASTER, OWNER, VIEWER, ApiTestCase


class BacklogByAssigneeAndKindTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        self.shop = ts.product("Shop")["id"]
        self.dev, self.master = ts.users[DEV].id, ts.users[MASTER].id
        item = lambda **f: ts.item(self.shop, **f)["id"]  # noqa: E731
        self.cart = item(title="Cart", assignee_id=self.dev, labels=["ui"])
        self.crash = item(title="Crash", kind="bug", assignee_id=self.dev)
        self.typo = item(title="Typo", kind="bug")
        self.upgrade = item(title="Upgrade Python", kind="chore", assignee_id=self.master)
        self.search = item(title="Search", assignee_id=self.dev, labels=["ui"])
        self.leak = item(title="Leak", kind="bug", assignee_id=self.master)
        ts.item(ts.product("Blog")["id"], title="Posts", kind="bug", assignee_id=self.dev)
        ts.set_status(self.crash, "ready")
        ts.set_status(self.upgrade, "ready")
        self.assertStatus(ts.as_(OWNER, "POST", f"/api/items/{self.leak}/move", {"rank": 1}), 200)

    def check(self, query: str, want: list[int], total: int) -> None:
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop}/items{query}")
        self.assertStatus(resp, 200)
        page = resp.json()
        self.assertEqual(([it["id"] for it in page["items"]], page["total"]), (want, total))

    def test_without_filters(self) -> None:
        self.check("", [self.leak, self.cart, self.crash, self.typo, self.upgrade, self.search], 6)

    def test_by_assignee(self) -> None:
        self.check(f"?assignee={self.dev}", [self.cart, self.crash, self.search], 3)
        self.check(f"?assignee={self.master}", [self.leak, self.upgrade], 2)

    def test_assignee_without_items(self) -> None:
        self.check(f"?assignee={self.ts.users[OWNER].id}", [], 0)

    def test_assignee_of_no_user(self) -> None:
        self.check("?assignee=999", [], 0)

    def test_by_kind(self) -> None:
        self.check("?kind=bug", [self.leak, self.crash, self.typo], 3)
        self.check("?kind=chore", [self.upgrade], 1)
        self.check("?kind=story", [self.cart, self.search], 2)

    def test_kind_and_assignee(self) -> None:
        self.check(f"?kind=bug&assignee={self.dev}", [self.crash], 1)

    def test_with_label_and_text(self) -> None:
        self.check(f"?kind=story&assignee={self.dev}&label=ui&q=sea", [self.search], 1)

    def test_with_status(self) -> None:
        self.check("?kind=bug&status=new", [self.leak, self.typo], 2)
        self.check(f"?assignee={self.master}&status=ready", [self.upgrade], 1)

    def test_pages_count_what_the_filters_keep(self) -> None:
        self.check("?kind=bug&limit=1&offset=1", [self.crash], 3)

    def test_unknown_kind(self) -> None:
        for query in ("?kind=epic", "?kind=Bug"):
            resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop}/items{query}")
            self.assertEqual(resp.status, 422, f"{query}: {resp.text}")
            self.assertError(resp, 422, CODE_INVALID)

    def test_assignee_not_a_number(self) -> None:
        for query in ("?assignee=dana", "?kind=bug&assignee=x"):
            resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop}/items{query}")
            self.assertEqual(resp.status, 422, f"{query}: {resp.text}")
            self.assertError(resp, 422, CODE_INVALID)

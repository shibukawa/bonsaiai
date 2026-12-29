"""Exporting a backlog as CSV."""

import csv
import io

from scrum.api.errors import CODE_INVALID, CODE_NOT_FOUND, CODE_UNAUTHORIZED
from tests.support import DEV, OWNER, VIEWER, ApiTestCase

HEADER = ["id", "rank", "title", "kind", "status", "points", "sprint_id"]


class ExportBacklogCSVTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        self.shop = ts.product("Shop")
        self.cart = ts.item(self.shop["id"], title="Cart", labels=["ui"])
        self.crash = ts.item(self.shop["id"], title='Crash on "save", sometimes', kind="bug")
        self.pay = ts.ready_item(self.shop["id"], "Pay", 5)
        self.chore = ts.item(self.shop["id"], title="Upgrade Python", kind="chore", points=2)
        self.sp = ts.sprint(self.shop["id"], "S1", 20)
        ts.plan(self.sp["id"], self.pay["id"])
        self.assertStatus(ts.as_(OWNER, "POST", f"/api/items/{self.pay['id']}/move", {"rank": 1}), 200)
        self.path = f"/api/products/{self.shop['id']}/items.csv"

    def rows(self, role: str, path: str) -> list[list[str]]:
        """Reads a CSV export, checking its status, type and header."""
        resp = self.ts.as_(role, "GET", path)
        self.assertStatus(resp, 200)
        self.assertTrue(resp.header("Content-Type").startswith("text/csv"), resp.header("Content-Type"))
        rows = list(csv.reader(io.StringIO(resp.text, newline="")))
        self.assertTrue(rows, "no header line")
        self.assertEqual(rows[0], HEADER)
        return rows[1:]

    def test_backlog(self) -> None:
        def row(it: dict, rank: int, status: str, points: int, sprint: int) -> list[str]:
            return [str(it["id"]), str(rank), it["title"], it["kind"], status, str(points), str(sprint)]

        self.assertEqual(
            self.rows(VIEWER, self.path),
            [
                row(self.pay, 1, "ready", 5, self.sp["id"]),
                row(self.cart, 2, "new", 0, 0),
                row(self.crash, 3, "new", 0, 0),
                row(self.chore, 4, "new", 2, 0),
            ],
        )

    def test_quoting(self) -> None:
        self.assertIn('"Crash on ""save"", sometimes"', self.ts.as_(VIEWER, "GET", self.path).text)

    def test_filters(self) -> None:
        cases = {
            "?status=ready": [self.pay],
            "?label=ui": [self.cart],
            "?q=crash": [self.crash],
            "?limit=2": [self.pay, self.cart],
            "?limit=2&offset=2": [self.crash, self.chore],
            "?status=done": [],
        }
        for query, want in cases.items():
            got = [int(r[0]) for r in self.rows(DEV, self.path + query)]
            self.assertEqual(got, [it["id"] for it in want], query)

    def test_empty_product(self) -> None:
        blog = self.ts.product("Blog")
        self.assertEqual(self.rows(OWNER, f"/api/products/{blog['id']}/items.csv"), [])

    def test_without_a_token(self) -> None:
        self.assertError(self.ts.do("", "GET", self.path), 401, CODE_UNAUTHORIZED)

    def test_errors(self) -> None:
        self.assertError(self.ts.as_(VIEWER, "GET", "/api/products/999/items.csv"), 404, CODE_NOT_FOUND)
        self.assertError(self.ts.as_(VIEWER, "GET", self.path + "?status=doing"), 422, CODE_INVALID)
        self.assertError(self.ts.as_(VIEWER, "GET", self.path + "?limit=x"), 422, CODE_INVALID)

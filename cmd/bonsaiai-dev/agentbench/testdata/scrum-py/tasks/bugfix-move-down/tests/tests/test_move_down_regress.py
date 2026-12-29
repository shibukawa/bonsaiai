"""Moving items down the backlog."""

from tests.support import OWNER, VIEWER, ApiTestCase

STEPS = [
    ("A", 3, ["B", "C", "A", "D", "E"]),
    ("B", 5, ["C", "A", "D", "E", "B"]),
    ("C", 2, ["A", "C", "D", "E", "B"]),
    ("D", 4, ["A", "C", "E", "D", "B"]),
]


class MoveItemDownTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.shop = self.ts.product("Shop")
        self.ids = {t: self.ts.item(self.shop["id"], title=t)["id"] for t in "ABCDE"}

    def backlog(self) -> tuple[list[str], list[int]]:
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop['id']}/items")
        self.assertStatus(resp, 200)
        items = resp.json()["items"]
        return [it["title"] for it in items], [it["rank"] for it in items]

    def run_steps(self, n: int) -> None:
        """Makes the first n moves, checking each."""
        for title, rank, want in STEPS[:n]:
            resp = self.ts.as_(OWNER, "POST", f"/api/items/{self.ids[title]}/move", {"rank": rank})
            self.assertStatus(resp, 200)
            self.assertEqual(resp.json()["rank"], rank, f"{title} moved to the wrong rank")
            names, ranks = self.backlog()
            self.assertEqual(names, want, f"backlog after moving {title} to {rank}")
            self.assertEqual(ranks, [1, 2, 3, 4, 5], f"ranks after moving {title} to {rank}")

    def test_move_the_top_item_to_rank_3(self) -> None:
        self.run_steps(1)

    def test_move_an_item_to_the_bottom(self) -> None:
        self.run_steps(2)

    def test_move_an_item_down_by_one_place(self) -> None:
        self.run_steps(3)

    def test_move_down_after_several_moves(self) -> None:
        self.run_steps(4)

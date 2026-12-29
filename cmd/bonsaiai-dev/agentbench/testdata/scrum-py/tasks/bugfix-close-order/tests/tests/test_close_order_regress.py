"""The order in which unfinished items come back from a closed sprint."""

from tests.support import VIEWER, ApiTestCase


class ClosedSprintOrderTest(ApiTestCase):
    def close_with(self, backlog: str, planned: str, done: str) -> list[str]:
        """Makes a backlog of ready items, plans some into a sprint, finishes some, closes the
        sprint and returns the backlog's titles."""
        ts = self.ts
        shop = ts.product("Shop")
        ids = {title: ts.ready_item(shop["id"], title, 2)["id"] for title in backlog}
        sp = ts.sprint(shop["id"], "S1", 40)
        for title in planned:
            ts.plan(sp["id"], ids[title])
        ts.sprint_action(sp["id"], "start")
        ts.set_status(ids[planned[0]], "in_progress")
        for title in done:
            if title != planned[0]:
                ts.set_status(ids[title], "in_progress")
            ts.set_status(ids[title], "done")
        ts.sprint_action(sp["id"], "close")
        resp = ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/items")
        self.assertStatus(resp, 200)
        items = resp.json()["items"]
        self.assertEqual([it["rank"] for it in items], list(range(1, len(items) + 1)))
        return [it["title"] for it in items]

    def test_two_left_over(self) -> None:
        self.assertEqual(self.close_with("ABCD", "BCD", "D"), list("BCAD"))

    def test_three_left_over(self) -> None:
        self.assertEqual(self.close_with("ABCDE", "BDE", ""), list("BDEAC"))

    def test_started_and_ready_left_over(self) -> None:
        self.assertEqual(self.close_with("ABCDE", "ACE", "C"), list("AEBCD"))

    def test_one_left_over(self) -> None:
        self.assertEqual(self.close_with("ABCD", "CD", "C"), list("DABC"))

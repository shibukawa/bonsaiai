"""What a sprint's summary says was carried over."""

from tests.support import OWNER, VIEWER, ApiTestCase


class CarriedOverTestCase(ApiTestCase):
    def carried_over(self, sprint_id: int) -> list[int]:
        """Returns the carried_over of a sprint's summary, failing if it is missing."""
        resp = self.ts.as_(VIEWER, "GET", f"/api/sprints/{sprint_id}/summary")
        self.assertStatus(resp, 200)
        body = resp.json()
        self.assertIn("carried_over", body, resp.text)
        return body["carried_over"]


class SprintSummaryCarriedOverTest(CarriedOverTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        self.shop = ts.product("Shop")["id"]
        self.a, self.b, self.c, self.d, self.e = (
            ts.ready_item(self.shop, title, points)["id"] for title, points in zip("ABCDE", (3, 5, 2, 1, 8), strict=True)
        )
        self.sp = ts.sprint(self.shop, "S1", 30)["id"]
        for it in (self.e, self.b, self.d, self.a):
            ts.plan(self.sp, it)

    def run_sprint(self) -> None:
        ts = self.ts
        ts.sprint_action(self.sp, "start")
        ts.set_status(self.a, "in_progress")
        ts.set_status(self.a, "done")
        ts.set_status(self.e, "in_progress")

    def test_planned_sprint(self) -> None:
        self.assertEqual(self.carried_over(self.sp), [])

    def test_active_sprint(self) -> None:
        self.run_sprint()
        self.assertEqual(self.carried_over(self.sp), [])

    def test_closed_sprint(self) -> None:
        self.run_sprint()
        self.ts.sprint_action(self.sp, "close")
        want = [self.b, self.d, self.e]
        self.assertEqual(self.carried_over(self.sp), want)
        self.assertEqual(self.ts.backlog(self.shop)[:3], want)

    def test_kept_after_later_changes(self) -> None:
        ts = self.ts
        self.run_sprint()
        ts.sprint_action(self.sp, "close")
        self.assertStatus(ts.as_(OWNER, "POST", f"/api/items/{self.e}/move", {"rank": 1}), 200)
        nxt = ts.sprint(self.shop, "S2", 30)["id"]
        ts.plan(nxt, self.d)
        ts.plan(nxt, self.c)
        ts.sprint_action(nxt, "start")
        ts.set_status(self.d, "in_progress")
        ts.set_status(self.d, "done")
        self.assertEqual(self.carried_over(self.sp), [self.b, self.d, self.e])
        ts.sprint_action(nxt, "close")
        self.assertEqual(self.carried_over(nxt), [self.c])


class SprintSummaryNothingCarriedOverTest(CarriedOverTestCase):
    def test_everything_done(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")["id"]
        a = ts.ready_item(shop, "A", 3)["id"]
        ts.ready_item(shop, "Not planned", 5)
        sp = ts.sprint(shop, "S1", 30)["id"]
        ts.plan(sp, a)
        ts.sprint_action(sp, "start")
        ts.set_status(a, "in_progress")
        ts.set_status(a, "done")
        ts.sprint_action(sp, "close")
        self.assertEqual(self.carried_over(sp), [])

    def test_empty_sprint(self) -> None:
        ts = self.ts
        sp = ts.sprint(ts.product("Shop")["id"], "S1", 30)["id"]
        ts.sprint_action(sp, "start")
        ts.sprint_action(sp, "close")
        self.assertEqual(self.carried_over(sp), [])

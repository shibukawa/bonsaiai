"""The burndown of a sprint whose item was reopened."""

from tests.support import DAY, VIEWER, ApiTestCase


class BurndownAfterReopeningTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 20)
        a = ts.ready_item(shop["id"], "A", 8)["id"]
        b = ts.ready_item(shop["id"], "B", 5)["id"]
        ts.plan(sp["id"], a)
        ts.plan(sp["id"], b)
        ts.sprint_action(sp["id"], "start")

        ts.set_status(a, "in_progress")  # day 1
        ts.set_status(a, "done")
        ts.clock.advance(DAY)
        ts.set_status(a, "in_progress")  # day 2: reopened
        ts.clock.advance(DAY)
        ts.set_status(b, "in_progress")  # day 3
        ts.set_status(b, "done")
        ts.clock.advance(DAY)
        ts.set_status(a, "done")  # day 4: done again
        ts.clock.advance(DAY)
        ts.set_status(a, "in_progress")  # day 5: reopened once more

        resp = ts.as_(VIEWER, "GET", f"/api/sprints/{sp['id']}/burndown")
        self.assertStatus(resp, 200)
        self.days = resp.json()["days"]

    def test_day_1_done(self) -> None:
        self.assertEqual(self.days[0]["remaining"], 5)

    def test_day_2_reopened(self) -> None:
        self.assertEqual(self.days[1]["remaining"], 13)

    def test_day_3_the_other_done(self) -> None:
        self.assertEqual(self.days[2]["remaining"], 8)

    def test_day_4_done_again(self) -> None:
        self.assertEqual(self.days[3]["remaining"], 0)

    def test_day_5_reopened_once_more(self) -> None:
        self.assertEqual(self.days[4]["remaining"], 8)

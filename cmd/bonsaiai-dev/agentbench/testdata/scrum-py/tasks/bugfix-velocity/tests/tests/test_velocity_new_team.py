"""The velocity of a team that has closed fewer sprints than the window."""

from tests.support import DAY, VIEWER, ApiTestCase


class VelocityOfANewTeamTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.shop = self.ts.product("Shop")

    def velocity(self, query: str = "") -> dict:
        resp = self.ts.as_(VIEWER, "GET", f"/api/products/{self.shop['id']}/velocity{query}")
        self.assertStatus(resp, 200)
        return resp.json()

    def run_sprint(self, name: str, points: int) -> None:
        ts = self.ts
        sp = ts.sprint(self.shop["id"], name, 20)
        it = ts.ready_item(self.shop["id"], "story", points)
        ts.plan(sp["id"], it["id"])
        ts.sprint_action(sp["id"], "start")
        ts.set_status(it["id"], "in_progress")
        ts.set_status(it["id"], "done")
        ts.sprint_action(sp["id"], "close")
        ts.clock.advance(14 * DAY)

    def two_closed_and_one_active(self) -> None:
        self.run_sprint("Sprint 1", 8)
        self.run_sprint("Sprint 2", 5)
        # An active sprint does not count.
        ts = self.ts
        active = ts.sprint(self.shop["id"], "Sprint 3", 20)
        it = ts.ready_item(self.shop["id"], "story", 13)
        ts.plan(active["id"], it["id"])
        ts.sprint_action(active["id"], "start")

    def check(self, query: str, mean: float, sprints: int) -> None:
        self.two_closed_and_one_active()
        v = self.velocity(query)
        self.assertEqual((v["velocity"], len(v["sprints"])), (mean, sprints))

    def test_no_closed_sprint(self) -> None:
        v = self.velocity()
        self.assertEqual((v["velocity"], v["sprints"]), (0, []))

    def test_default_window(self) -> None:
        self.check("", 6.5, 2)

    def test_window_of_two(self) -> None:
        self.check("?sprints=2", 6.5, 2)

    def test_window_of_three(self) -> None:
        self.check("?sprints=3", 6.5, 2)

    def test_window_of_five(self) -> None:
        self.check("?sprints=5", 6.5, 2)

    def test_window_of_one(self) -> None:
        self.check("?sprints=1", 5, 1)

"""The API of sprints, their planning and their reports."""


from scrum.api.errors import CODE_CONFLICT, CODE_FORBIDDEN, CODE_INVALID, CODE_NOT_FOUND
from tests.support import DAY, DEV, MASTER, OWNER, VIEWER, ApiTestCase


class CreateSprintTest(ApiTestCase):
    def test_create_sprint(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        path = f"/api/products/{shop['id']}/sprints"
        resp = ts.as_(
            MASTER,
            "POST",
            path,
            {"name": "Sprint 1", "goal": "Checkout", "start": "2025-03-03", "end": "2025-03-14", "capacity": 21},
        )
        self.assertStatus(resp, 201)
        sp = resp.json()
        self.assertEqual((sp["state"], sp["start"], sp["end"]), ("planned", "2025-03-03", "2025-03-14"))

        resp = ts.as_(VIEWER, "GET", path)
        self.assertStatus(resp, 200)
        self.assertEqual([s["id"] for s in resp.json()["sprints"]], [sp["id"]])

    def test_create_sprint_errors(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        path = f"/api/products/{shop['id']}/sprints"
        cases = [
            ({"name": "S", "start": "03/03/2025", "end": "2025-03-14", "capacity": 5}, "start"),
            ({"name": "S", "start": "2025-03-03", "capacity": 5}, "end"),
            ({"name": "S", "start": "2025-03-03", "end": "2025-03-01", "capacity": 5}, "end"),
            ({"name": "S", "start": "2025-03-01", "end": "2025-04-30", "capacity": 5}, "end"),
            ({"name": "S", "start": "2025-03-03", "end": "2025-03-14"}, "capacity"),
            ({"start": "2025-03-03", "end": "2025-03-14", "capacity": 5}, "name"),
        ]
        for body, field in cases:
            with self.subTest(body=body):
                self.assertEqual(self.assertError(ts.as_(MASTER, "POST", path, body), 422, CODE_INVALID)["field"], field)
        self.assertError(ts.as_(DEV, "POST", path, {"name": "S"}), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(VIEWER, "GET", "/api/products/999/sprints"), 404, CODE_NOT_FOUND)


class PlanSprintTest(ApiTestCase):
    def test_plan_sprint(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 8)
        a = ts.ready_item(shop["id"], "A", 5)
        b = ts.ready_item(shop["id"], "B", 3)
        c = ts.ready_item(shop["id"], "C", 1)
        fresh = ts.item(shop["id"], title="New", points=2)
        ts.plan(sp["id"], b["id"])
        ts.plan(sp["id"], a["id"])

        items = f"/api/sprints/{sp['id']}/items"
        self.assertError(ts.as_(MASTER, "POST", items, {"item_id": c["id"]}), 409, CODE_CONFLICT)
        self.assertError(ts.as_(MASTER, "POST", items, {"item_id": fresh["id"]}), 409, CODE_CONFLICT)
        self.assertError(ts.as_(MASTER, "POST", items, {"item_id": a["id"]}), 409, CODE_CONFLICT)
        self.assertError(ts.as_(MASTER, "POST", items, {}), 422, CODE_INVALID)
        self.assertError(ts.as_(MASTER, "POST", items, {"item_id": 999}), 404, CODE_NOT_FOUND)
        self.assertError(ts.as_(DEV, "POST", items, {"item_id": c["id"]}), 403, CODE_FORBIDDEN)

        resp = ts.as_(VIEWER, "GET", f"/api/sprints/{sp['id']}")
        self.assertStatus(resp, 200)
        view = resp.json()
        self.assertEqual(view["name"], "S1")
        self.assertEqual(view["committed"], 8)
        self.assertEqual([it["id"] for it in view["items"]], [a["id"], b["id"]])

        self.assertStatus(ts.as_(MASTER, "DELETE", f"{items}/{b['id']}"), 204)
        self.assertError(ts.as_(MASTER, "DELETE", f"{items}/{b['id']}"), 409, CODE_CONFLICT)
        ts.plan(sp["id"], c["id"])

    def test_items_of_another_product(self) -> None:
        ts = self.ts
        sp = ts.sprint(ts.product("Shop")["id"], "S1", 8)
        post = ts.ready_item(ts.product("Blog")["id"], "Post", 2)
        self.assertError(ts.as_(MASTER, "POST", f"/api/sprints/{sp['id']}/items", {"item_id": post["id"]}), 409, CODE_CONFLICT)


class UpdateSprintTest(ApiTestCase):
    def test_update_sprint(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 10)
        ts.plan(sp["id"], ts.ready_item(shop["id"], "A", 8)["id"])
        path = f"/api/sprints/{sp['id']}"

        resp = ts.as_(MASTER, "PATCH", path, {"goal": "Pay", "end": "2025-03-07"})
        self.assertStatus(resp, 200)
        got = resp.json()
        self.assertEqual((got["goal"], got["end"], got["capacity"]), ("Pay", "2025-03-07", 10))
        self.assertError(ts.as_(MASTER, "PATCH", path, {"capacity": 5}), 409, CODE_CONFLICT)
        self.assertError(ts.as_(MASTER, "PATCH", path, {"start": "soon"}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "PATCH", path, {"goal": "x"}), 403, CODE_FORBIDDEN)


class SprintLifecycleTest(ApiTestCase):
    def test_sprint_lifecycle(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 20)
        nxt = ts.sprint(shop["id"], "S2", 20)
        top = ts.item(shop["id"], title="Top")
        done = ts.ready_item(shop["id"], "Done", 5)
        left = ts.ready_item(shop["id"], "Left", 3)
        ts.plan(sp["id"], done["id"])
        ts.plan(sp["id"], left["id"])

        self.assertEqual(ts.sprint_action(sp["id"], "start")["state"], "active")
        self.assertError(ts.as_(MASTER, "POST", f"/api/sprints/{nxt['id']}/start"), 409, CODE_CONFLICT)
        self.assertError(ts.as_(MASTER, "POST", f"/api/sprints/{nxt['id']}/close"), 409, CODE_CONFLICT)
        self.assertError(ts.as_(DEV, "POST", f"/api/sprints/{sp['id']}/close"), 403, CODE_FORBIDDEN)

        ts.set_status(done["id"], "in_progress")
        ts.set_status(done["id"], "done")
        ts.set_status(left["id"], "in_progress")

        closed = ts.sprint_action(sp["id"], "close")
        self.assertEqual(closed["state"], "closed")
        self.assertEqual([it["id"] for it in closed["items"]], [done["id"]])
        back = ts.as_(VIEWER, "GET", f"/api/items/{left['id']}").json()
        self.assertEqual((back["status"], back["sprint_id"], back["rank"]), ("ready", 0, 1))
        self.assertEqual(ts.backlog(shop["id"]), [left["id"], top["id"], done["id"]])
        self.assertError(ts.as_(MASTER, "PATCH", f"/api/sprints/{sp['id']}", {"goal": "x"}), 409, CODE_CONFLICT)
        ts.sprint_action(nxt["id"], "start")

    def test_a_product_with_an_active_sprint_cannot_be_deleted(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        sp = ts.sprint(shop["id"], "S1", 20)
        ts.sprint_action(sp["id"], "start")
        self.assertError(ts.as_(OWNER, "DELETE", f"/api/products/{shop['id']}"), 409, CODE_CONFLICT)


class BurndownAndSummaryTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        ts = self.ts
        shop = ts.product("Shop")
        self.sp = ts.sprint(shop["id"], "S1", 20)
        a = ts.ready_item(shop["id"], "A", 8)
        b = ts.ready_item(shop["id"], "B", 5)
        ts.plan(self.sp["id"], a["id"])
        ts.plan(self.sp["id"], b["id"])
        ts.sprint_action(self.sp["id"], "start")
        ts.set_status(a["id"], "in_progress")
        ts.clock.advance(DAY)
        ts.set_status(a["id"], "done")
        ts.clock.advance(DAY)

    def test_burndown(self) -> None:
        resp = self.ts.as_(VIEWER, "GET", f"/api/sprints/{self.sp['id']}/burndown")
        self.assertStatus(resp, 200)
        bd = resp.json()
        self.assertEqual(bd["total"], 13)
        self.assertEqual(len(bd["days"]), 10)
        self.assertEqual([d["remaining"] for d in bd["days"][:3]], [13, 5, 5])
        self.assertIsNone(bd["days"][3]["remaining"], "a day still to come has remaining points")
        self.assertEqual(bd["days"][0]["date"], "2025-03-03")
        self.assertEqual((bd["days"][0]["ideal"], bd["days"][9]["ideal"]), (13, 0))

    def test_summary(self) -> None:
        resp = self.ts.as_(VIEWER, "GET", f"/api/sprints/{self.sp['id']}/summary")
        self.assertStatus(resp, 200)
        s = resp.json()
        self.assertEqual(
            (s["committed"], s["completed"], s["items_done"], s["items_total"], s["percent"]), (13, 8, 1, 2, 61)
        )
        self.assertEqual([it["title"] for it in s["items"]], ["A", "B"])

    def test_unknown_sprint(self) -> None:
        self.assertError(self.ts.as_(VIEWER, "GET", "/api/sprints/999/summary"), 404, CODE_NOT_FOUND)
        self.assertError(self.ts.as_(VIEWER, "GET", "/api/sprints/999/burndown"), 404, CODE_NOT_FOUND)


class VelocityTest(ApiTestCase):
    def test_velocity(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        for i, points in enumerate((13, 5, 8), start=1):
            sp = ts.sprint(shop["id"], f"Sprint {i}", 20)
            it = ts.ready_item(shop["id"], "story", points)
            ts.plan(sp["id"], it["id"])
            ts.sprint_action(sp["id"], "start")
            ts.set_status(it["id"], "in_progress")
            ts.set_status(it["id"], "done")
            ts.sprint_action(sp["id"], "close")
            ts.clock.advance(14 * DAY)

        cases = [("", 8.67, 3), ("?sprints=3", 8.67, 3), ("?sprints=2", 6.5, 2), ("?sprints=1", 8, 1)]
        for query, mean, n in cases:
            with self.subTest(query=query):
                resp = ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/velocity{query}")
                self.assertStatus(resp, 200)
                v = resp.json()
                self.assertEqual((v["velocity"], len(v["sprints"])), (mean, n))
        latest = ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/velocity").json()["sprints"][0]
        self.assertEqual((latest["name"], latest["points"]), ("Sprint 3", 8))

        for query in ("?sprints=x", "?sprints=-2", "?sprints=100"):
            with self.subTest(query=query):
                self.assertError(ts.as_(VIEWER, "GET", f"/api/products/{shop['id']}/velocity{query}"), 422, CODE_INVALID)
        self.assertError(ts.as_(VIEWER, "GET", "/api/products/999/velocity"), 404, CODE_NOT_FOUND)

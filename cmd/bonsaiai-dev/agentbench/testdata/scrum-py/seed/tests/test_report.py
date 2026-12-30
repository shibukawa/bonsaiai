"""Velocity, burndown and a sprint's summary, computed from records."""

import unittest
from datetime import date, datetime, timedelta

from scrum.model import Change, Item, Sprint, Task, day_end, day_start
from scrum.report import committed_points, compute_burndown, compute_velocity, done_by, done_points, summarize
from scrum.report.burndown import ideal

DAY1 = date(2025, 3, 3)


def sprint(id_: int, weeks: int, state: str) -> Sprint:
    """A sprint of ten days that starts ``weeks`` fortnights after DAY1."""
    start = DAY1 + timedelta(days=14 * weeks)
    return Sprint(id=id_, product_id=1, name=f"S{id_}", start=start, end=start + timedelta(days=9), state=state, capacity=40)


def item(id_: int, sprint_id: int, points: int, status: str) -> Item:
    return Item(id=id_, product_id=1, title=f"I{id_}", sprint_id=sprint_id, points=points, status=status, rank=id_)


def at(day: int, hour: int = 12) -> datetime:
    return day_start(DAY1 + timedelta(days=day)) + timedelta(hours=hour)


def changes(item_id: int, *moves: tuple[str, int]) -> list[Change]:
    """The history of an item: each move is a status and the day it was reached."""
    out: list[Change] = []
    prev = "new"
    for status, day in moves:
        out.append(Change(item_id=item_id, from_=prev, to=status, at=at(day)))
        prev = status
    return out


class PointsTest(unittest.TestCase):
    def test_points(self) -> None:
        items = [
            item(1, 1, 5, "done"),
            item(2, 1, 3, "in_progress"),
            item(3, 1, 8, "removed"),
            item(4, 2, 13, "done"),
        ]
        self.assertEqual(done_points(items, 1), 5)
        self.assertEqual(committed_points(items, 1), 8)
        self.assertEqual(committed_points(items, 3), 0)


class VelocityTest(unittest.TestCase):
    def test_compute_velocity(self) -> None:
        sprints = [
            sprint(1, 0, "closed"),
            sprint(2, 1, "closed"),
            sprint(3, 2, "closed"),
            sprint(4, 3, "closed"),
            sprint(5, 4, "planned"),
        ]
        items = [
            item(1, 1, 21, "done"),  # sprint 1: 21, outside a window of 3
            item(2, 2, 8, "done"),  # sprint 2: 8 + 5
            item(3, 2, 5, "done"),
            item(4, 3, 13, "done"),  # sprint 3: 13
            item(5, 3, 3, "removed"),
            item(6, 4, 2, "done"),  # sprint 4: 2 + 8
            item(7, 4, 8, "done"),
            item(8, 5, 5, "ready"),  # the planned sprint
            item(9, 0, 3, "done"),  # in no sprint
        ]
        cases = [(3, 12, [10, 13, 13]), (0, 12, [10, 13, 13]), (2, 11.5, [10, 13]), (4, 14.25, [10, 13, 13, 21])]
        for n, mean, points in cases:
            with self.subTest(n=n):
                v = compute_velocity(sprints, items, n)
                self.assertEqual(v.mean, mean)
                self.assertEqual([s.points for s in v.sprints], points)
                self.assertEqual(v.window, n or 3)

    def test_orders_by_end(self) -> None:
        # Sprint 3 was created first but ended last.
        sprints = [sprint(3, 5, "closed"), sprint(1, 1, "closed"), sprint(2, 2, "closed"), sprint(4, 0, "closed")]
        items = [item(1, 3, 1, "done"), item(2, 1, 2, "done"), item(3, 2, 3, "done"), item(4, 4, 21, "done")]
        v = compute_velocity(sprints, items, 3)
        self.assertEqual([s.sprint_id for s in v.sprints], [3, 2, 1])
        self.assertEqual(v.mean, 2)

    def test_json(self) -> None:
        v = compute_velocity([sprint(1, 0, "closed")], [item(1, 1, 5, "done")], 1)
        self.assertEqual(
            v.to_dict(),
            {"window": 1, "sprints": [{"sprint_id": 1, "name": "S1", "end": "2025-03-12", "points": 5}], "velocity": 5},
        )


class BurndownTest(unittest.TestCase):
    def test_compute_burndown(self) -> None:
        sp = sprint(1, 0, "active")
        items = [
            item(1, 1, 5, "done"),
            item(2, 1, 3, "done"),
            item(3, 1, 8, "in_progress"),
            item(4, 1, 2, "ready"),
            item(5, 2, 13, "done"),  # another sprint
            item(6, 1, 21, "removed"),
        ]
        history = {
            1: changes(1, ("ready", -3), ("in_progress", 0), ("done", 1)),
            2: changes(2, ("ready", -3), ("in_progress", 1), ("done", 3)),
            3: changes(3, ("ready", -3), ("in_progress", 2)),
            4: changes(4, ("ready", -1)),
            5: changes(5, ("ready", -1), ("in_progress", 0), ("done", 0)),
        }
        b = compute_burndown(sp, items, history, DAY1 + timedelta(days=4))
        self.assertEqual(b.total, 18)
        self.assertEqual(len(b.days), 10)
        self.assertEqual([d.remaining for d in b.days[:5]], [18, 13, 13, 10, 10])
        self.assertTrue(all(d.remaining is None for d in b.days[5:]))
        self.assertEqual((b.days[0].ideal, b.days[3].ideal, b.days[9].ideal), (18, 12, 0))

    def test_day_boundary(self) -> None:
        sp = sprint(1, 0, "active")
        last = day_end(DAY1) - timedelta(microseconds=1)  # the last instant of the first day
        history = {
            1: [
                Change(item_id=1, from_="ready", to="in_progress", at=day_start(DAY1)),
                Change(item_id=1, from_="in_progress", to="done", at=last),
            ]
        }
        b = compute_burndown(sp, [item(1, 1, 5, "done")], history, DAY1 + timedelta(days=1))
        self.assertEqual(b.days[0].remaining, 0)

    def test_done_by(self) -> None:
        h = changes(1, ("ready", 0), ("in_progress", 1), ("done", 2))
        for day, want in ((0, False), (1, False), (2, True), (5, True)):
            with self.subTest(day=day):
                self.assertEqual(done_by(h, day_end(DAY1 + timedelta(days=day))), want)
        self.assertFalse(done_by([], at(3)))

    def test_ideal_of_one_day(self) -> None:
        self.assertEqual(ideal(8, 0, 1), 0)

    def test_json(self) -> None:
        b = compute_burndown(sprint(1, 0, "active"), [item(1, 1, 5, "ready")], {}, DAY1)
        day = b.to_dict()["days"][0]
        self.assertEqual(day, {"date": "2025-03-03", "remaining": 5, "ideal": 5})
        self.assertIsNone(b.to_dict()["days"][1]["remaining"])


class SummaryTest(unittest.TestCase):
    def test_summarize(self) -> None:
        sp = sprint(1, 0, "active")
        items = [
            item(3, 1, 5, "done"),
            item(1, 1, 8, "in_progress"),
            item(2, 1, 2, "ready"),
            item(4, 2, 13, "done"),
        ]
        tasks = {
            1: [Task(item_id=1, title="a", remaining=3), Task(item_id=1, title="b", done=True)],
            2: [Task(item_id=2, title="c", remaining=4)],
        }
        s = summarize(sp, items, tasks)
        self.assertEqual((s.committed, s.completed, s.items_total, s.items_done), (15, 5, 3, 1))
        self.assertEqual((s.hours_left, s.percent), (7, 33))
        self.assertEqual([it.id for it in s.items], [1, 2, 3])
        self.assertEqual((s.items[0].tasks_open, s.items[0].hours_left), (1, 3))
        self.assertEqual(s.to_dict()["start"], "2025-03-03")

    def test_empty_sprint(self) -> None:
        s = summarize(sprint(1, 0, "planned"), [], {})
        self.assertEqual((s.committed, s.percent, s.items), (0, 0, []))

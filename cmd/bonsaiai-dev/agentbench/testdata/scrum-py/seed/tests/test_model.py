"""The records: days and instants, items, sprints, tasks, users and the workflow."""

from datetime import UTC, date, datetime, timedelta, timezone
import unittest

from scrum.model import (
    ROLES,
    STATUSES,
    Comment,
    Item,
    Product,
    Role,
    Sprint,
    Status,
    Task,
    User,
    ValidationError,
    can_transition,
    day_end,
    day_start,
    format_date,
    format_time,
    normalize_email,
    normalize_labels,
    parse_date,
    parse_time,
    sprint_days,
    today_of,
    valid_points,
)


class DateTest(unittest.TestCase):
    def test_parse_date(self) -> None:
        self.assertEqual(parse_date("2025-03-03"), date(2025, 3, 3))
        for bad in ("03/03/2025", "2025-3-3", "2025-02-30", "", "20250303", "soon"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_date(bad)

    def test_format_date(self) -> None:
        self.assertEqual(format_date(date(2025, 1, 9)), "2025-01-09")
        self.assertEqual(format_date(None), "")

    def test_today_of(self) -> None:
        late = datetime(2025, 3, 3, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
        self.assertEqual(today_of(late), date(2025, 3, 4))

    def test_day_bounds(self) -> None:
        d = date(2025, 3, 3)
        self.assertEqual(day_start(d), datetime(2025, 3, 3, tzinfo=UTC))
        self.assertEqual(day_end(d) - day_start(d), timedelta(days=1))

    def test_sprint_days(self) -> None:
        days = list(sprint_days(date(2025, 2, 27), date(2025, 3, 2)))
        self.assertEqual([d.day for d in days], [27, 28, 1, 2])
        self.assertEqual(list(sprint_days(None, date(2025, 3, 2))), [])
        self.assertEqual(list(sprint_days(date(2025, 3, 2), date(2025, 3, 1))), [])


class TimeTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        for t in (
            datetime(2025, 3, 3, 9, 0, tzinfo=UTC),
            datetime(2025, 3, 3, 9, 0, 1, 250000, tzinfo=UTC),
        ):
            with self.subTest(t=t):
                self.assertEqual(parse_time(format_time(t)), t)

    def test_format(self) -> None:
        self.assertEqual(format_time(datetime(2025, 3, 3, 9, 0, tzinfo=UTC)), "2025-03-03T09:00:00Z")
        self.assertEqual(format_time(datetime(2025, 3, 3, 9, 0, 0, 500000, tzinfo=UTC)), "2025-03-03T09:00:00.5Z")
        tokyo = datetime(2025, 3, 3, 18, 0, tzinfo=timezone(timedelta(hours=9)))
        self.assertEqual(format_time(tokyo), "2025-03-03T09:00:00Z")


class ItemValidationTest(unittest.TestCase):
    def test_valid_item(self) -> None:
        Item(product_id=1, title="Cart", kind="bug", points=8, labels=["ui"]).validate()

    def test_invalid_fields(self) -> None:
        cases = [
            (Item(product_id=1, title="  "), "title"),
            (Item(product_id=1, title="x" * 201), "title"),
            (Item(product_id=1, title="x", description="d" * 5001), "description"),
            (Item(product_id=1, title="x", kind="epic"), "kind"),
            (Item(product_id=1, title="x", status="doing"), "status"),
            (Item(product_id=1, title="x", points=4), "points"),
            (Item(product_id=1, title="x", assignee_id=-1), "assignee_id"),
            (Item(product_id=1, title="x", labels=[""]), "labels"),
        ]
        for it, field in cases:
            with self.subTest(field=field), self.assertRaises(ValidationError) as ctx:
                it.validate()
            self.assertEqual(ctx.exception.field, field)

    def test_points(self) -> None:
        self.assertTrue(all(valid_points(p) for p in (0, 1, 2, 3, 5, 8, 13, 21)))
        self.assertFalse(any(valid_points(p) for p in (-1, 4, 6, 20, 34)))

    def test_ranked_and_estimated(self) -> None:
        it = Item(product_id=1, title="x")
        self.assertTrue(it.ranked)
        self.assertFalse(it.estimated)
        it.status, it.points = "removed", 3
        self.assertFalse(it.ranked)
        self.assertTrue(it.estimated)

    def test_dict_round_trip(self) -> None:
        it = Item(id=3, product_id=1, title="Cart", kind="bug", points=5, rank=2, labels=["ui"])
        self.assertEqual(Item.from_dict(it.to_dict()), it)


class LabelsTest(unittest.TestCase):
    def test_normalize(self) -> None:
        self.assertEqual(normalize_labels([" UI", "api", "ui", "Back-end_2"]), ["api", "back-end_2", "ui"])
        self.assertEqual(normalize_labels([]), [])

    def test_bad_labels(self) -> None:
        for labels in (["two words"], ["x" * 33], [""], [f"l{i}" for i in range(11)], ["é"]):
            with self.subTest(labels=labels), self.assertRaises(ValidationError):
                normalize_labels(labels)

    def test_has_label(self) -> None:
        it = Item(product_id=1, title="x", labels=["ui"])
        self.assertTrue(it.has_label(" UI "))
        self.assertFalse(it.has_label("api"))


def sprint(**fields: object) -> Sprint:
    base: dict[str, object] = {
        "product_id": 1,
        "name": "S1",
        "start": date(2025, 3, 3),
        "end": date(2025, 3, 14),
        "capacity": 20,
    }
    return Sprint(**{**base, **fields})  # type: ignore[arg-type]


class SprintTest(unittest.TestCase):
    def test_valid(self) -> None:
        sprint().validate()
        sprint(start=date(2025, 3, 1), end=date(2025, 3, 31)).validate()  # 31 days
        sprint(end=date(2025, 3, 3)).validate()  # one day

    def test_invalid(self) -> None:
        cases = [
            (sprint(name=""), "name"),
            (sprint(goal="g" * 5001), "goal"),
            (sprint(start=None), "start"),
            (sprint(end=None), "end"),
            (sprint(end=date(2025, 3, 2)), "end"),
            (sprint(start=date(2025, 3, 1), end=date(2025, 4, 1)), "end"),
            (sprint(capacity=0), "capacity"),
            (sprint(state="paused"), "state"),
        ]
        for sp, field in cases:
            with self.subTest(field=field), self.assertRaises(ValidationError) as ctx:
                sp.validate()
            self.assertEqual(ctx.exception.field, field)

    def test_days(self) -> None:
        days = list(sprint().days())
        self.assertEqual((len(days), days[0], days[-1]), (12, date(2025, 3, 3), date(2025, 3, 14)))

    def test_open(self) -> None:
        self.assertTrue(sprint(state="planned").open)
        self.assertTrue(sprint(state="active").open)
        self.assertFalse(sprint(state="closed").open)

    def test_dict_round_trip(self) -> None:
        sp = sprint(id=4, goal="Pay", state="active")
        self.assertEqual(Sprint.from_dict(sp.to_dict()), sp)
        self.assertEqual(sp.to_dict()["start"], "2025-03-03")


class TaskTest(unittest.TestCase):
    def test_validate(self) -> None:
        Task(item_id=1, title="Handler", remaining=4).validate()
        Task(item_id=1, title="Handler", done=True).validate()
        cases = [
            Task(item_id=1, title=""),
            Task(item_id=1, title="x", remaining=-1),
            Task(item_id=1, title="x", remaining=1001),
            Task(item_id=1, title="x", remaining=2, done=True),
        ]
        for t in cases:
            with self.subTest(t=t), self.assertRaises(ValidationError):
                t.validate()


class ProductAndCommentTest(unittest.TestCase):
    def test_product(self) -> None:
        Product(name="Shop").validate()
        with self.assertRaises(ValidationError):
            Product(name="x" * 101).validate()

    def test_comment(self) -> None:
        Comment(item_id=1, author_id=1, body="Looks good").validate()
        with self.assertRaises(ValidationError):
            Comment(item_id=1, author_id=1, body="x" * 2001).validate()


class UserTest(unittest.TestCase):
    def test_valid(self) -> None:
        User(name="Dana", email="dana@example.com", role="developer").validate()

    def test_invalid(self) -> None:
        cases = [
            (User(name="", email="dana@example.com", role="developer"), "name"),
            (User(name="Dana", email="", role="developer"), "email"),
            (User(name="Dana", email="dana", role="developer"), "email"),
            (User(name="Dana", email="dana@localhost", role="developer"), "email"),
            (User(name="Dana", email="da na@example.com", role="developer"), "email"),
            (User(name="Dana", email="a@b@example.com", role="developer"), "email"),
            (User(name="Dana", email="dana@example.com", role="admin"), "role"),
        ]
        for u, field in cases:
            with self.subTest(email=u.email, role=u.role), self.assertRaises(ValidationError) as ctx:
                u.validate()
            self.assertEqual(ctx.exception.field, field)

    def test_normalize_email(self) -> None:
        self.assertEqual(normalize_email("  Dana@Example.COM "), "dana@example.com")

    def test_roles(self) -> None:
        self.assertEqual(ROLES[0], Role.PRODUCT_OWNER)
        self.assertEqual(ROLES[-1], Role.VIEWER)
        self.assertIsNone(Role.parse("admin"))
        self.assertEqual(Role.parse("viewer"), Role.VIEWER)


class WorkflowTest(unittest.TestCase):
    def test_transitions(self) -> None:
        allowed = {
            ("new", "ready"),
            ("ready", "in_progress"),
            ("in_progress", "done"),
            ("done", "in_progress"),
            ("new", "removed"),
            ("ready", "removed"),
            ("in_progress", "removed"),
            ("done", "removed"),
        }
        for src in STATUSES:
            for dst in STATUSES:
                with self.subTest(src=src, dst=dst):
                    self.assertEqual(can_transition(src, dst), (src, dst) in allowed)

    def test_unknown_statuses(self) -> None:
        self.assertFalse(can_transition("new", "doing"))
        self.assertFalse(can_transition("doing", "ready"))

    def test_open(self) -> None:
        self.assertEqual([s for s in STATUSES if s.open], [Status.NEW, Status.READY, Status.IN_PROGRESS])

"""Roles, sessions and the clocks."""

from datetime import UTC, datetime, timedelta, timezone
import unittest

from scrum.auth import Action, ForbiddenError, Sessions, bearer_token, can, require
from scrum.clock import FakeClock, SystemClock
from scrum.model import ROLES, Role, User


class RolesTest(unittest.TestCase):
    def test_each_role_may_do_what_the_one_below_may(self) -> None:
        for higher, lower in zip(ROLES, ROLES[1:], strict=False):
            for action in Action:
                if can(lower, action):
                    with self.subTest(higher=higher, action=action):
                        self.assertTrue(can(higher, action))

    def test_grants(self) -> None:
        self.assertTrue(can(Role.VIEWER, Action.READ))
        self.assertFalse(can(Role.VIEWER, Action.CHANGE_STATUS))
        self.assertTrue(can(Role.DEVELOPER, Action.MANAGE_TASKS))
        self.assertFalse(can(Role.DEVELOPER, Action.MANAGE_SPRINTS))
        self.assertTrue(can(Role.SCRUM_MASTER, Action.MANAGE_SPRINTS))
        self.assertFalse(can(Role.SCRUM_MASTER, Action.RANK_ITEMS))
        self.assertTrue(all(can(Role.PRODUCT_OWNER, a) for a in Action))
        self.assertFalse(can("admin", Action.READ))

    def test_require(self) -> None:
        require(User(name="D", email="d@example.com", role=Role.DEVELOPER), Action.CHANGE_STATUS)
        with self.assertRaises(ForbiddenError) as ctx:
            require(User(name="V", email="v@example.com", role=Role.VIEWER), Action.MANAGE_ITEMS)
        self.assertEqual(str(ctx.exception), "a viewer may not change items")


class BearerTokenTest(unittest.TestCase):
    def test_bearer_token(self) -> None:
        cases = {
            "Bearer abc": "abc",
            "bearer  abc ": "abc",
            "Basic abc": "",
            "Bearer": "",
            "": "",
        }
        for header, want in cases.items():
            with self.subTest(header=header):
                self.assertEqual(bearer_token(header), want)
        self.assertEqual(bearer_token(None), "")


class SessionsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(datetime(2025, 3, 3, 9, 0, tzinfo=UTC))
        self.sessions = Sessions(self.clock, timedelta(hours=1))

    def test_lookup(self) -> None:
        token = self.sessions.create(7)
        self.assertEqual(len(token), 48)
        self.assertEqual(self.sessions.lookup(token), 7)
        self.assertIsNone(self.sessions.lookup("nope"))
        self.assertNotEqual(self.sessions.create(7), token)

    def test_expiry_and_extension(self) -> None:
        token = self.sessions.create(7)
        self.clock.advance(timedelta(minutes=50))
        self.assertEqual(self.sessions.lookup(token), 7)  # extends the session
        self.clock.advance(timedelta(minutes=50))
        self.assertEqual(self.sessions.lookup(token), 7)
        self.clock.advance(timedelta(hours=1))
        self.assertIsNone(self.sessions.lookup(token))
        self.assertEqual(len(self.sessions), 0)

    def test_revoke(self) -> None:
        token = self.sessions.create(7)
        self.sessions.revoke(token)
        self.assertIsNone(self.sessions.lookup(token))
        self.sessions.revoke(token)  # twice is harmless

    def test_default_ttl(self) -> None:
        s = Sessions(self.clock)
        token = s.create(1)
        self.clock.advance(timedelta(hours=11))
        self.assertEqual(s.lookup(token), 1)


class ClockTest(unittest.TestCase):
    def test_fake_clock(self) -> None:
        t = datetime(2025, 3, 3, 9, 0, tzinfo=UTC)
        c = FakeClock(t)
        self.assertEqual(c.now(), t)
        c.advance(timedelta(hours=2))
        self.assertEqual(c.now(), t + timedelta(hours=2))
        c.set(datetime(2025, 3, 3, 12, 0, tzinfo=timezone(timedelta(hours=9))))
        self.assertEqual(c.now(), datetime(2025, 3, 3, 3, 0, tzinfo=UTC))
        self.assertEqual(c.now().tzinfo, UTC)

    def test_system_clock(self) -> None:
        before = datetime.now(UTC)
        now = SystemClock().now()
        self.assertEqual(now.tzinfo, UTC)
        self.assertLessEqual(before, now)

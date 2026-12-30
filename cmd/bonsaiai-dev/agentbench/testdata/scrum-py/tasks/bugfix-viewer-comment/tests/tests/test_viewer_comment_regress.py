"""Who may comment on an item."""

from scrum.api.errors import CODE_FORBIDDEN
from tests.support import DEV, MASTER, OWNER, VIEWER, ApiTestCase


class ViewerMayNotCommentTest(ApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        it = self.ts.item(self.ts.product("Shop")["id"], title="Cart")
        self.path = f"/api/items/{it['id']}/comments"

    def count(self) -> int:
        resp = self.ts.as_(VIEWER, "GET", self.path)
        self.assertStatus(resp, 200)
        return len(resp.json()["comments"])

    def test_viewer_gets_403(self) -> None:
        self.assertError(self.ts.as_(VIEWER, "POST", self.path, {"body": "Looks great!"}), 403, CODE_FORBIDDEN)

    def test_viewer_comment_is_not_added(self) -> None:
        self.ts.as_(VIEWER, "POST", self.path, {"body": "Looks great!"})
        self.assertEqual(self.count(), 0)

    def test_viewer_still_reads_comments(self) -> None:
        self.assertStatus(self.ts.as_(DEV, "POST", self.path, {"body": "Started"}), 201)
        self.ts.as_(VIEWER, "POST", self.path, {"body": "Looks great!"})
        resp = self.ts.as_(VIEWER, "GET", self.path)
        self.assertStatus(resp, 200)
        self.assertEqual([c["body"] for c in resp.json()["comments"]], ["Started"])

    def test_the_team_may_comment(self) -> None:
        for n, role in enumerate((DEV, MASTER, OWNER), start=1):
            self.assertStatus(self.ts.as_(role, "POST", self.path, {"body": f"From the {role}"}), 201)
            self.assertEqual(self.count(), n, f"after the {role}'s comment")

"""The API of products, users, tasks and comments."""


from scrum.api.errors import (
    CODE_BAD_REQUEST,
    CODE_CONFLICT,
    CODE_FORBIDDEN,
    CODE_INVALID,
    CODE_NOT_FOUND,
    CODE_UNAUTHORIZED,
)
from scrum.model import parse_time
from tests.support import DAY, DEV, MASTER, OWNER, SESSION_TTL, START, VIEWER, ApiTestCase


class ProductsTest(ApiTestCase):
    def test_products(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        self.assertTrue(shop["id"])
        self.assertEqual(shop["name"], "Shop")
        self.assertEqual(parse_time(shop["created_at"]), START)
        blog = ts.product("Blog")

        resp = ts.as_(VIEWER, "GET", "/api/products")
        self.assertStatus(resp, 200)
        self.assertEqual([p["id"] for p in resp.json()["products"]], [shop["id"], blog["id"]])

        path = f"/api/products/{blog['id']}"
        resp = ts.as_(OWNER, "PATCH", path, {"description": "Posts and pages"})
        self.assertStatus(resp, 200)
        self.assertEqual((resp.json()["name"], resp.json()["description"]), ("Blog", "Posts and pages"))
        self.assertStatus(ts.as_(VIEWER, "GET", path), 200)

        self.assertStatus(ts.as_(OWNER, "DELETE", path), 204)
        self.assertError(ts.as_(VIEWER, "GET", path), 404, CODE_NOT_FOUND)
        self.assertEqual(ts.changes, 4, "two creates, a patch, a delete")

    def test_product_errors(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        path = f"/api/products/{shop['id']}"
        self.assertError(ts.as_(MASTER, "POST", "/api/products", {"name": "X"}), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(OWNER, "POST", "/api/products", {"name": ""}), 422, CODE_INVALID)
        self.assertError(ts.as_(OWNER, "PATCH", path, {"name": 7}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "DELETE", path), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(VIEWER, "GET", "/api/products/999"), 404, CODE_NOT_FOUND)
        self.assertError(ts.as_(VIEWER, "GET", "/api/products/abc"), 404, CODE_NOT_FOUND)
        self.assertError(ts.as_(VIEWER, "GET", "/api/products/0"), 404, CODE_NOT_FOUND)
        self.assertEqual(ts.changes, 1, "failures change nothing")

    def test_deleting_a_product_deletes_its_backlog(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        it = ts.item(shop["id"], title="Cart")
        self.assertStatus(ts.as_(OWNER, "DELETE", f"/api/products/{shop['id']}"), 204)
        self.assertError(ts.as_(VIEWER, "GET", f"/api/items/{it['id']}"), 404, CODE_NOT_FOUND)


class LoginTest(ApiTestCase):
    def test_login(self) -> None:
        ts = self.ts
        resp = ts.do("", "POST", "/api/login", '{"email": "DANA@example.com"}')
        self.assertStatus(resp, 200)
        body = resp.json()
        self.assertTrue(body["token"])
        self.assertEqual(body["user"]["role"], "developer")

        resp = ts.do(body["token"], "GET", "/api/me")
        self.assertStatus(resp, 200)
        self.assertEqual(resp.json()["email"], "dana@example.com")
        self.assertEqual(ts.changes, 0, "logging in counted as a change")

    def test_login_errors(self) -> None:
        cases = [
            ('{"email": "nobody@example.com"}', 401, CODE_UNAUTHORIZED),
            ('{"email": ""}', 422, CODE_INVALID),
            ('{"email": 42}', 422, CODE_INVALID),
            ('{"email": "dana@example.com"', 400, CODE_BAD_REQUEST),
            ('{"email": "dana@example.com", "password": "x"}', 400, CODE_BAD_REQUEST),
            ('{"email": "dana@example.com"} {}', 400, CODE_BAD_REQUEST),
            ("", 400, CODE_BAD_REQUEST),
        ]
        for body, status, code in cases:
            with self.subTest(body=body):
                self.assertError(self.ts.do("", "POST", "/api/login", body), status, code)


class UnauthenticatedTest(ApiTestCase):
    def test_no_token(self) -> None:
        self.assertError(self.ts.do("", "GET", "/api/me"), 401, CODE_UNAUTHORIZED)
        self.assertError(self.ts.do("not-a-token", "GET", "/api/products"), 401, CODE_UNAUTHORIZED)

    def test_expired_session(self) -> None:
        self.ts.clock.advance(SESSION_TTL + DAY)
        self.assertError(self.ts.as_(OWNER, "GET", "/api/me"), 401, CODE_UNAUTHORIZED)


class UsersTest(ApiTestCase):
    def test_users(self) -> None:
        ts = self.ts
        resp = ts.as_(VIEWER, "GET", "/api/users")
        self.assertStatus(resp, 200)
        self.assertEqual(len(resp.json()["users"]), 4)

        new_user = {"name": "Nia New", "email": "nia@example.com", "role": "developer"}
        resp = ts.as_(OWNER, "POST", "/api/users", new_user)
        self.assertStatus(resp, 201)
        self.assertTrue(resp.json()["id"])
        self.assertEqual(resp.json()["role"], "developer")
        self.assertError(ts.as_(OWNER, "POST", "/api/users", new_user), 409, CODE_CONFLICT)
        self.assertError(ts.as_(MASTER, "POST", "/api/users", new_user), 403, CODE_FORBIDDEN)
        bad = {"name": "X", "email": "x@example.com", "role": "admin"}
        self.assertEqual(self.assertError(ts.as_(OWNER, "POST", "/api/users", bad), 422, CODE_INVALID)["field"], "role")
        bad = {"name": "X", "email": "not-an-address", "role": "viewer"}
        self.assertEqual(self.assertError(ts.as_(OWNER, "POST", "/api/users", bad), 422, CODE_INVALID)["field"], "email")


class TasksTest(ApiTestCase):
    def test_tasks(self) -> None:
        ts = self.ts
        shop = ts.product("Shop")
        it = ts.item(shop["id"], title="Cart", points=3)
        path = f"/api/items/{it['id']}/tasks"

        resp = ts.as_(DEV, "POST", path, {"title": "Handler", "remaining": 4})
        self.assertStatus(resp, 201)
        task = resp.json()
        self.assertEqual((task["item_id"], task["remaining"], task["done"]), (it["id"], 4, False))
        ts.as_(DEV, "POST", path, {"title": "Page", "remaining": 2})

        task_path = f"/api/tasks/{task['id']}"
        resp = ts.as_(DEV, "PATCH", task_path, {"done": True})
        self.assertStatus(resp, 200)
        self.assertEqual((resp.json()["done"], resp.json()["remaining"]), (True, 0))

        resp = ts.as_(VIEWER, "GET", path)
        self.assertStatus(resp, 200)
        self.assertEqual(len(resp.json()["tasks"]), 2)

        self.assertStatus(ts.as_(DEV, "DELETE", task_path), 204)
        self.assertError(ts.as_(DEV, "DELETE", task_path), 404, CODE_NOT_FOUND)

    def test_task_errors(self) -> None:
        ts = self.ts
        it = ts.item(ts.product("Shop")["id"], title="Cart")
        path = f"/api/items/{it['id']}/tasks"
        self.assertError(ts.as_(DEV, "POST", path, {"title": "", "remaining": 1}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "POST", path, {"title": "x", "remaining": -1}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "POST", path, {"title": "x", "remaining": 1001}), 422, CODE_INVALID)
        self.assertError(ts.as_(VIEWER, "POST", path, {"title": "x"}), 403, CODE_FORBIDDEN)
        self.assertError(ts.as_(VIEWER, "GET", "/api/items/999/tasks"), 404, CODE_NOT_FOUND)
        task = ts.as_(DEV, "POST", path, {"title": "x", "remaining": 3}).json()
        self.assertError(ts.as_(DEV, "PATCH", f"/api/tasks/{task['id']}", {"done": True, "remaining": 2}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "PATCH", f"/api/tasks/{task['id']}", {"done": "yes"}), 422, CODE_INVALID)


class CommentsTest(ApiTestCase):
    def test_comments(self) -> None:
        ts = self.ts
        it = ts.item(ts.product("Shop")["id"], title="Cart")
        path = f"/api/items/{it['id']}/comments"

        for role in (DEV, MASTER, OWNER):
            resp = ts.as_(role, "POST", path, {"body": f"From the {role}"})
            self.assertStatus(resp, 201)
            c = resp.json()
            self.assertEqual((c["author_id"], c["item_id"]), (ts.users[role].id, it["id"]))

        resp = ts.as_(VIEWER, "GET", path)
        self.assertStatus(resp, 200)
        comments = resp.json()["comments"]
        self.assertEqual(len(comments), 3)
        self.assertEqual(comments[0]["body"], "From the developer")

    def test_comment_errors(self) -> None:
        ts = self.ts
        it = ts.item(ts.product("Shop")["id"], title="Cart")
        path = f"/api/items/{it['id']}/comments"
        self.assertError(ts.as_(DEV, "POST", path, {"body": "   "}), 422, CODE_INVALID)
        self.assertError(ts.as_(DEV, "POST", "/api/items/999/comments", {"body": "x"}), 404, CODE_NOT_FOUND)
        self.assertStatus(ts.as_(OWNER, "DELETE", f"/api/items/{it['id']}"), 204)
        self.assertError(ts.as_(DEV, "POST", path, {"body": "x"}), 409, CODE_CONFLICT)

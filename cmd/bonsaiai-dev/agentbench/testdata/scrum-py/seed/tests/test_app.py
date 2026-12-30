"""The program: the page's files, the data file, the command line and a real socket."""

import contextlib
import io
import json
import logging
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from scrum.__main__ import FileStore, parse_args, run
from scrum.api import Request
from scrum.api.static import serve_page
from scrum.model import Product
from scrum.server import make_app, make_server, parse_addr
from scrum.service import UserInput


class PageTest(unittest.TestCase):
    def test_serves_the_page(self) -> None:
        cases = [
            ("/", "text/html", '<script src="app.js">'),
            ("/app.js", "javascript", "async function api("),
            ("/style.css", "text/css", ".backlog"),
        ]
        for path, ctype, holds in cases:
            with self.subTest(path=path):
                resp = serve_page(Request("GET", path))
                self.assertEqual(resp.status, 200)
                self.assertIn(ctype, resp.header("Content-Type"))
                self.assertIn(holds, resp.body.decode())

    def test_missing_file(self) -> None:
        self.assertEqual(serve_page(Request("GET", "/missing.js")).status, 404)

    def test_no_way_out_of_the_directory(self) -> None:
        self.assertEqual(serve_page(Request("GET", "/../scrum/__init__.py")).status, 404)

    def test_head(self) -> None:
        resp = serve_page(Request("HEAD", "/"))
        self.assertEqual((resp.status, resp.body), (200, b""))


class FileStoreTest(unittest.TestCase):
    def test_file_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scrum.json"
            fs = FileStore.open(path)
            fs.mem.create_product(Product(name="Shop"))
            fs.save(logging.getLogger("tests.persist"))

            again = FileStore.open(path)
            self.assertEqual([p.name for p in again.mem.products()], ["Shop"])

    def test_memory_only(self) -> None:
        fs = FileStore.open(None)
        fs.flush()  # nothing to write to: no error
        self.assertIsNone(fs.path)

    def test_failed_save_is_logged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs = FileStore.open(Path(tmp) / "missing-dir" / "scrum.json")
            log = logging.getLogger("tests.persist")
            with self.assertLogs(log, logging.ERROR):
                fs.save(log)


class CommandLineTest(unittest.TestCase):
    def test_defaults(self) -> None:
        args = parse_args([])
        self.assertEqual((args.addr, args.data, args.owner), (":8080", "", "owner@example.com"))

    def test_bad_flag(self) -> None:
        with self.assertRaises(SystemExit) as exit_, contextlib.redirect_stderr(io.StringIO()) as stderr:
            run(["--nope"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("--nope", stderr.getvalue())

    def test_parse_addr(self) -> None:
        self.assertEqual(parse_addr(":8080"), ("", 8080))
        self.assertEqual(parse_addr("127.0.0.1:9000"), ("127.0.0.1", 9000))
        with self.assertRaises(ValueError):
            parse_addr("localhost")


class ServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = make_app()
        owner, _ = self.app.svc.ensure_owner("Olivia Owner", "olivia@example.com")
        self.app.svc.create_user(owner, UserInput("Vic Viewer", "vic@example.com", "viewer"))
        self.httpd = make_server("127.0.0.1", 0, self.app)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)

    def request(self, method: str, path: str, body: object = None, token: str = "") -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if token:
            req.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as err:
            with err:
                return err.code, json.loads(err.read())

    def test_log_in_and_work(self) -> None:
        status, body = self.request("POST", "/api/login", {"email": "olivia@example.com"})
        self.assertEqual(status, 200)
        token = body["token"]
        status, product = self.request("POST", "/api/products", {"name": "Shop"}, token)
        self.assertEqual(status, 201)
        status, item = self.request("POST", f"/api/products/{product['id']}/items", {"title": "Cart"}, token)
        self.assertEqual((status, item["rank"]), (201, 1))
        status, page = self.request("GET", f"/api/products/{product['id']}/items", token=token)
        self.assertEqual((status, page["total"]), (200, 1))

    def test_errors_over_the_wire(self) -> None:
        status, body = self.request("GET", "/api/products")
        self.assertEqual((status, body["error"]["code"]), (401, "unauthorized"))
        _, login = self.request("POST", "/api/login", {"email": "vic@example.com"})
        status, body = self.request("POST", "/api/products", {"name": "Shop"}, login["token"])
        self.assertEqual((status, body["error"]["code"]), (403, "forbidden"))

    def test_page(self) -> None:
        with urllib.request.urlopen(self.base + "/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn(b"<title>", resp.read())

"""Exercise the private review server through its actual HTTP endpoints."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts.serve_private import RatingStore, ReviewHandler


class ReviewServerTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        root = Path(temp)
        self.content = root / "review"
        self.content.mkdir()
        self.path = root / "ratings-round-04.json"
        raw = json.dumps({
            "schema": 1,
            "id": "round-04-ci",
            "items": [{"id": "example", "text": "Made-up line", "image": "images/line.png"}],
        }).encode()
        (self.content / "round.json").write_bytes(raw)
        self.identity = {"schema": 1, "round": "round-04-ci", "manifest_sha256": sha256(raw).hexdigest()}
        store = RatingStore(self.content, root)
        handler = partial(ReviewHandler, content=self.content, store=store)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.origin = f"http://127.0.0.1:{server.server_port}"

    def get(self, path="/ratings"):
        with urlopen(self.origin + path, timeout=5) as result:
            return json.load(result)

    def post(self, patch, *, origin=None, identity=None):
        body = json.dumps({**(identity or self.identity), **patch}).encode()
        request = Request(self.origin + "/ratings", data=body, headers={
            "Content-Type": "application/json",
            "Origin": origin or self.origin,
        })
        with urlopen(request, timeout=5) as result:
            return json.load(result)

    def test_partial_ratings_survive_independent_requests(self):
        self.post({"change": {"id": "example", "correct": False}})
        self.assertEqual(self.get()["ratings"], [{"id": "example", "correct": False}])
        self.post({"change": {"id": "example", "realism": 4}})
        self.post({"index": 1})
        expected = {**self.identity, "index": 1, "ratings": [{"id": "example", "correct": False, "realism": 4}]}
        self.assertEqual(self.get(), expected)
        self.assertEqual(json.loads(self.path.read_bytes()), expected)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_concurrent_fields_and_legacy_import_keep_durable_edits(self):
        patches = [{"change": {"id": "example", "correct": True}}, {"change": {"id": "example", "realism": 5}}]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.post, patches))
        result = self.post({"legacy": [{"id": "example", "realism": 1}], "index": 0})
        self.assertEqual(result["ratings"], [{"id": "example", "correct": True, "realism": 5}])

    def test_bad_writes_and_static_rating_file_are_rejected(self):
        valid = {"change": {"id": "example", "realism": 4}}
        invalid = {"change": {"id": "example", "realism": True}}
        for patch, kwargs, status in [
            (valid, {"origin": "http://invalid.example"}, 403),
            (valid, {"identity": {**self.identity, "manifest_sha256": "0" * 64}}, 400),
            (invalid, {}, 400),
        ]:
            with self.subTest(status=status), self.assertRaises(HTTPError) as error:
                self.post(patch, **kwargs)
            self.assertEqual(error.exception.code, status)
        self.assertFalse(self.path.exists())
        self.post(valid)
        with self.assertRaises(HTTPError) as error:
            self.get("/ratings-round-04.json")
        self.assertEqual(error.exception.code, 404)


if __name__ == "__main__":
    unittest.main()

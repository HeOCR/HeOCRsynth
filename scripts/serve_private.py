"""Serve a private review on loopback and atomically save its ratings."""

import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
from hashlib import sha256
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


class RatingStore:
    def __init__(self, content, destination):
        manifest = (content / "round.json").read_bytes()
        round_data = json.loads(manifest)
        self.identity = {
            "schema": 1,
            "round": round_data["id"],
            "manifest_sha256": sha256(manifest).hexdigest(),
        }
        number = re.fullmatch(r"round-(\d{2})(?:-[a-zA-Z0-9_-]+)?", round_data["id"])
        if not number:
            raise ValueError("Use a round ID beginning with round-NN")
        self.items = {item["id"]: item["image"] for item in round_data["items"]}
        self.path = destination / f"ratings-round-{number[1]}.json"
        self.lock = self.path.with_suffix(".lock")
        self.assets = {"index.html", "review.js", "review.css", "round.json", *self.items.values()}
        self.read()

    @contextmanager
    def locked(self):
        fd = os.open(self.lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def validate_record(self, record):
        ident = record["id"]
        fields = record.keys() - {"id"}
        if ident not in self.items or not fields or fields - {"correct", "realism"}:
            raise ValueError("Unknown sample or rating field")
        if "correct" in fields and type(record["correct"]) is not bool:
            raise ValueError("Correctness must be boolean")
        if "realism" in fields and (type(record["realism"]) is not int or not 1 <= record["realism"] <= 5):
            raise ValueError("Realism must be an integer from 1 to 5")

    def validate_index(self, index):
        if type(index) is not int or not 0 <= index <= len(self.items):
            raise ValueError("Invalid review position")

    def read(self):
        if not self.path.exists():
            return {**self.identity, "index": 0, "ratings": []}
        data = json.loads(self.path.read_bytes())
        if any(data[key] != value for key, value in self.identity.items()):
            raise ValueError("Rating file belongs to a different manifest")
        for record in data["ratings"]:
            self.validate_record(record)
        if len({record["id"] for record in data["ratings"]}) != len(data["ratings"]):
            raise ValueError("Repeated sample in rating file")
        if "index" not in data:
            completed = {r["id"] for r in data["ratings"] if "correct" in r and "realism" in r}
            data["index"] = next((i for i, ident in enumerate(self.items) if ident not in completed), len(self.items))
        self.validate_index(data["index"])
        return data

    def update(self, request):
        if any(request.get(key) != value for key, value in self.identity.items()):
            raise ValueError("Request does not match this round")
        fields = request.keys() - self.identity.keys()
        if fields == {"change"}:
            self.validate_record(request["change"])
        elif fields == {"index"}:
            self.validate_index(request["index"])
        elif fields == {"legacy", "index"}:
            self.validate_index(request["index"])
            if not isinstance(request["legacy"], list) or len(request["legacy"]) > len(self.items):
                raise ValueError("Invalid legacy ratings")
            for record in request["legacy"]:
                self.validate_record(record)
        else:
            raise ValueError("Send one rating change or review position")

        with self.locked():
            has_file = self.path.exists()
            data = self.read()
            records = {row["id"]: row for row in data["ratings"]}
            if "change" in request:
                change = request["change"]
                ident = change["id"]
                records[ident] = {**records.get(ident, {}), **change}
            elif "legacy" in request:
                for row in request["legacy"]:
                    ident = row["id"]
                    records[ident] = {**row, **records.get(ident, {})}
                if not has_file:
                    data["index"] = request["index"]
            else:
                data["index"] = request["index"]
            data["ratings"] = [records[ident] for ident in self.items if ident in records]
            self.write(data)
        return data

    def write(self, document):
        handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                json.dump(document, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


class ReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, content, store, **kwargs):
        self.store = store
        super().__init__(*args, directory=content, **kwargs)

    def allowed_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def log_message(self, *args):
        return

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def json_reply(self, code, document):
        raw = json.dumps(document, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def send_head(self):
        if not self.allowed_host():
            self.send_error(HTTPStatus.FORBIDDEN)
            return None
        path = urlsplit(self.path).path
        asset = path.lstrip("/") or "index.html"
        root = Path(self.directory)
        if asset not in self.store.assets or not (root / asset).resolve().is_relative_to(root):
            self.send_error(HTTPStatus.NOT_FOUND)
            return None
        return super().send_head()

    def do_GET(self):
        if self.path != "/ratings":
            return super().do_GET()
        if not self.allowed_host():
            return self.send_error(HTTPStatus.FORBIDDEN)
        try:
            data = self.store.read()
        except (OSError, ValueError, TypeError, KeyError):
            return self.json_reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Ratings could not be read"})
        return self.json_reply(HTTPStatus.OK, data)

    def do_POST(self):
        if self.path != "/ratings":
            return self.send_error(HTTPStatus.NOT_FOUND)
        if not self.allowed_host() or self.headers.get("Origin") != f"http://{self.headers['Host']}":
            return self.send_error(HTTPStatus.FORBIDDEN)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 65536:
                raise ValueError("Invalid rating payload")
            data = self.store.update(json.loads(self.rfile.read(size)))
        except (ValueError, AttributeError, TypeError, KeyError):
            return self.json_reply(HTTPStatus.BAD_REQUEST, {"error": "Invalid rating change"})
        except OSError:
            return self.json_reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Rating could not be saved"})
        return self.json_reply(HTTPStatus.OK, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("content", type=Path)
    parser.add_argument("port_file", type=Path)
    parser.add_argument("port", nargs="?", type=int, default=0)
    parser.add_argument("--ratings-dir", type=Path)
    args = parser.parse_args()
    content = args.content.resolve(strict=True)
    destination = (args.ratings_dir or content.parent).resolve(strict=True)
    if destination.is_relative_to(content):
        parser.error("Ratings must be stored outside the served bundle")
    store = RatingStore(content, destination)
    handler = partial(ReviewHandler, content=content, store=store)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        with args.port_file.open("x") as handle:
            handle.write(f"{server.server_port}\n")
        server.serve_forever()


if __name__ == "__main__":
    main()

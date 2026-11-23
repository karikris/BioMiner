"""Capture HTTPX/AnyIO loopback responses and persisted SQLite receipts."""

import asyncio
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import parse_qsl, urlsplit

import httpx


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        url = urlsplit(self.path)
        params = dict(parse_qsl(url.query, keep_blank_values=True))
        status = 429 if url.path == "/throttle" else 200
        body = json.dumps({"input": params, "value": None}, sort_keys=True).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "7")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


async def snapshot(base_url, path):
    responses = []
    async with httpx.AsyncClient(base_url=base_url, trust_env=False) as client:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE receipts (scenario TEXT, status INTEGER, body TEXT)")
            for label, method, url, kwargs in (
                ("omitted", "GET", "/species", {}),
                ("null_mapping", "GET", "/species", {"params": None}),
                ("null_value", "GET", "/species", {"params": {"q": None}}),
                ("present", "GET", "/species", {"params": {"q": "Pieris napi"}}),
                ("throttled", "GET", "/throttle", {}),
            ):
                response = await client.request(method, url, **kwargs)
                db.execute(
                    "INSERT INTO receipts VALUES (?, ?, ?)",
                    (label, response.status_code, response.text),
                )
                responses.append({
                    "scenario": label,
                    "request_target": response.request.url.raw_path.decode(),
                    "status": response.status_code,
                    "body": response.text,
                    "retry_after": response.headers.get("Retry-After"),
                })
    with closing(sqlite3.connect(path)) as db:
        persisted = db.execute("SELECT * FROM receipts ORDER BY rowid").fetchall()
    return {"responses": responses, "persisted": persisted}


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as directory:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}"
            result = asyncio.run(snapshot(base_url, Path(directory) / "ledger.db"))
        finally:
            server.shutdown()
            worker.join()
    print(json.dumps(result, indent=2, sort_keys=True))

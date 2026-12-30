"""scrumd serves a Scrum team's backlog: the JSON API under /api and the page at /.

Usage::

    python -m scrum [--addr :8080] [--data scrum.json] [--owner owner@example.com]

With --data, everything is kept in that JSON file: read at start, written after each change
and on exit. Without it, the data lives as long as the process. A service with no users
starts with one, a product owner whose address is --owner, to log in with.
"""

import argparse
import logging
import os
import signal
import sys
import threading
from collections.abc import Sequence

from scrum.auth import DEFAULT_TTL, Sessions
from scrum.clock import SystemClock
from scrum.server import make_app, make_server, parse_addr
from scrum.service import Service
from scrum.store import MemoryStore, load_file, save_file

log = logging.getLogger("scrum")


class FileStore:
    """A memory store and the file it is kept in (none for memory only)."""

    def __init__(self, mem: MemoryStore, path: str | os.PathLike[str] | None = None) -> None:
        self.mem = mem
        self.path = path
        self._lock = threading.Lock()  # one save at a time

    @classmethod
    def open(cls, path: str | os.PathLike[str] | None) -> "FileStore":
        """Loads the store kept in ``path``, or returns an empty one for no path."""
        if not path:
            return cls(MemoryStore())
        return cls(load_file(path), path)

    def flush(self) -> None:
        """Writes the store to its file, if it has one."""
        if not self.path:
            return
        with self._lock:
            save_file(self.mem, self.path)

    def save(self, log: logging.Logger) -> None:
        """Writes the store to its file, logging a failure: the change is in memory and the
        next save may succeed."""
        try:
            self.flush()
        except OSError as err:
            log.error("save failed path=%s err=%s", self.path, err)


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Reads the command line; an unknown flag exits with status 2."""
    parser = argparse.ArgumentParser(prog="scrumd", description="Serves a Scrum team's backlog.")
    parser.add_argument("--addr", default=":8080", help="the address to listen on (default :8080)")
    parser.add_argument("--data", default="", metavar="FILE", help="the JSON file to keep the data in (none: memory only)")
    parser.add_argument("--owner", default="owner@example.com", help="the address of the first user, if there is none")
    return parser.parse_args(argv)


def run(argv: Sequence[str]) -> int:
    """Runs the server until it is interrupted, and returns the exit status."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    host, port = parse_addr(args.addr)

    db = FileStore.open(args.data)
    clock = SystemClock()
    svc = Service(db.mem, clock)
    user, added = svc.ensure_owner("Product Owner", args.owner)
    if added:
        log.info("added the first user email=%s role=%s", user.email, user.role)
        db.save(log)

    app = make_app(service=svc, sessions=Sessions(clock, DEFAULT_TTL), logger=log, on_change=lambda: db.save(log))
    httpd = make_server(host, port, app)

    def stop(signum: int, frame: object) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    log.info("listening addr=%s data=%s", args.addr, args.data)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        log.info("shutting down")
        httpd.server_close()
    db.flush()
    return 0


def main() -> None:
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()

"""Persistent response cache keyed by a hash of the full request.

Use the *entire* request (model, messages, sampling params, and a sample index if you draw
several samples) as the key: anything left out of the key can silently serve a stale answer.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

CacheMode = Literal["use", "refresh", "off"]


def request_key(request: Mapping[str, Any]) -> str:
    canonical = json.dumps(request, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Modes: ``use`` reads and writes; ``refresh`` ignores stored values but overwrites them;
    ``off`` does nothing."""

    def __init__(self, path: str | Path, mode: CacheMode = "use") -> None:
        self.mode: CacheMode = mode
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if mode != "off":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL,"
                " created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
            )
            self._conn.commit()

    def get(self, request: Mapping[str, Any]) -> Any | None:
        if self._conn is None or self.mode != "use":
            self.misses += 1
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM responses WHERE key = ?", (request_key(request),)
            ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, request: Mapping[str, Any], value: Any) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, value) VALUES (?, ?)",
                (request_key(request), json.dumps(value)),
            )
            self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

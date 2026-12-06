"""Tiny persistence layer: Postgres when ``DATABASE_URL`` is set, else SQLite.

Render's free web services have an ephemeral disk: SQLite files vanish on every
deploy/restart (K7). Point ``DATABASE_URL`` at any Postgres (Neon, Supabase,
Render Postgres …) and user preferences, watchlists and push subscriptions
survive. Locally and in tests SQLite under ``$FPL_DATA_DIR`` is used.

Usage::

    with db.connect("user_prefs", SCHEMA) as c:
        rows = c.query("SELECT * FROM t WHERE id = ?", (1,))
        c.execute("INSERT OR IGNORE INTO t (id) VALUES (?)", (1,))

Write SQL in the SQLite dialect with ``?`` placeholders; the Postgres adapter
rewrites placeholders and ``INSERT OR IGNORE``.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_LOCK = threading.RLock()
_INIT_DONE: set[str] = set()


def data_dir() -> Path:
    base = os.environ.get("FPL_DATA_DIR")
    d = Path(base) if base else Path(__file__).resolve().parent.parent / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def backend() -> str:
    url = os.environ.get("DATABASE_URL", "")
    return "postgres" if url.startswith(("postgres://", "postgresql://")) else "sqlite"


class _Conn:
    def __init__(self, raw: Any, kind: str):
        self.raw, self.kind = raw, kind

    def _sql(self, sql: str) -> str:
        if self.kind == "sqlite":
            return sql
        s = sql
        if re.search(r"INSERT\s+OR\s+IGNORE", s, re.I):
            s = re.sub(r"INSERT\s+OR\s+IGNORE", "INSERT", s, flags=re.I) + " ON CONFLICT DO NOTHING"
        s = s.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
        return s.replace("?", "%s")

    def execute(self, sql: str, params: tuple | list = ()) -> int:
        cur = self.raw.cursor()
        cur.execute(self._sql(sql), tuple(params))
        n = cur.rowcount
        cur.close()
        return n

    def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        cur = self.raw.cursor()
        cur.execute(self._sql(sql), tuple(params))
        cols = [d[0] for d in cur.description or []]
        rows = [dict(zip(cols, r, strict=False)) for r in cur.fetchall()]
        cur.close()
        return rows


@contextmanager
def connect(name: str, schema: str = "") -> Iterator[_Conn]:
    """Open a transaction on store ``name`` (SQLite file name / logical name)."""
    kind = backend()
    with _LOCK:
        if kind == "postgres":
            import psycopg  # type: ignore  # optional dependency, only with DATABASE_URL

            raw = psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10)
        else:
            raw = sqlite3.connect(data_dir() / f"{name}.db", timeout=10)
        conn = _Conn(raw, kind)
        try:
            key = f"{kind}:{name}:{'' if kind == 'postgres' else data_dir()}:{hash(schema)}"
            if schema and key not in _INIT_DONE:
                for stmt in [s.strip() for s in schema.split(";") if s.strip()]:
                    conn.execute(stmt)
                _INIT_DONE.add(key)
            yield conn
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()


def reset_schema_cache() -> None:
    """Tests: force schema re-creation (e.g. after switching FPL_DATA_DIR)."""
    _INIT_DONE.clear()

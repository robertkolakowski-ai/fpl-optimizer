"""db.py: SQLite backend roundtrip, SQL dialect rewriting, per-data-dir isolation."""
from __future__ import annotations

from fpl_optimizer import db

SCHEMA = "CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY, v TEXT NOT NULL)"


def test_sqlite_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert db.backend() == "sqlite"
    with db.connect("unit", SCHEMA) as c:
        c.execute("INSERT OR IGNORE INTO t (k, v) VALUES (?, ?)", (1, "a"))
        c.execute("INSERT OR IGNORE INTO t (k, v) VALUES (?, ?)", (1, "b"))
        c.execute("INSERT INTO t (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v", (2, "x"))
        c.execute("INSERT INTO t (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v", (2, "y"))
        rows = c.query("SELECT k, v FROM t ORDER BY k")
    assert rows == [{"k": 1, "v": "a"}, {"k": 2, "v": "y"}]
    assert (tmp_path / "unit.db").exists()


def test_data_dir_isolation(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for sub, val in (("a", "one"), ("b", "two")):
        monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path / sub))
        with db.connect("iso", SCHEMA) as c:
            c.execute("INSERT INTO t (k, v) VALUES (?, ?)", (1, val))
    monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path / "a"))
    with db.connect("iso", SCHEMA) as c:
        assert c.query("SELECT v FROM t")[0]["v"] == "one"


def test_postgres_dialect_rewrite(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h/db")
    assert db.backend() == "postgres"
    conn = db._Conn.__new__(db._Conn)
    conn.kind = "postgres"
    assert conn._sql("INSERT OR IGNORE INTO t (a) VALUES (?)") == "INSERT INTO t (a) VALUES (%s) ON CONFLICT DO NOTHING"

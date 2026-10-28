"""Persistent long-term memory (SQLite): user facts + conversation log."""
from __future__ import annotations

import datetime as dt
import sqlite3
import threading

from .config import Config

_DB = Config.DATA_DIR / "memory.db"
_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(_DB, check_same_thread=False)
    c.execute("CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, key TEXT UNIQUE, value TEXT, updated TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, ts TEXT, role TEXT, content TEXT, channel TEXT)")
    return c


_db = _conn()


def remember(key: str, value: str) -> None:
    with _lock:
        _db.execute("INSERT INTO facts(key,value,updated) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
                    (key.strip().lower(), value.strip(), dt.datetime.now().isoformat(timespec="minutes")))
        _db.commit()


def forget(key: str) -> int:
    with _lock:
        n = _db.execute("DELETE FROM facts WHERE key LIKE ?", (f"%{key.lower()}%",)).rowcount
        _db.commit()
        return n


def search(query: str) -> list[tuple]:
    like = f"%{query.lower()}%"
    return _db.execute("SELECT key,value,updated FROM facts WHERE key LIKE ? OR lower(value) LIKE ?", (like, like)).fetchall()


def all_facts(limit: int = 200) -> list[tuple]:
    return _db.execute("SELECT key,value FROM facts ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()


def log(role: str, content: str, channel: str = "cli") -> None:
    with _lock:
        _db.execute("INSERT INTO history(ts,role,content,channel) VALUES(?,?,?,?)",
                    (dt.datetime.now().isoformat(timespec="seconds"), role, content, channel))
        _db.commit()


def recent_history(n: int = 10) -> list[dict]:
    rows = _db.execute("SELECT role,content FROM history ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def search_history(query: str, limit: int = 15) -> list[tuple]:
    return _db.execute("SELECT ts,role,content FROM history WHERE content LIKE ? ORDER BY id DESC LIMIT ?",
                       (f"%{query}%", limit)).fetchall()

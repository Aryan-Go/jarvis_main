"""Persistent long-term memory (SQLite): user facts + multi-session conversation log."""
from __future__ import annotations

import datetime as dt
import re
import sqlite3
import threading
import uuid

from .config import Config

_DB = Config.DATA_DIR / "memory.db"
_lock = threading.Lock()


def _now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _conn() -> sqlite3.Connection:
    Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(_DB, check_same_thread=False)
    c.execute("CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, key TEXT UNIQUE, value TEXT, updated TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, ts TEXT, role TEXT, content TEXT, channel TEXT)")
    c.execute(
        "CREATE TABLE IF NOT EXISTS sessions ("
        "id TEXT PRIMARY KEY, title TEXT, created_at TEXT, updated_at TEXT)"
    )
    c.execute(
        "CREATE TABLE IF NOT EXISTS episodes ("
        "id INTEGER PRIMARY KEY, ts TEXT, query TEXT, query_class TEXT, "
        "tools_used TEXT, outcome TEXT, latency_ms INTEGER, success INTEGER DEFAULT 1)"
    )
    cols = {r[1] for r in c.execute("PRAGMA table_info(history)").fetchall()}
    if "session_id" not in cols:
        c.execute("ALTER TABLE history ADD COLUMN session_id TEXT DEFAULT 'default'")
        c.execute("UPDATE history SET session_id = 'default' WHERE session_id IS NULL OR session_id = ''")

    has_history = c.execute("SELECT 1 FROM history LIMIT 1").fetchone() is not None
    has_default = c.execute("SELECT 1 FROM sessions WHERE id = 'default'").fetchone() is not None
    if has_history and not has_default:
        ts_row = c.execute("SELECT MIN(ts), MAX(ts) FROM history WHERE session_id = 'default'").fetchone()
        created = (ts_row and ts_row[0]) or _now_iso()
        updated = (ts_row and ts_row[1]) or created
        c.execute(
            "INSERT INTO sessions(id, title, created_at, updated_at) VALUES(?,?,?,?)",
            ("default", "Previous Chats", created, updated),
        )
    try:
        c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(key, value)")
        c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(query, tools_used, outcome)")
        if c.execute("SELECT 1 FROM facts_fts LIMIT 1").fetchone() is None and c.execute("SELECT 1 FROM facts LIMIT 1").fetchone() is not None:
            c.execute("INSERT INTO facts_fts(key, value) SELECT key, value FROM facts")
        if c.execute("SELECT 1 FROM episodes_fts LIMIT 1").fetchone() is None and c.execute("SELECT 1 FROM episodes WHERE success = 1 LIMIT 1").fetchone() is not None:
            c.execute("INSERT INTO episodes_fts(query, tools_used, outcome) SELECT query, tools_used, outcome FROM episodes WHERE success = 1")
    except sqlite3.OperationalError:
        pass
    c.commit()
    return c


_db = _conn()

_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "what",
    "how", "can", "you", "please", "jarvis", "are", "was", "were", "will",
    "about", "into", "your", "just", "now", "then", "than", "make", "open",
}


def _fts_query(text: str) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(tok) < 2 or tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
        if len(tokens) >= 10:
            break
    return " OR ".join(tokens)


def remember(key: str, value: str) -> None:
    clean_k = key.strip().lower()
    clean_v = value.strip()
    with _lock:
        _db.execute(
            "INSERT INTO facts(key,value,updated) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
            (clean_k, clean_v, dt.datetime.now().isoformat(timespec="minutes")),
        )
        try:
            _db.execute("DELETE FROM facts_fts WHERE key = ?", (clean_k,))
            _db.execute("INSERT INTO facts_fts(key, value) VALUES(?, ?)", (clean_k, clean_v))
        except sqlite3.OperationalError:
            pass
        _db.commit()


def forget(key: str) -> int:
    like = f"%{key.lower()}%"
    with _lock:
        n = _db.execute("DELETE FROM facts WHERE key LIKE ?", (like,)).rowcount
        try:
            _db.execute("DELETE FROM facts_fts WHERE key LIKE ?", (like,))
        except sqlite3.OperationalError:
            pass
        _db.commit()
        return n


def retrieve_relevant_facts(query: str, limit: int = 10, core_recent: int = 5) -> list[tuple[str, str]]:
    """Retrieve query-matched facts via FTS5 BM25 merged with most recently updated core facts."""
    fts_q = _fts_query(query)
    if not fts_q:
        return all_facts(limit=limit)
    matched: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    with _lock:
        try:
            rows = _db.execute(
                "SELECT key, value FROM facts_fts WHERE facts_fts MATCH ? ORDER BY bm25(facts_fts) LIMIT ?",
                (fts_q, limit),
            ).fetchall()
            for k, v in rows:
                if k not in seen_keys:
                    seen_keys.add(k)
                    matched.append((k, v))
        except sqlite3.OperationalError:
            rows = _db.execute(
                "SELECT key, value FROM facts ORDER BY updated DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return rows
        recent_rows = _db.execute(
            "SELECT key, value FROM facts ORDER BY updated DESC LIMIT ?",
            (max(core_recent, limit),),
        ).fetchall()
    merged = list(matched)
    recent_added = 0
    for k, v in recent_rows:
        if len(merged) >= limit:
            break
        if k in seen_keys:
            continue
        if matched and recent_added >= core_recent:
            break
        seen_keys.add(k)
        merged.append((k, v))
        recent_added += 1
    return merged[:limit]


def record_episode(
    query: str,
    query_class: str,
    tools_used: list[str],
    outcome: str,
    latency_ms: int,
    success: bool = True,
) -> None:
    """Record a completed tool-using episode for future few-shot retrieval."""
    clean_q = re.sub(r"\s+", " ", (query or "")).strip()[:240]
    if not clean_q:
        return
    tools_str = ", ".join(tools_used[:12])
    clean_out = re.sub(r"\s+", " ", (outcome or "")).strip()[:240]
    now = _now_iso()
    with _lock:
        _db.execute(
            "INSERT INTO episodes(ts, query, query_class, tools_used, outcome, latency_ms, success) "
            "VALUES(?,?,?,?,?,?,?)",
            (now, clean_q, query_class, tools_str, clean_out, int(latency_ms), 1 if success else 0),
        )
        if success:
            try:
                _db.execute(
                    "INSERT INTO episodes_fts(query, tools_used, outcome) VALUES(?,?,?)",
                    (clean_q, tools_str, clean_out),
                )
            except sqlite3.OperationalError:
                pass
        _db.execute(
            "DELETE FROM episodes WHERE id NOT IN (SELECT id FROM episodes ORDER BY id DESC LIMIT 500)"
        )
        _db.commit()


def retrieve_similar_episodes(query: str, limit: int = 2) -> list[dict]:
    """Retrieve proven past tool workflows matching the user's request via FTS5 BM25."""
    fts_q = _fts_query(query)
    if not fts_q:
        return []
    with _lock:
        try:
            rows = _db.execute(
                "SELECT e.query, e.tools_used, e.outcome, e.latency_ms "
                "FROM episodes_fts f "
                "JOIN episodes e ON e.query = f.query AND e.tools_used = f.tools_used AND e.success = 1 "
                "WHERE episodes_fts MATCH ? "
                "ORDER BY bm25(episodes_fts), e.id DESC LIMIT ?",
                (fts_q, limit * 2),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    out: list[dict] = []
    seen: set[str] = set()
    for q, tools_str, outcome, lat in rows:
        if q in seen:
            continue
        seen.add(q)
        out.append({
            "query": q,
            "tools_used": tools_str,
            "outcome": outcome,
            "latency_ms": int(lat or 0),
        })
        if len(out) >= limit:
            break
    return out


def search(query: str) -> list[tuple]:
    like = f"%{query.lower()}%"
    with _lock:
        return _db.execute(
            "SELECT key,value,updated FROM facts WHERE key LIKE ? OR lower(value) LIKE ?",
            (like, like),
        ).fetchall()


def all_facts(limit: int = 200) -> list[tuple]:
    with _lock:
        return _db.execute("SELECT key,value FROM facts ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()


def all_facts_detailed(limit: int = 200) -> list[dict]:
    with _lock:
        rows = _db.execute(
            "SELECT key, value, updated FROM facts ORDER BY updated DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [{"key": k, "value": v, "updated": u or ""} for k, v, u in rows]


def _ensure_session_unlocked(session_id: str, title: str = "New Chat") -> None:
    sid = (session_id or "default").strip() or "default"
    row = _db.execute("SELECT 1 FROM sessions WHERE id = ?", (sid,)).fetchone()
    if row is None:
        now = _now_iso()
        _db.execute(
            "INSERT INTO sessions(id, title, created_at, updated_at) VALUES(?,?,?,?)",
            (sid, title, now, now),
        )


def create_session(title: str = "New Chat") -> dict:
    sid = uuid.uuid4().hex[:12]
    now = _now_iso()
    clean_title = (title or "New Chat").strip()[:80] or "New Chat"
    with _lock:
        _db.execute(
            "INSERT INTO sessions(id, title, created_at, updated_at) VALUES(?,?,?,?)",
            (sid, clean_title, now, now),
        )
        _db.commit()
    return {
        "id": sid,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
        "preview": "",
    }


def list_sessions(limit: int = 50) -> list[dict]:
    with _lock:
        rows = _db.execute(
            """
            SELECT s.id, s.title, s.created_at, s.updated_at,
                   COUNT(h.id) AS msg_count,
                   COALESCE((SELECT h2.content FROM history h2 WHERE h2.session_id = s.id ORDER BY h2.id DESC LIMIT 1), '') AS preview
            FROM sessions s
            LEFT JOIN history h ON h.session_id = s.id
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": sid,
                "title": title or "New Chat",
                "created_at": created_at or "",
                "updated_at": updated_at or "",
                "message_count": int(cnt or 0),
                "preview": re.sub(r"\s+", " ", str(preview or "")).strip()[:90],
            }
            for sid, title, created_at, updated_at, cnt, preview in rows
        ]


def get_session_messages(session_id: str, limit: int = 120) -> list[dict]:
    sid = (session_id or "default").strip() or "default"
    with _lock:
        rows = _db.execute(
            "SELECT id, ts, role, content FROM history WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (sid, limit),
        ).fetchall()
        return [
            {"id": mid, "ts": ts or "", "role": role, "content": content}
            for mid, ts, role, content in reversed(rows)
        ]


def rename_session(session_id: str, title: str) -> None:
    sid = (session_id or "").strip()
    clean_title = re.sub(r"\s+", " ", (title or "")).strip()[:80]
    if not sid or not clean_title:
        return
    with _lock:
        _db.execute("UPDATE sessions SET title = ? WHERE id = ?", (clean_title, sid))
        _db.commit()


def delete_session(session_id: str) -> None:
    sid = (session_id or "").strip()
    if not sid:
        return
    with _lock:
        _db.execute("DELETE FROM history WHERE session_id = ?", (sid,))
        _db.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        _db.commit()


def log(role: str, content: str, channel: str = "cli", session_id: str = "default") -> None:
    sid = (session_id or "default").strip() or "default"
    now = _now_iso()
    with _lock:
        _ensure_session_unlocked(sid, "Previous Chats" if sid == "default" else "New Chat")
        _db.execute(
            "INSERT INTO history(ts,role,content,channel,session_id) VALUES(?,?,?,?,?)",
            (now, role, content, channel, sid),
        )
        _db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, sid))
        if role == "user":
            row = _db.execute("SELECT title FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row and (row[0] or "New Chat") == "New Chat":
                auto = re.sub(r"\s+", " ", str(content or "")).strip()[:44]
                if auto:
                    if len(str(content or "").strip()) > 44:
                        auto = auto.rstrip() + "…"
                    _db.execute("UPDATE sessions SET title = ? WHERE id = ?", (auto, sid))
        _db.commit()


def recent_history(n: int = 10, session_id: str | None = None) -> list[dict]:
    with _lock:
        if session_id:
            rows = _db.execute(
                "SELECT role,content FROM history WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, n),
            ).fetchall()
        else:
            rows = _db.execute("SELECT role,content FROM history ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]


def search_history(query: str, limit: int = 15) -> list[tuple]:
    with _lock:
        return _db.execute(
            "SELECT ts,role,content FROM history WHERE content LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{query}%", limit),
        ).fetchall()

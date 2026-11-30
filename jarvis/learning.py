"""OpenJarvis-inspired trace-driven learning: TraceStore, TraceAnalyzer & TraceDrivenPolicy."""
from __future__ import annotations

import datetime as dt
import re
import sqlite3
import threading

from .config import Config

_DB = Config.DATA_DIR / "memory.db"
_lock = threading.Lock()


def _now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _conn() -> sqlite3.Connection:
    Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(_DB, check_same_thread=False)
    c.execute(
        "CREATE TABLE IF NOT EXISTS traces ("
        "id INTEGER PRIMARY KEY, "
        "ts TEXT, "
        "query_class TEXT, "
        "provider TEXT, "
        "model TEXT, "
        "latency_ms INTEGER, "
        "steps INTEGER, "
        "tool_count INTEGER, "
        "success INTEGER, "
        "error_type TEXT)"
    )
    c.commit()
    return c


_db = _conn()


def classify_query(user_text: str, active_tools: list[dict], use_qa_model: bool) -> str:
    """Classify a request into a routing category with zero LLM overhead."""
    low = (user_text or "").strip().lower()
    if use_qa_model:
        if any(k in low for k in ("research", "compare", "latest", "news", "price", "today", "current", "explain")):
            return "research"
        return "qa"
    if re.search(r"\b(pdf|image|diagram|picture|file|folder|document|desktop|downloads|read|write|create)\b", low):
        return "files"
    if re.search(r"\b(brave|chrome|safari|arc|browser|tab|tabs|youtube|google|website|url|open in browser)\b", low):
        return "browser"
    if re.search(r"\b(volume|brightness|wifi|wi-fi|bluetooth|battery|cpu|ram|disk|timer|reminder|quit|close app)\b", low):
        return "system"
    tool_names = {t.get("function", {}).get("name", "") for t in (active_tools or [])}
    if "ui_automate" in tool_names or "open_app" in tool_names:
        return "app_ui"
    return "general"


def record_trace(
    query_class: str,
    provider: str,
    model: str,
    latency_ms: int,
    steps: int,
    tool_count: int,
    success: bool,
    error_type: str = "",
) -> None:
    """Persist an execution trace in TraceStore and keep table bounded."""
    with _lock:
        _db.execute(
            "INSERT INTO traces(ts, query_class, provider, model, latency_ms, steps, tool_count, success, error_type) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (
                _now_iso(),
                query_class or "general",
                provider or "",
                model or "",
                max(0, int(latency_ms)),
                max(1, int(steps)),
                max(0, int(tool_count)),
                1 if success else 0,
                (error_type or "")[:120],
            ),
        )
        _db.execute(
            "DELETE FROM traces WHERE id NOT IN (SELECT id FROM traces ORDER BY id DESC LIMIT 2000)"
        )
        _db.commit()


def compute_model_scores(query_class: str | None = None, days: int = 30) -> list[dict]:
    """TraceAnalyzer: aggregate per-model success rate, latency, steps and composite efficiency reward."""
    since = (dt.datetime.now() - dt.timedelta(days=max(1, days))).isoformat(timespec="seconds")
    with _lock:
        if query_class:
            rows = _db.execute(
                "SELECT provider, model, COUNT(*), AVG(success), AVG(latency_ms), AVG(steps) "
                "FROM traces WHERE ts >= ? AND query_class = ? AND model != '' "
                "GROUP BY provider, model",
                (since, query_class),
            ).fetchall()
        else:
            rows = _db.execute(
                "SELECT provider, model, COUNT(*), AVG(success), AVG(latency_ms), AVG(steps) "
                "FROM traces WHERE ts >= ? AND model != '' "
                "GROUP BY provider, model",
                (since,),
            ).fetchall()
    scored: list[dict] = []
    for provider, model, samples, succ, avg_lat, avg_steps in rows:
        success_rate = float(succ or 0.0)
        lat_ms = float(avg_lat or 0.0)
        steps_f = float(avg_steps or 1.0)
        reward = (
            0.60 * success_rate
            + 0.30 * max(0.0, 1.0 - lat_ms / 15000.0)
            + 0.10 * max(0.0, 1.0 - max(0.0, steps_f - 1.0) / 8.0)
        )
        scored.append(
            {
                "provider": provider or "",
                "model": model or "",
                "samples": int(samples or 0),
                "success_rate": round(success_rate, 3),
                "avg_latency_ms": int(round(lat_ms)),
                "avg_steps": round(steps_f, 2),
                "reward": round(reward, 4),
            }
        )
    scored.sort(key=lambda r: (r["reward"], r["samples"]), reverse=True)
    return scored


def select_best_model(
    query_class: str,
    candidates: list[tuple[str, str]],
    min_samples: int = 3,
) -> tuple[str, str] | None:
    """TraceDrivenPolicy: choose the highest-reward candidate when backed by sufficient trace evidence."""
    clean_cands = [(p, m) for p, m in (candidates or []) if p and m]
    if len(clean_cands) < 2:
        return None
    scores = compute_model_scores(query_class=query_class)
    score_map = {(r["provider"], r["model"]): r for r in scores}
    default_cand = clean_cands[0]
    default_score = score_map.get(default_cand)
    best_non_default: tuple[tuple[str, str], dict] | None = None
    for cand in clean_cands[1:]:
        st = score_map.get(cand)
        if not st or st["samples"] < min_samples or st["success_rate"] < 0.75:
            continue
        if best_non_default is None or st["reward"] > best_non_default[1]["reward"]:
            best_non_default = (cand, st)
    if best_non_default is None:
        return None
    cand, st = best_non_default
    if default_score is None or default_score["samples"] < min_samples:
        return cand if st["reward"] >= 0.75 else None
    if st["reward"] - default_score["reward"] >= 0.05:
        return cand
    return None


def learning_summary(days: int = 30) -> str:
    """Return a concise summary of learned routing performance and top episodic shortcuts."""
    overall = compute_model_scores(query_class=None, days=days)
    with _lock:
        total_row = _db.execute("SELECT COUNT(*) FROM traces").fetchone()
        ep_rows = _db.execute(
            "SELECT query, tools_used, latency_ms FROM episodes WHERE success = 1 ORDER BY id DESC LIMIT 5"
        ).fetchall() if _db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episodes'"
        ).fetchone() else []
    total = int(total_row[0]) if total_row else 0
    lines = [f"TraceStore: {total} total recorded traces (last {days}d window)"]
    if overall:
        lines.append("Model Efficiency (0.60*success + 0.30*speed + 0.10*steps):")
        for r in overall[:6]:
            lines.append(
                f"- {r['provider']}/{r['model']}: reward={r['reward']:.3f}, "
                f"success={int(r['success_rate']*100)}%, avg={r['avg_latency_ms']}ms, "
                f"steps={r['avg_steps']}, n={r['samples']}"
            )
    else:
        lines.append("- No model traces recorded yet.")
    if ep_rows:
        lines.append("Recent Learned Workflows:")
        for q, tools_str, lat in ep_rows:
            lines.append(f"- \"{q[:60]}\" -> [{tools_str}] ({lat}ms)")
    return "\n".join(lines)

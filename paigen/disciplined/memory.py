"""
PaiGen AI v8.0: Controlled Context & Provenance Memory
Architect: Arjun Singh

Separates human-editable context & preferences completely from AI model weights:
- Every memory stores `source`, `category`, `scope`, `created_at`, `updated_at`.
- Supports full Inspect, Edit, and Forget (by ID or scope).
- Active project & current task live in explicit structured context.
- External signals (build failures, calendar reminders, git branch, idle return)
  are OPT-IN ONLY (disabled by default until Arjun enables them).
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional


VALID_CATEGORIES = frozenset({"preference", "context", "fact", "task", "signal"})
DEFAULT_SIGNALS = (
    "build_failure",
    "calendar_reminder",
    "git_branch",
    "user_returned",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class ProvenanceMemory:
    """SQLite provenance memory with explicit opt-in signal gates."""

    def __init__(self, db_path: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path else root / "data" / "provenance_memory.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path), timeout=10)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _init_db(self) -> None:
        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'fact',
                    source TEXT NOT NULL DEFAULT 'user_explicit',
                    scope TEXT NOT NULL DEFAULT 'global',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS opt_in_signals (
                    signal_type TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS active_context (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    project_name TEXT NOT NULL DEFAULT '',
                    repo_path TEXT NOT NULL DEFAULT '',
                    current_task TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            for sig in DEFAULT_SIGNALS:
                con.execute(
                    "INSERT OR IGNORE INTO opt_in_signals (signal_type, enabled, updated_at) VALUES (?, 0, ?)",
                    (sig, now),
                )
            con.execute(
                "INSERT OR IGNORE INTO active_context (id, project_name, repo_path, current_task, updated_at) VALUES (1, '', '', '', ?)",
                (now,),
            )

    # ── Memory CRUD: Remember / Inspect / Edit / Forget ───────────────────────
    def remember(
        self,
        key: str,
        value: str,
        source: str = "user_explicit",
        category: str = "fact",
        scope: str = "global",
        pinned: bool = False,
    ) -> Dict[str, Any]:
        clean_key = (key or "").strip()
        clean_val = (value or "").strip()
        clean_src = (source or "user_explicit").strip()
        clean_cat = (category or "fact").strip().lower()
        clean_scope = (scope or "global").strip()
        if not clean_key or not clean_val:
            raise ValueError("Memory key and value are required.")
        if clean_cat not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category '{clean_cat}'. Expected one of {sorted(VALID_CATEGORIES)}.")

        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO memories (key, value, category, source, scope, pinned, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_key, clean_val, clean_cat, clean_src, clean_scope, 1 if pinned else 0, now, now),
            )
            mem_id = int(cur.lastrowid)
        return self.get(mem_id)

    def get(self, memory_id: int) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM memories WHERE id = ?", (int(memory_id),)).fetchone()
            if row is None:
                raise KeyError(f"Memory id {memory_id} not found.")
            return self._row_to_dict(row)

    def inspect(
        self,
        query: str = "",
        category: Optional[str] = None,
        scope: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(key LIKE ? OR value LIKE ? OR source LIKE ?)")
            params.extend([like, like, like])
        if category:
            clauses.append("category = ?")
            params.append(category.strip().lower())
        if scope:
            clauses.append("scope = ?")
            params.append(scope.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM memories {where} ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ?"
        params.append(max(1, min(200, int(limit))))
        with self._lock, self._conn() as con:
            rows = con.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def edit(
        self,
        memory_id: int,
        value: Optional[str] = None,
        key: Optional[str] = None,
        source: Optional[str] = None,
        category: Optional[str] = None,
        scope: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> Dict[str, Any]:
        existing = self.get(memory_id)
        new_cat = (category if category is not None else existing["category"]).strip().lower()
        if new_cat not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category '{new_cat}'.")
        new_key = (key if key is not None else existing["key"]).strip()
        new_val = (value if value is not None else existing["value"]).strip()
        new_src = (source if source is not None else existing["source"]).strip()
        new_scope = (scope if scope is not None else existing["scope"]).strip()
        new_pinned = existing["pinned"] if pinned is None else bool(pinned)
        if not new_key or not new_val:
            raise ValueError("Memory key and value cannot be empty.")

        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute(
                """
                UPDATE memories
                SET key = ?, value = ?, category = ?, source = ?, scope = ?, pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_key, new_val, new_cat, new_src, new_scope, 1 if new_pinned else 0, now, int(memory_id)),
            )
        return self.get(memory_id)

    def forget(self, memory_id: int) -> bool:
        with self._lock, self._conn() as con:
            cur = con.execute("DELETE FROM memories WHERE id = ?", (int(memory_id),))
            return cur.rowcount > 0

    def forget_scope(self, scope: str) -> int:
        with self._lock, self._conn() as con:
            cur = con.execute("DELETE FROM memories WHERE scope = ?", (scope.strip(),))
            return int(cur.rowcount)

    # ── Active Context ────────────────────────────────────────────────────────
    def set_active_context(
        self,
        project_name: Optional[str] = None,
        repo_path: Optional[str] = None,
        current_task: Optional[str] = None,
    ) -> Dict[str, Any]:
        cur_ctx = self.get_active_context()
        now = _utc_now()
        proj = cur_ctx["project_name"] if project_name is None else project_name.strip()
        repo = cur_ctx["repo_path"] if repo_path is None else repo_path.strip()
        task = cur_ctx["current_task"] if current_task is None else current_task.strip()
        with self._lock, self._conn() as con:
            con.execute(
                """
                UPDATE active_context
                SET project_name = ?, repo_path = ?, current_task = ?, updated_at = ?
                WHERE id = 1
                """,
                (proj, repo, task, now),
            )
        return self.get_active_context()

    def get_active_context(self) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM active_context WHERE id = 1").fetchone()
            return {
                "project_name": row["project_name"] if row else "",
                "repo_path": row["repo_path"] if row else "",
                "current_task": row["current_task"] if row else "",
                "updated_at": row["updated_at"] if row else "",
            }

    # ── Opt-In Signals (Strictly Disabled Until User Enables) ─────────────────
    def set_signal_opt_in(self, signal_type: str, enabled: bool) -> Dict[str, Any]:
        sig = (signal_type or "").strip().lower()
        if not sig:
            raise ValueError("signal_type is required.")
        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO opt_in_signals (signal_type, enabled, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(signal_type) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at
                """,
                (sig, 1 if enabled else 0, now),
            )
        return self.list_signal_opt_ins()

    def is_signal_opted_in(self, signal_type: str) -> bool:
        sig = (signal_type or "").strip().lower()
        with self._lock, self._conn() as con:
            row = con.execute("SELECT enabled FROM opt_in_signals WHERE signal_type = ?", (sig,)).fetchone()
            return bool(row and row["enabled"])

    def list_signal_opt_ins(self) -> Dict[str, bool]:
        with self._lock, self._conn() as con:
            rows = con.execute("SELECT signal_type, enabled FROM opt_in_signals ORDER BY signal_type").fetchall()
            return {r["signal_type"]: bool(r["enabled"]) for r in rows}

    def ingest_signal(
        self,
        signal_type: str,
        payload: Dict[str, Any],
        source: str = "local_hook",
    ) -> Dict[str, Any]:
        """Stores an external signal ONLY if the user has explicitly opted in."""
        sig = (signal_type or "").strip().lower()
        if not self.is_signal_opted_in(sig):
            return {
                "accepted": False,
                "reason": f"Signal '{sig}' is not opted in. Enable it explicitly first.",
                "signal_type": sig,
            }
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                "INSERT INTO signal_events (signal_type, source, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (sig, (source or "local_hook").strip(), json.dumps(payload or {}, ensure_ascii=False), now),
            )
            event_id = int(cur.lastrowid)
        return {
            "accepted": True,
            "event_id": event_id,
            "signal_type": sig,
            "source": source,
            "payload": payload or {},
            "created_at": now,
        }

    def recent_signals(self, signal_type: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            if signal_type:
                rows = con.execute(
                    "SELECT * FROM signal_events WHERE signal_type = ? ORDER BY id DESC LIMIT ?",
                    (signal_type.strip().lower(), max(1, min(100, int(limit)))),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM signal_events ORDER BY id DESC LIMIT ?",
                    (max(1, min(100, int(limit))),),
                ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append({
                "id": r["id"],
                "signal_type": r["signal_type"],
                "source": r["source"],
                "payload": json.loads(r["payload_json"] or "{}"),
                "created_at": r["created_at"],
            })
        return out

    # ── Prompt-Safe Context Snapshot ──────────────────────────────────────────
    def build_context_snapshot(self, max_memories: int = 8) -> Dict[str, Any]:
        ctx = self.get_active_context()
        opt_ins = self.list_signal_opt_ins()
        mems = self.inspect(limit=max_memories)
        formatted_lines = [
            f"- [{m['category']} | src={m['source']} | {m['updated_at'][:10]}] {m['key']}: {m['value']}"
            for m in mems
        ]
        # Include ONLY opted-in recent signals
        allowed_sigs = [s for s in self.recent_signals(limit=5) if opt_ins.get(s["signal_type"], False)]
        return {
            "active_context": ctx,
            "opted_in_signals": [k for k, v in opt_ins.items() if v],
            "memories": mems,
            "signals": allowed_sigs,
            "provenance_block": "\n".join(formatted_lines),
        }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "key": row["key"],
            "value": row["value"],
            "category": row["category"],
            "source": row["source"],
            "scope": row["scope"],
            "pinned": bool(row["pinned"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

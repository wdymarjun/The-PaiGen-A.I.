"""
PaiGen AI v8.0: Rule-Based Proactive Engine (Suggest-Only)
Architect: Arjun Singh

Proactive behavior is strictly driven by explicit user-chosen rules:
- Example: "Tell me if my build fails" (`build_failure`).
- Example: "Remind me about this task when I return" (`user_returned`).
- Example: "Remind me before a calendar event" (`calendar_reminder`).

Hard Safety Invariant:
Every emitted item is a SUGGESTION (`action_mode='suggest'`). This engine NEVER
executes code, edits files, pushes commits, sends messages, or alters settings.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class ProactiveRuleEngine:
    """SQLite-backed rule engine that produces cooldown-guarded suggestions only."""

    def __init__(self, db_path: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path else root / "data" / "proactive_rules.db"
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
        with self._lock, self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    trigger_type TEXT NOT NULL,
                    condition_json TEXT NOT NULL DEFAULT '{}',
                    suggestion_template TEXT NOT NULL,
                    proposed_action TEXT NOT NULL DEFAULT '',
                    cooldown_sec REAL NOT NULL DEFAULT 120.0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_fired_ts REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS suggestions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_id INTEGER NOT NULL,
                    rule_name TEXT NOT NULL,
                    trigger_type TEXT NOT NULL,
                    action_mode TEXT NOT NULL DEFAULT 'suggest',
                    suggestion_text TEXT NOT NULL,
                    proposed_action TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL,
                    signal_payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                )
                """
            )

    def seed_default_rules(self) -> List[Dict[str, Any]]:
        """Seeds three transparent starter rules (idempotent; does not overwrite edits)."""
        defaults = [
            (
                "Tell me if my build fails",
                "build_failure",
                {"min_exit_code": 1},
                "Build failed in {project}: {summary}. Want me to inspect the failure on a clean branch?",
                "workflow:inspect_and_plan",
                60.0,
            ),
            (
                "Remind me about this task when I return",
                "user_returned",
                {"min_away_sec": 300},
                "Welcome back. Active task: {current_task}. Shall we resume?",
                "context:resume_task",
                300.0,
            ),
            (
                "Remind me before a calendar event",
                "calendar_reminder",
                {"max_minutes_until": 30},
                "Upcoming in {minutes_until}m: {title}.",
                "calendar:review",
                300.0,
            ),
        ]
        for name, trig, cond, tmpl, prop, cd in defaults:
            if not self.get_rule_by_name(name):
                self.add_rule(name, trig, tmpl, condition=cond, proposed_action=prop, cooldown_sec=cd)
        return self.list_rules()

    def add_rule(
        self,
        name: str,
        trigger_type: str,
        suggestion_template: str,
        condition: Optional[Dict[str, Any]] = None,
        proposed_action: str = "",
        cooldown_sec: float = 120.0,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        clean_name = (name or "").strip()
        clean_trig = (trigger_type or "").strip().lower()
        clean_tmpl = (suggestion_template or "").strip()
        if not clean_name or not clean_trig or not clean_tmpl:
            raise ValueError("name, trigger_type, and suggestion_template are required.")
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO rules
                    (name, trigger_type, condition_json, suggestion_template, proposed_action, cooldown_sec, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    clean_trig,
                    json.dumps(condition or {}),
                    clean_tmpl,
                    (proposed_action or "").strip(),
                    max(0.0, float(cooldown_sec)),
                    1 if enabled else 0,
                    now,
                ),
            )
            rid = int(cur.lastrowid)
        return self.get_rule(rid)

    def get_rule(self, rule_id: int) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM rules WHERE id = ?", (int(rule_id),)).fetchone()
            if row is None:
                raise KeyError(f"Rule id {rule_id} not found.")
            return self._rule_dict(row)

    def get_rule_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM rules WHERE name = ?", ((name or "").strip(),)).fetchone()
            return self._rule_dict(row) if row else None

    def set_rule_enabled(self, rule_id: int, enabled: bool) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            con.execute("UPDATE rules SET enabled = ? WHERE id = ?", (1 if enabled else 0, int(rule_id)))
        return self.get_rule(rule_id)

    def delete_rule(self, rule_id: int) -> bool:
        with self._lock, self._conn() as con:
            cur = con.execute("DELETE FROM rules WHERE id = ?", (int(rule_id),))
            return cur.rowcount > 0

    def list_rules(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute("SELECT * FROM rules ORDER BY id ASC").fetchall()
            return [self._rule_dict(r) for r in rows]

    @staticmethod
    def _matches(condition: Dict[str, Any], payload: Dict[str, Any]) -> bool:
        if not condition:
            return True
        if "min_exit_code" in condition:
            if int(payload.get("exit_code", 1)) < int(condition["min_exit_code"]):
                return False
        if "min_away_sec" in condition:
            if float(payload.get("away_sec", 0.0)) < float(condition["min_away_sec"]):
                return False
        if "max_minutes_until" in condition:
            if float(payload.get("minutes_until", 9999.0)) > float(condition["max_minutes_until"]):
                return False
        if "project_contains" in condition:
            needle = str(condition["project_contains"]).lower()
            if needle and needle not in str(payload.get("project", "")).lower():
                return False
        if "require_nonempty_task" in condition and condition["require_nonempty_task"]:
            if not str(payload.get("current_task", "")).strip():
                return False
        return True

    def evaluate_event(
        self,
        trigger_type: str,
        payload: Dict[str, Any],
        now_ts: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Matches an opted-in event against enabled rules and records SUGGESTIONS ONLY.
        Never executes any external or filesystem action.
        """
        trig = (trigger_type or "").strip().lower()
        ts = float(time.time() if now_ts is None else now_ts)
        emitted: List[Dict[str, Any]] = []
        now_iso = _utc_now()

        with self._lock, self._conn() as con:
            rows = con.execute(
                "SELECT * FROM rules WHERE enabled = 1 AND trigger_type = ? ORDER BY id ASC",
                (trig,),
            ).fetchall()
            for r in rows:
                if (ts - float(r["last_fired_ts"] or 0.0)) < float(r["cooldown_sec"] or 0.0) and float(r["last_fired_ts"] or 0.0) > 0:
                    continue
                cond = json.loads(r["condition_json"] or "{}")
                if not self._matches(cond, payload or {}):
                    continue
                safe_ctx = _SafeFormatDict({
                    "project": (payload or {}).get("project", "active project"),
                    "summary": (payload or {}).get("summary", "command returned non-zero status"),
                    "current_task": (payload or {}).get("current_task", "your task"),
                    "title": (payload or {}).get("title", "scheduled event"),
                    "minutes_until": (payload or {}).get("minutes_until", "?"),
                })
                text = r["suggestion_template"].format_map(safe_ctx)
                reason = f"Matched rule '{r['name']}' on opted-in trigger '{trig}'."
                cur = con.execute(
                    """
                    INSERT INTO suggestions
                        (rule_id, rule_name, trigger_type, action_mode, suggestion_text, proposed_action, reason, signal_payload_json, status, created_at)
                    VALUES (?, ?, ?, 'suggest', ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        int(r["id"]),
                        r["name"],
                        trig,
                        text,
                        r["proposed_action"],
                        reason,
                        json.dumps(payload or {}, ensure_ascii=False),
                        now_iso,
                    ),
                )
                con.execute("UPDATE rules SET last_fired_ts = ? WHERE id = ?", (ts, int(r["id"])))
                emitted.append({
                    "id": int(cur.lastrowid),
                    "rule_id": int(r["id"]),
                    "rule_name": r["name"],
                    "trigger_type": trig,
                    "action_mode": "suggest",
                    "auto_executed": False,
                    "suggestion_text": text,
                    "proposed_action": r["proposed_action"],
                    "reason": reason,
                    "status": "pending",
                    "created_at": now_iso,
                })
        return emitted

    def list_suggestions(self, status: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            if status:
                rows = con.execute(
                    "SELECT * FROM suggestions WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status.strip().lower(), max(1, min(100, int(limit)))),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM suggestions ORDER BY id DESC LIMIT ?",
                    (max(1, min(100, int(limit))),),
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "rule_id": int(r["rule_id"]),
                "rule_name": r["rule_name"],
                "trigger_type": r["trigger_type"],
                "action_mode": r["action_mode"],
                "auto_executed": False,
                "suggestion_text": r["suggestion_text"],
                "proposed_action": r["proposed_action"],
                "reason": r["reason"],
                "signal_payload": json.loads(r["signal_payload_json"] or "{}"),
                "status": r["status"],
                "created_at": r["created_at"],
                "decided_at": r["decided_at"],
            }
            for r in rows
        ]

    def decide_suggestion(self, suggestion_id: int, decision: str) -> Dict[str, Any]:
        dec = (decision or "").strip().lower()
        if dec not in ("accepted", "dismissed", "snoozed"):
            raise ValueError("Decision must be 'accepted', 'dismissed', or 'snoozed'.")
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                "UPDATE suggestions SET status = ?, decided_at = ? WHERE id = ?",
                (dec, now, int(suggestion_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Suggestion id {suggestion_id} not found.")
        rows = [s for s in self.list_suggestions(limit=100) if s["id"] == int(suggestion_id)]
        return rows[0]

    @staticmethod
    def _rule_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "trigger_type": row["trigger_type"],
            "condition": json.loads(row["condition_json"] or "{}"),
            "suggestion_template": row["suggestion_template"],
            "proposed_action": row["proposed_action"],
            "cooldown_sec": float(row["cooldown_sec"]),
            "enabled": bool(row["enabled"]),
            "last_fired_ts": float(row["last_fired_ts"]),
            "created_at": row["created_at"],
        }

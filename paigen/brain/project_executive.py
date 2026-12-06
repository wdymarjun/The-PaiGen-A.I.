"""
J.A.R.V.I.S.-style project executive control plane for PaiGen.

Goals become bounded plans stored in SQLite. Read-only repository operations
and test suites may run automatically. Source edits, commits, merges, pushes,
and deployments remain staged until explicitly approved.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3
import subprocess
import threading
from typing import Any, Dict, Iterator, List, Optional


class ProjectExecutive:
    SAFE_REPOSITORY_ACTIONS = {
        "status": ["git", "--no-pager", "status", "--short", "--branch"],
        "diff": ["git", "--no-pager", "diff", "--stat"],
        "log": ["git", "--no-pager", "log", "-5", "--oneline"],
        "tests": ["python", "-m", "unittest", "discover", "tests"],
    }

    def __init__(self, db_path: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path else root / "data" / "project_executive.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.db_path), timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._lock, self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS goals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    repo_path TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'planned',
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    approval_status TEXT NOT NULL DEFAULT 'not_required',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(goal_id) REFERENCES goals(id) ON DELETE CASCADE
                )
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    def create_goal(self, title: str, description: str, repo_path: str) -> Dict[str, Any]:
        clean_title = (title or "").strip()
        clean_description = (description or "").strip()
        clean_repo = str(Path(repo_path).expanduser().resolve()) if repo_path else ""
        if not clean_title:
            raise ValueError("Goal title is required")
        if not clean_repo or not Path(clean_repo).is_dir():
            raise ValueError("Repository path must point to an existing directory")

        plan = [
            {"id": 1, "name": "inspect_repository", "status": "pending", "safe": True},
            {"id": 2, "name": "detect_existing_failures", "status": "pending", "safe": True},
            {"id": 3, "name": "implement_and_validate", "status": "pending", "safe": False},
            {"id": 4, "name": "human_review", "status": "pending", "safe": False},
            {"id": 5, "name": "commit_or_deploy", "status": "pending", "safe": False},
        ]
        now = self._now()
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO goals
                    (title, description, repo_path, status, plan_json, created_at, updated_at)
                VALUES (?, ?, ?, 'planned', ?, ?, ?)
                """,
                (clean_title, clean_description, clean_repo, json.dumps(plan), now, now),
            )
            goal_id = cursor.lastrowid
        return self.get_goal(int(goal_id))

    def get_goal(self, goal_id: int) -> Dict[str, Any]:
        with self._lock, self._connection() as connection:
            row = connection.execute("SELECT * FROM goals WHERE id = ?", (goal_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown goal id: {goal_id}")
            actions = connection.execute(
                "SELECT * FROM actions WHERE goal_id = ? ORDER BY id DESC",
                (goal_id,),
            ).fetchall()
        goal = dict(row)
        goal["plan"] = json.loads(goal.pop("plan_json"))
        goal["actions"] = [
            {
                **dict(action),
                "payload": json.loads(action["payload_json"]),
                "result": json.loads(action["result_json"]),
            }
            for action in actions
        ]
        return goal

    def list_goals(self) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as connection:
            rows = connection.execute("SELECT id FROM goals ORDER BY id DESC").fetchall()
        return [self.get_goal(int(row["id"])) for row in rows]

    def run_safe_action(self, goal_id: int, action: str) -> Dict[str, Any]:
        if action not in self.SAFE_REPOSITORY_ACTIONS:
            raise ValueError("Only status, diff, log, and tests are safe automatic actions")

        goal = self.get_goal(goal_id)
        repo = Path(goal["repo_path"])
        command = list(self.SAFE_REPOSITORY_ACTIONS[action])
        timeout = 300 if action == "tests" else 30
        try:
            process = subprocess.run(
                command,
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            result = {
                "status": "success" if process.returncode == 0 else "failure",
                "exit_code": process.returncode,
                "stdout": process.stdout[-12000:],
                "stderr": process.stderr[-12000:],
            }
        except subprocess.TimeoutExpired as exc:
            result = {
                "status": "timeout",
                "stdout": str(exc.stdout or "")[-12000:],
                "stderr": str(exc.stderr or "")[-12000:],
            }

        now = self._now()
        with self._lock, self._connection() as connection:
            connection.execute(
                """
                INSERT INTO actions
                    (goal_id, action, payload_json, approval_status, result_json, created_at)
                VALUES (?, ?, '{}', 'not_required', ?, ?)
                """,
                (goal_id, action, json.dumps(result), now),
            )
            connection.execute(
                "UPDATE goals SET status = 'in_progress', updated_at = ? WHERE id = ?",
                (now, goal_id),
            )
        return result

    def stage_action(self, goal_id: int, action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        allowed = {"commit", "push", "merge", "deploy", "edit_source", "send_external"}
        if action not in allowed:
            raise ValueError(f"Unsupported staged action: {action}")

        now = self._now()
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO actions
                    (goal_id, action, payload_json, approval_status, result_json, created_at)
                VALUES (?, ?, ?, 'awaiting_approval', '{}', ?)
                """,
                (goal_id, action, json.dumps(payload or {}), now),
            )
            action_id = cursor.lastrowid
            connection.execute(
                "UPDATE goals SET status = 'awaiting_approval', updated_at = ? WHERE id = ?",
                (now, goal_id),
            )
        return {"action_id": action_id, "action": action, "approval_status": "awaiting_approval"}

    def record_checkpoint(self, goal_id: int, checkpoint: Dict[str, Any]) -> None:
        phase = str(checkpoint.get("phase", "update"))[:80]
        status = str(checkpoint.get("status", "running"))
        goal_status = "in_progress"
        if phase == "synthesis" and status == "complete":
            goal_status = "completed"
        elif status in ("failed", "error"):
            goal_status = "failed"
        elif status == "blocked":
            goal_status = "awaiting_approval"

        now = self._now()
        with self._lock, self._connection() as connection:
            exists = connection.execute("SELECT 1 FROM goals WHERE id = ?", (goal_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Unknown goal id: {goal_id}")
            connection.execute(
                """
                INSERT INTO actions
                    (goal_id, action, payload_json, approval_status, result_json, created_at)
                VALUES (?, ?, '{}', 'progress', ?, ?)
                """,
                (goal_id, f"checkpoint:{phase}", json.dumps(checkpoint), now),
            )
            connection.execute(
                "UPDATE goals SET status = ?, updated_at = ? WHERE id = ?",
                (goal_status, now, goal_id),
            )

    def approve_action(self, goal_id: int, action_id: int) -> Dict[str, Any]:
        raise RuntimeError(
            "Approval was recorded but no execution is permitted. "
            "Commit, push, merge, deployment, and source edits require an explicit external review step."
        )

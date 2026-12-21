"""
PaiGen AI v8.0: Verified Project Workflow Engine
Architect: Arjun Singh

Turns any project idea into a disciplined, isolated, auditable workflow:
1. Inspect repo     (branch, HEAD commit, dirty flag, detected test runner)
2. Create plan      (bounded steps + acceptance criteria + risk flags)
3. Isolate branch   (real `git worktree add` on dedicated branch so `main` stays untouched)
4. Checkpoints      (captures `git status --short`, `git diff --stat`, and unified `git diff`)
5. Run tests        (allowlisted runner inside isolated worktree with timeout & logs)
6. Approval gate    (explicit HITL approval required before apply/commit/push/merge/deploy)
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import threading
from typing import Any, Dict, Iterator, List, Optional


_ALLOWLISTED_TEST_PREFIXES = (
    ("python", "-m", "unittest"),
    ("python", "-m", "pytest"),
    ("python", "-m", "py_compile"),
    ("pytest",),
    ("npm", "test"),
    ("node", "--check"),
)

_HIGH_RISK_ACTIONS = frozenset({
    "apply_changes",
    "commit",
    "push",
    "merge",
    "deploy",
    "delete_branch",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "task").lower()).strip("-")
    return (s or "task")[:28]


def _run_git(cwd: Path, *args: str, timeout: int = 20) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-pager", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class VerifiedProjectWorkflow:
    """SQLite-backed verified project pipeline with real git worktree isolation."""

    def __init__(self, db_path: Optional[Path] = None, worktree_root: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path else root / "data" / "verified_workflow.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.worktree_root = Path(worktree_root) if worktree_root else root / ".paigen_worktrees"
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(str(self.db_path), timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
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
                CREATE TABLE IF NOT EXISTS workflows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    idea TEXT NOT NULL DEFAULT '',
                    repo_path TEXT NOT NULL,
                    branch_name TEXT NOT NULL DEFAULT '',
                    worktree_path TEXT NOT NULL DEFAULT '',
                    base_branch TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'inspected',
                    inspection_json TEXT NOT NULL DEFAULT '{}',
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workflow_id INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    status_text TEXT NOT NULL DEFAULT '',
                    diff_stat TEXT NOT NULL DEFAULT '',
                    diff_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS test_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workflow_id INTEGER NOT NULL,
                    command TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    exit_code INTEGER NOT NULL,
                    passed INTEGER NOT NULL,
                    stdout TEXT NOT NULL DEFAULT '',
                    stderr TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workflow_id INTEGER NOT NULL,
                    action_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    diff_snapshot TEXT NOT NULL DEFAULT '',
                    last_test_passed INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending',
                    decided_by TEXT NOT NULL DEFAULT '',
                    decision_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    FOREIGN KEY(workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
                )
                """
            )

    # ── 1. Inspect Repo ───────────────────────────────────────────────────────
    def inspect_repo(self, repo_path: str) -> Dict[str, Any]:
        target = Path(repo_path).expanduser().resolve()
        if not target.is_dir():
            raise ValueError(f"Repository directory does not exist: {target}")

        top = _run_git(target, "rev-parse", "--show-toplevel")
        if top.returncode != 0 or not top.stdout.strip():
            raise ValueError(f"Directory is not a Git repository: {target}")
        root = Path(top.stdout.strip()).resolve()
        branch = _run_git(root, "branch", "--show-current").stdout.strip() or "HEAD"
        head = _run_git(root, "rev-parse", "--short", "HEAD").stdout.strip()
        status_out = _run_git(root, "status", "--short").stdout.strip()
        dirty_files = [ln for ln in status_out.splitlines() if ln.strip()]

        test_runners: List[str] = []
        if (root / "tests").is_dir():
            test_runners.append("python -m unittest discover tests")
        if (root / "pytest.ini").exists() or (root / "pyproject.toml").exists():
            test_runners.append("python -m pytest")
        if (root / "package.json").exists():
            test_runners.append("npm test")

        top_entries = sorted(p.name for p in root.iterdir() if p.name not in (".git", "__pycache__", "node_modules"))[:25]
        return {
            "repo_root": str(root),
            "repo_name": root.name,
            "branch": branch,
            "head_commit": head,
            "working_tree_dirty": bool(dirty_files),
            "dirty_file_count": len(dirty_files),
            "detected_test_runners": test_runners,
            "top_entries": top_entries,
        }

    # ── 2. Start Workflow & Create Plan ───────────────────────────────────────
    def start_workflow(
        self,
        title: str,
        idea: str,
        repo_path: str,
        plan_steps: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("Workflow title is required.")
        inspection = self.inspect_repo(repo_path)
        steps = plan_steps if plan_steps else [
            {"id": 1, "name": "inspect_repo", "status": "done", "requires_approval": False},
            {"id": 2, "name": "create_isolated_worktree", "status": "pending", "requires_approval": False},
            {"id": 3, "name": "implement_changes_and_checkpoint", "status": "pending", "requires_approval": False},
            {"id": 4, "name": "run_verified_tests", "status": "pending", "requires_approval": False},
            {"id": 5, "name": "request_human_approval", "status": "pending", "requires_approval": True},
        ]
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO workflows
                    (title, idea, repo_path, base_branch, status, inspection_json, plan_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'planned', ?, ?, ?, ?)
                """,
                (
                    clean_title,
                    (idea or "").strip(),
                    inspection["repo_root"],
                    inspection["branch"],
                    json.dumps(inspection),
                    json.dumps(steps),
                    now,
                    now,
                ),
            )
            wf_id = int(cur.lastrowid)
        return self.get_workflow(wf_id)

    def update_plan(self, workflow_id: int, plan_steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                "UPDATE workflows SET plan_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(plan_steps), now, int(workflow_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Workflow id {workflow_id} not found.")
        return self.get_workflow(workflow_id)

    # ── 3. Create Isolated Git Worktree / Branch ──────────────────────────────
    def create_isolated_worktree(self, workflow_id: int) -> Dict[str, Any]:
        wf = self.get_workflow(workflow_id)
        if wf["worktree_path"] and Path(wf["worktree_path"]).is_dir():
            return wf

        repo = Path(wf["repo_path"])
        slug = _slugify(wf["title"])
        branch = f"paigen/wf-{workflow_id}-{slug}"
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        wt_path = (self.worktree_root / f"wf-{workflow_id}-{slug}").resolve()

        res = _run_git(repo, "worktree", "add", "-b", branch, str(wt_path), "HEAD")
        if res.returncode != 0:
            raise RuntimeError(f"Failed to create isolated git worktree: {res.stderr.strip() or res.stdout.strip()}")

        plan = list(wf["plan"])
        for st in plan:
            if st.get("name") == "create_isolated_worktree":
                st["status"] = "done"

        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute(
                """
                UPDATE workflows
                SET branch_name = ?, worktree_path = ?, status = 'isolated', plan_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (branch, str(wt_path), json.dumps(plan), now, int(workflow_id)),
            )
        return self.get_workflow(workflow_id)

    # ── 4. Checkpoints & Diffs ────────────────────────────────────────────────
    def record_checkpoint(self, workflow_id: int, label: str, note: str = "") -> Dict[str, Any]:
        wf = self.get_workflow(workflow_id)
        target = Path(wf["worktree_path"] or wf["repo_path"])
        if not target.is_dir():
            raise RuntimeError(f"Workspace path missing: {target}")

        status_text = _run_git(target, "status", "--short").stdout.strip()
        diff_stat = _run_git(target, "diff", "--stat").stdout.strip()
        diff_text = _run_git(target, "diff").stdout[:24000]
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO checkpoints (workflow_id, label, note, status_text, diff_stat, diff_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (int(workflow_id), (label or "checkpoint").strip(), (note or "").strip(), status_text, diff_stat, diff_text, now),
            )
            cp_id = int(cur.lastrowid)
            con.execute("UPDATE workflows SET updated_at = ? WHERE id = ?", (now, int(workflow_id)))
        return {
            "id": cp_id,
            "workflow_id": int(workflow_id),
            "label": (label or "checkpoint").strip(),
            "note": (note or "").strip(),
            "status_text": status_text,
            "diff_stat": diff_stat,
            "diff_text": diff_text,
            "created_at": now,
        }

    # ── 5. Allowlisted Tests Inside Worktree ──────────────────────────────────
    @staticmethod
    def is_command_allowlisted(argv: List[str]) -> bool:
        if not argv:
            return False
        head = tuple(tok.lower() for tok in argv)
        for prefix in _ALLOWLISTED_TEST_PREFIXES:
            if head[: len(prefix)] == prefix:
                # Block obvious shell injection tokens inside args
                if any(ch in tok for tok in argv for ch in (";", "&&", "||", "|", "`", "$(")):
                    return False
                return True
        return False

    def run_verified_tests(self, workflow_id: int, argv: List[str], timeout: int = 60) -> Dict[str, Any]:
        if not self.is_command_allowlisted(argv):
            raise ValueError(f"Test command rejected by allowlist: {argv}")
        wf = self.get_workflow(workflow_id)
        cwd = Path(wf["worktree_path"] or wf["repo_path"])
        if not cwd.is_dir():
            raise RuntimeError(f"Workspace path missing: {cwd}")

        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=max(1, min(180, int(timeout))),
                check=False,
            )
            exit_code = int(proc.returncode)
            stdout = (proc.stdout or "")[-12000:]
            stderr = (proc.stderr or "")[-12000:]
        except subprocess.TimeoutExpired:
            exit_code = 124
            stdout = ""
            stderr = f"Test command timed out after {timeout}s."
        except OSError as exc:
            exit_code = 127
            stdout = ""
            stderr = str(exc)

        passed = exit_code == 0
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO test_runs (workflow_id, command, cwd, exit_code, passed, stdout, stderr, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (int(workflow_id), " ".join(argv), str(cwd), exit_code, 1 if passed else 0, stdout, stderr, now),
            )
            tid = int(cur.lastrowid)
            new_status = "tests_passed" if passed else "tests_failed"
            con.execute("UPDATE workflows SET status = ?, updated_at = ? WHERE id = ?", (new_status, now, int(workflow_id)))
        return {
            "id": tid,
            "workflow_id": int(workflow_id),
            "command": " ".join(argv),
            "cwd": str(cwd),
            "exit_code": exit_code,
            "passed": passed,
            "stdout": stdout,
            "stderr": stderr,
            "created_at": now,
        }

    # ── 6. Approval Gate (Before Apply / Commit / Push / Deploy) ──────────────
    def request_approval(self, workflow_id: int, action_type: str, summary: str) -> Dict[str, Any]:
        act = (action_type or "").strip().lower()
        if act not in _HIGH_RISK_ACTIONS:
            raise ValueError(f"Unsupported approval action '{act}'. Expected one of {sorted(_HIGH_RISK_ACTIONS)}.")
        wf = self.get_workflow(workflow_id)
        target = Path(wf["worktree_path"] or wf["repo_path"])
        diff_snap = _run_git(target, "diff").stdout[:16000] if target.is_dir() else ""
        last_test = wf["test_runs"][0]["passed"] if wf["test_runs"] else None
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO approvals (workflow_id, action_type, summary, diff_snapshot, last_test_passed, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    int(workflow_id),
                    act,
                    (summary or "").strip(),
                    diff_snap,
                    None if last_test is None else (1 if last_test else 0),
                    now,
                ),
            )
            aid = int(cur.lastrowid)
            con.execute("UPDATE workflows SET status = 'awaiting_approval', updated_at = ? WHERE id = ?", (now, int(workflow_id)))
        return self.get_approval(aid)

    def decide_approval(
        self,
        approval_id: int,
        approved: bool,
        decided_by: str = "Arjun Singh",
        note: str = "",
    ) -> Dict[str, Any]:
        now = _utc_now()
        status = "approved" if approved else "rejected"
        with self._lock, self._conn() as con:
            row = con.execute("SELECT workflow_id FROM approvals WHERE id = ?", (int(approval_id),)).fetchone()
            if row is None:
                raise KeyError(f"Approval id {approval_id} not found.")
            con.execute(
                """
                UPDATE approvals
                SET status = ?, decided_by = ?, decision_note = ?, decided_at = ?
                WHERE id = ?
                """,
                (status, decided_by, (note or "").strip(), now, int(approval_id)),
            )
            con.execute("UPDATE workflows SET status = ?, updated_at = ? WHERE id = ?", (status, now, int(row["workflow_id"])))
        return self.get_approval(approval_id)

    def can_execute_action(self, workflow_id: int, action_type: str) -> Dict[str, Any]:
        """Hard execution gate: refuses consequential actions without explicit approval."""
        act = (action_type or "").strip().lower()
        if act not in _HIGH_RISK_ACTIONS:
            return {"allowed": True, "reason": "Non-destructive action."}
        with self._lock, self._conn() as con:
            row = con.execute(
                """
                SELECT * FROM approvals
                WHERE workflow_id = ? AND action_type = ? AND status = 'approved'
                ORDER BY id DESC LIMIT 1
                """,
                (int(workflow_id), act),
            ).fetchone()
        if row:
            return {"allowed": True, "approval_id": int(row["id"]), "reason": f"Explicitly approved by {row['decided_by']}."}
        return {
            "allowed": False,
            "requires_approval": True,
            "reason": f"Action '{act}' blocked until explicitly approved by the owner.",
        }

    def cleanup_worktree(self, workflow_id: int, delete_branch: bool = False) -> Dict[str, Any]:
        wf = self.get_workflow(workflow_id)
        repo = Path(wf["repo_path"])
        wt = Path(wf["worktree_path"]) if wf["worktree_path"] else None
        removed = False
        if wt and wt.exists():
            res = _run_git(repo, "worktree", "remove", "--force", str(wt))
            if res.returncode != 0:
                shutil.rmtree(wt, ignore_errors=True)
                _run_git(repo, "worktree", "prune")
            removed = True
        if delete_branch and wf["branch_name"]:
            _run_git(repo, "branch", "-D", wf["branch_name"])
        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute(
                "UPDATE workflows SET worktree_path = '', updated_at = ? WHERE id = ?",
                (now, int(workflow_id)),
            )
        return {"ok": True, "removed": removed, "branch": wf["branch_name"]}

    # ── Read Helpers ──────────────────────────────────────────────────────────
    def get_approval(self, approval_id: int) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            r = con.execute("SELECT * FROM approvals WHERE id = ?", (int(approval_id),)).fetchone()
            if r is None:
                raise KeyError(f"Approval id {approval_id} not found.")
            return {
                "id": int(r["id"]),
                "workflow_id": int(r["workflow_id"]),
                "action_type": r["action_type"],
                "summary": r["summary"],
                "diff_snapshot": r["diff_snapshot"],
                "last_test_passed": None if r["last_test_passed"] is None else bool(r["last_test_passed"]),
                "status": r["status"],
                "decided_by": r["decided_by"],
                "decision_note": r["decision_note"],
                "created_at": r["created_at"],
                "decided_at": r["decided_at"],
            }

    def get_workflow(self, workflow_id: int) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT * FROM workflows WHERE id = ?", (int(workflow_id),)).fetchone()
            if row is None:
                raise KeyError(f"Workflow id {workflow_id} not found.")
            cps = con.execute(
                "SELECT * FROM checkpoints WHERE workflow_id = ? ORDER BY id DESC",
                (int(workflow_id),),
            ).fetchall()
            tests = con.execute(
                "SELECT * FROM test_runs WHERE workflow_id = ? ORDER BY id DESC",
                (int(workflow_id),),
            ).fetchall()
            apps = con.execute(
                "SELECT * FROM approvals WHERE workflow_id = ? ORDER BY id DESC",
                (int(workflow_id),),
            ).fetchall()
        return {
            "id": int(row["id"]),
            "title": row["title"],
            "idea": row["idea"],
            "repo_path": row["repo_path"],
            "base_branch": row["base_branch"],
            "branch_name": row["branch_name"],
            "worktree_path": row["worktree_path"],
            "status": row["status"],
            "inspection": json.loads(row["inspection_json"] or "{}"),
            "plan": json.loads(row["plan_json"] or "[]"),
            "checkpoints": [
                {
                    "id": int(c["id"]),
                    "label": c["label"],
                    "note": c["note"],
                    "status_text": c["status_text"],
                    "diff_stat": c["diff_stat"],
                    "diff_text": c["diff_text"],
                    "created_at": c["created_at"],
                }
                for c in cps
            ],
            "test_runs": [
                {
                    "id": int(t["id"]),
                    "command": t["command"],
                    "cwd": t["cwd"],
                    "exit_code": int(t["exit_code"]),
                    "passed": bool(t["passed"]),
                    "stdout": t["stdout"],
                    "stderr": t["stderr"],
                    "created_at": t["created_at"],
                }
                for t in tests
            ],
            "approvals": [
                {
                    "id": int(a["id"]),
                    "action_type": a["action_type"],
                    "summary": a["summary"],
                    "diff_snapshot": a["diff_snapshot"],
                    "last_test_passed": None if a["last_test_passed"] is None else bool(a["last_test_passed"]),
                    "status": a["status"],
                    "decided_by": a["decided_by"],
                    "decision_note": a["decision_note"],
                    "created_at": a["created_at"],
                    "decided_at": a["decided_at"],
                }
                for a in apps
            ],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_workflows(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute("SELECT id FROM workflows ORDER BY id DESC LIMIT ?", (max(1, min(100, int(limit))),)).fetchall()
        return [self.get_workflow(int(r["id"])) for r in rows]

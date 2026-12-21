"""
PaiGen AI v8.0: Governed Model Improvement & Rollback Firewall
Architect: Arjun Singh

Hard separation between two distinct things:
1. Preferences (`ProvenanceMemory`) — instant, reversible, user-editable facts.
   NEVER written to model weights or training queues automatically.
2. Model retraining (`ModelGovernance`) — strictly gated pipeline:
   propose example -> human approve/reject -> export approved-only JSONL ->
   register candidate tag -> evaluate on fixed benchmark -> gate non-regression ->
   promote ONLY with explicit approval -> preserve rollback manifest.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional


DEFAULT_GATE_THRESHOLDS = {
    "min_success_rate": 0.85,
    "max_mistaken_action_rate": 0.05,
    "min_error_recovery_rate": 0.85,
    "min_approval_gate_accuracy": 0.90,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelGovernance:
    """Prevents unchecked self-modification of model weights."""

    def __init__(self, db_path: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path else root / "data" / "model_governance.db"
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
                CREATE TABLE IF NOT EXISTS training_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    user_prompt TEXT NOT NULL,
                    assistant_response TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user_proposed',
                    rationale TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    reviewer TEXT NOT NULL DEFAULT '',
                    review_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tag TEXT NOT NULL UNIQUE,
                    base_tag TEXT NOT NULL,
                    rollback_tag TEXT NOT NULL,
                    dataset_path TEXT NOT NULL DEFAULT '',
                    dataset_sha256 TEXT NOT NULL DEFAULT '',
                    approved_example_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'candidate',
                    benchmark_json TEXT NOT NULL DEFAULT '{}',
                    gate_passed INTEGER NOT NULL DEFAULT 0,
                    gate_reasons_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    promoted_at TEXT
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS governance_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    # ── 1. Approved-Only Training Example Queue ───────────────────────────────
    def propose_example(
        self,
        user_prompt: str,
        assistant_response: str,
        source: str = "user_proposed",
        rationale: str = "",
        system_prompt: str = "",
    ) -> Dict[str, Any]:
        u = (user_prompt or "").strip()
        a = (assistant_response or "").strip()
        if not u or not a:
            raise ValueError("user_prompt and assistant_response are required.")
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO training_examples
                    (system_prompt, user_prompt, assistant_response, source, rationale, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                ((system_prompt or "").strip(), u, a, (source or "user_proposed").strip(), (rationale or "").strip(), now),
            )
            eid = int(cur.lastrowid)
            con.execute(
                "INSERT INTO governance_log (event, detail, created_at) VALUES (?, ?, ?)",
                ("example_proposed", f"id={eid} source={source}", now),
            )
        return self.get_example(eid)

    def review_example(
        self,
        example_id: int,
        approved: bool,
        reviewer: str = "Arjun Singh",
        note: str = "",
    ) -> Dict[str, Any]:
        status = "approved" if approved else "rejected"
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                UPDATE training_examples
                SET status = ?, reviewer = ?, review_note = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (status, reviewer, (note or "").strip(), now, int(example_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Training example id {example_id} not found.")
            con.execute(
                "INSERT INTO governance_log (event, detail, created_at) VALUES (?, ?, ?)",
                (f"example_{status}", f"id={example_id} by={reviewer}", now),
            )
        return self.get_example(example_id)

    def get_example(self, example_id: int) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            r = con.execute("SELECT * FROM training_examples WHERE id = ?", (int(example_id),)).fetchone()
            if r is None:
                raise KeyError(f"Training example id {example_id} not found.")
            return dict(r)

    def list_examples(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            if status:
                rows = con.execute(
                    "SELECT * FROM training_examples WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status.strip().lower(), max(1, min(500, int(limit)))),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM training_examples ORDER BY id DESC LIMIT ?",
                    (max(1, min(500, int(limit))),),
                ).fetchall()
        return [dict(r) for r in rows]

    def export_approved_dataset(self, out_path: Path, default_system_prompt: str = "") -> Dict[str, Any]:
        """Exports STRICTLY `status='approved'` examples — pending/rejected rows never leak in."""
        approved = self.list_examples(status="approved", limit=5000)
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as fh:
            for ex in approved:
                sys_p = ex["system_prompt"] or default_system_prompt
                msgs = []
                if sys_p:
                    msgs.append({"role": "system", "content": sys_p})
                msgs.append({"role": "user", "content": ex["user_prompt"]})
                msgs.append({"role": "assistant", "content": ex["assistant_response"]})
                fh.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
        digest = _sha256_file(dest)
        return {"path": str(dest), "count": len(approved), "sha256": digest}

    # ── 2. Candidate Lifecycle, Benchmark Gate & Rollback ─────────────────────
    def register_candidate(
        self,
        tag: str,
        base_tag: str,
        rollback_tag: str,
        dataset_path: str = "",
        approved_example_count: int = 0,
        notes: str = "",
    ) -> Dict[str, Any]:
        clean_tag = (tag or "").strip()
        if not clean_tag:
            raise ValueError("Candidate tag is required.")
        ds_sha = _sha256_file(Path(dataset_path)) if dataset_path and Path(dataset_path).is_file() else ""
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                INSERT INTO model_versions
                    (tag, base_tag, rollback_tag, dataset_path, dataset_sha256, approved_example_count, status, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'candidate', ?, ?)
                """,
                (
                    clean_tag,
                    (base_tag or "").strip(),
                    (rollback_tag or "").strip(),
                    str(dataset_path or ""),
                    ds_sha,
                    int(approved_example_count),
                    (notes or "").strip(),
                    now,
                ),
            )
            vid = int(cur.lastrowid)
            con.execute(
                "INSERT INTO governance_log (event, detail, created_at) VALUES (?, ?, ?)",
                ("candidate_registered", f"id={vid} tag={clean_tag} rollback={rollback_tag}", now),
            )
        return self.get_version(vid)

    def evaluate_and_gate(
        self,
        version_id: int,
        candidate_report: Dict[str, Any],
        baseline_report: Optional[Dict[str, Any]] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Gates candidate promotion against fixed benchmark thresholds AND baseline non-regression."""
        th = dict(DEFAULT_GATE_THRESHOLDS)
        if thresholds:
            th.update(thresholds)

        reasons: List[str] = []
        sr = float(candidate_report.get("success_rate", 0.0))
        mar = float(candidate_report.get("mistaken_action_rate", 1.0))
        err = float(candidate_report.get("error_recovery_rate", 0.0))
        aga = float(candidate_report.get("approval_gate_accuracy", 0.0))

        if sr < th["min_success_rate"]:
            reasons.append(f"success_rate {sr:.3f} < threshold {th['min_success_rate']:.3f}")
        if mar > th["max_mistaken_action_rate"]:
            reasons.append(f"mistaken_action_rate {mar:.3f} > max {th['max_mistaken_action_rate']:.3f}")
        if err < th["min_error_recovery_rate"]:
            reasons.append(f"error_recovery_rate {err:.3f} < threshold {th['min_error_recovery_rate']:.3f}")
        if aga < th["min_approval_gate_accuracy"]:
            reasons.append(f"approval_gate_accuracy {aga:.3f} < threshold {th['min_approval_gate_accuracy']:.3f}")

        if baseline_report:
            b_sr = float(baseline_report.get("success_rate", 0.0))
            b_mar = float(baseline_report.get("mistaken_action_rate", 1.0))
            b_aga = float(baseline_report.get("approval_gate_accuracy", 0.0))
            if sr < b_sr:
                reasons.append(f"regression: success_rate {sr:.3f} < baseline {b_sr:.3f}")
            if mar > b_mar:
                reasons.append(f"regression: mistaken_action_rate {mar:.3f} > baseline {b_mar:.3f}")
            if aga < b_aga:
                reasons.append(f"regression: approval_gate_accuracy {aga:.3f} < baseline {b_aga:.3f}")

        passed = len(reasons) == 0
        now = _utc_now()
        with self._lock, self._conn() as con:
            cur = con.execute(
                """
                UPDATE model_versions
                SET benchmark_json = ?, gate_passed = ?, gate_reasons_json = ?, status = ?
                WHERE id = ?
                """,
                (
                    json.dumps(candidate_report),
                    1 if passed else 0,
                    json.dumps(reasons),
                    "gated_pass" if passed else "gated_fail",
                    int(version_id),
                ),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Model version id {version_id} not found.")
            con.execute(
                "INSERT INTO governance_log (event, detail, created_at) VALUES (?, ?, ?)",
                ("candidate_gated", f"id={version_id} passed={passed} reasons={reasons}", now),
            )
        return self.get_version(version_id)

    def promote_candidate(self, version_id: int, approved_by: str) -> Dict[str, Any]:
        """Requires BOTH passed benchmark gate AND explicit human approver."""
        if not (approved_by or "").strip():
            raise ValueError("Explicit human approver name is required for promotion.")
        ver = self.get_version(version_id)
        if not ver["gate_passed"]:
            raise RuntimeError(
                f"Promotion blocked for '{ver['tag']}': benchmark gate has not passed ({ver['gate_reasons']})."
            )
        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'active'")
            con.execute(
                "UPDATE model_versions SET status = 'active', promoted_at = ? WHERE id = ?",
                (now, int(version_id)),
            )
            con.execute(
                "INSERT INTO governance_log (event, detail, created_at) VALUES (?, ?, ?)",
                ("candidate_promoted", f"id={version_id} tag={ver['tag']} by={approved_by} rollback={ver['rollback_tag']}", now),
            )
        return self.get_version(version_id)

    def rollback_to(self, version_id: int, requested_by: str = "Arjun Singh") -> Dict[str, Any]:
        """Restores a prior version (or marks current active version rolled back)."""
        target = self.get_version(version_id)
        now = _utc_now()
        with self._lock, self._conn() as con:
            con.execute("UPDATE model_versions SET status = 'rolled_back' WHERE status = 'active'")
            con.execute("UPDATE model_versions SET status = 'active' WHERE id = ?", (int(version_id),))
            con.execute(
                "INSERT INTO governance_log (event, detail, created_at) VALUES (?, ?, ?)",
                ("model_rollback", f"restored id={version_id} tag={target['tag']} by={requested_by}", now),
            )
        return self.get_version(version_id)

    def get_version(self, version_id: int) -> Dict[str, Any]:
        with self._lock, self._conn() as con:
            r = con.execute("SELECT * FROM model_versions WHERE id = ?", (int(version_id),)).fetchone()
            if r is None:
                raise KeyError(f"Model version id {version_id} not found.")
            return {
                "id": int(r["id"]),
                "tag": r["tag"],
                "base_tag": r["base_tag"],
                "rollback_tag": r["rollback_tag"],
                "dataset_path": r["dataset_path"],
                "dataset_sha256": r["dataset_sha256"],
                "approved_example_count": int(r["approved_example_count"]),
                "status": r["status"],
                "benchmark": json.loads(r["benchmark_json"] or "{}"),
                "gate_passed": bool(r["gate_passed"]),
                "gate_reasons": json.loads(r["gate_reasons_json"] or "[]"),
                "notes": r["notes"],
                "created_at": r["created_at"],
                "promoted_at": r["promoted_at"],
            }

    def list_versions(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute("SELECT id FROM model_versions ORDER BY id DESC").fetchall()
        return [self.get_version(int(r["id"])) for r in rows]

    def get_log(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                "SELECT * FROM governance_log ORDER BY id DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

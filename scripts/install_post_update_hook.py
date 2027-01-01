"""
Installs non-blocking Git post-commit & post-merge hooks that automatically run
the PaiGen RSI v8 Admin-Gated A->Z System Auditor after every update.

Never auto-edits code or promotes models — only records scan findings and
queues PENDING_ADMIN proposals into data/rsi_v8_admin.db.
"""

from __future__ import annotations

from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
HOOKS_DIR = ROOT / ".git" / "hooks"

HOOK_SCRIPT = """#!/bin/sh
# Auto-installed by scripts/install_post_update_hook.py
# Runs non-blocking read-only PaiGen RSI v8 A->Z inspection after every update.
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 0
echo "[RSI v8 Post-Update Audit] Inspecting full system A->Z..."
python -m paigen.rsi.rsi_v8_governor scan --offline --no-ai >/tmp/paigen_rsi_v8_last.json 2>/dev/null || python -m paigen.rsi.rsi_v8_governor scan --offline --no-ai >/dev/null 2>&1 || true
python -c "import sqlite3, json; c=sqlite3.connect('data/rsi_v8_admin.db'); r=c.execute('SELECT scan_id, overall_status, pass_count, warn_count, fail_count FROM scans ORDER BY created_at DESC LIMIT 1').fetchone(); p=c.execute(\"SELECT COUNT(*) FROM proposals WHERE status='PENDING_ADMIN'\").fetchone()[0]; print(f'[RSI v8] {r[0]} status={r[1]} PASS={r[2]} WARN={r[3]} FAIL={r[4]} PENDING_ADMIN={p}') if r else None" 2>/dev/null || true
exit 0
"""


def main() -> int:
    if not HOOKS_DIR.is_dir():
        print(f"ERROR: Git hooks directory not found: {HOOKS_DIR}")
        return 1
    for name in ("post-commit", "post-merge"):
        hp = HOOKS_DIR / name
        hp.write_text(HOOK_SCRIPT, encoding="utf-8", newline="\n")
        try:
            hp.chmod(hp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except Exception:
            pass
        print(f"Installed hook: {hp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

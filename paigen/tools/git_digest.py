"""
PaiGen AI Tool: Git Digest (`git_digest.py`)
Reads local git commits & diff stats to extract authentic build-in-public milestones
for LinkedIn and X posts — grounded strictly in real shipped code.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional


def collect_git_digest(repo_path: Optional[Path] = None, max_commits: int = 8) -> Dict[str, Any]:
    """Extracts recent git commits, changed files, and short diff summary cleanly."""
    root = Path(repo_path) if repo_path else Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return {"ok": False, "error": f"Not a git repository: {root}", "commits": [], "summary_text": ""}

    def _run(args: List[str]) -> str:
        proc = subprocess.run(
            ["git", "--no-pager", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""

    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    raw_log = _run(["log", f"-n{max(1, min(25, int(max_commits)))}", "--pretty=format:%h|%ad|%s", "--date=short"])
    diff_stat = _run(["diff", "--stat", "HEAD~1", "HEAD"]) if raw_log else ""

    commits: List[Dict[str, str]] = []
    for line in raw_log.splitlines():
        parts = line.split("|", 2)
        if len(parts) == 3:
            commits.append({"hash": parts[0], "date": parts[1], "message": parts[2]})

    lines = [f"**Git Digest (`{branch}`, last {len(commits)} commits):**"]
    for c in commits:
        lines.append(f"- `{c['hash']}` ({c['date']}) — {c['message']}")
    if diff_stat:
        stat_tail = diff_stat.splitlines()[-1].strip()
        lines.append(f"\nLatest commit impact: {stat_tail}")

    return {
        "ok": True,
        "repo": str(root),
        "branch": branch,
        "commits": commits,
        "latest_diff_stat": diff_stat,
        "summary_text": "\n".join(lines),
    }


def build_public_post_brief(digest: Dict[str, Any], limit: int = 3) -> str:
    """Converts verified git commits into a crisp brief for LinkedIn/X drafting."""
    commits = (digest or {}).get("commits") or []
    if not commits:
        return "Recent local engineering progress (no commits found)."
    highlights = "; ".join(c["message"] for c in commits[:limit])
    return f"Real engineering milestones shipped on branch {digest.get('branch', 'main')}: {highlights}"

"""
PaiGen AI v6.1: OwnerHub — Personal Life, Work & Social Media Executive Agent
Architect: Arjun Singh

Extends PaiGen's Meta Muse-inspired architecture to look after its owner across
daily life, work, social media (LinkedIn, X/Twitter, Instagram), email, WhatsApp,
schedule, and wellness — 100% local-first in SQLite WAL with strict human-in-the-loop
approval before any outbound post or message leaves the laptop.

Security Guarantees:
- ZERO auto-posting, ZERO credential scraping, ZERO browser password injection.
- Every outbound draft (LinkedIn, X, Email, WhatsApp, Instagram) lands in
  `pending_approval` and can only transition to `approved_ready` / `posted`
  via explicit owner action.
- Safe compose URLs (`twitter.com/intent/tweet`, LinkedIn share box, `mailto:`)
  let the owner review and publish in one click using their own logged-in session.
- Hard-blocked from `[CHANNEL: CALL]` so untrusted callers never read or mutate state.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import urllib.parse

logger = logging.getLogger("PaiGen.Brain.OwnerHub")

VALID_PLATFORMS = frozenset({"linkedin", "linkedin_comment", "x", "x_reply", "email", "whatsapp", "instagram", "generic"})
VALID_CATEGORIES = frozenset({"work", "personal", "social", "health", "finance", "admin"})
VALID_PRIORITIES = frozenset({"critical", "high", "normal", "low"})
PRIORITY_ORDER = {"critical": 0, "high": 1, "normal": 2, "low": 3}

USER_PROFILE_PATH = Path(__file__).resolve().parents[2] / "config" / "user_profile.md"

DEFAULT_PREFERENCES: Dict[str, str] = {
    "owner_name": "Arjun Singh",
    "handles": "wdymarjun, veeranshu",
    "role": "1st-year B.Tech CSE (RIET Jaipur / RTU) • 3x Hackathon Team Leader • Builder",
    "stack": "Python, C/C++, Lua/Roblox, Vercel/Render, Android APK, Ollama/QLoRA",
    "voice_style": "direct, analytical, engineering-grade, Senior SWE + Google Staff PM lens, zero fluff or hype",
    "linkedin_tone": "authentic builder storytelling rooted in real commits, concrete engineering trade-offs, and sharp product insight; max 3 hashtags",
    "x_tone": "punchy, high-signal, first-principles, under 260 chars per post, zero cringe hashtags",
    "focus_hours": "09:30-13:00, 15:00-18:30",
    "sleep_target": "23:30",
    "priorities": "RTU Sem 1 exams (Python, C, calculus/matrices, physics), Python internals + DSA, ₹40k-₹50k/mo internship in 4-6 months",
    "long_term_goal": "Google Associate Product Manager (APM) / Product Manager",
}


def load_user_profile_md(max_chars: int = 1800) -> str:
    """Loads Arjun Singh's canonical identity profile from `config/user_profile.md`."""
    try:
        if USER_PROFILE_PATH.exists():
            txt = USER_PROFILE_PATH.read_text(encoding="utf-8").strip()
            return txt[:max_chars]
    except Exception:
        pass
    return ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def split_x_thread(text: str, limit: int = 280) -> List[str]:
    """Splits a long X/Twitter post cleanly into numbered tweets each <= limit chars."""
    clean = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= limit:
        return [clean]

    paragraphs = [p.strip() for p in re.split(r"\n\n+|\n", clean) if p.strip()]
    chunks: List[str] = []
    cur = ""
    reserve = 7  # room for " 10/10"
    soft_limit = max(60, limit - reserve)

    for para in paragraphs:
        if len(para) <= soft_limit:
            candidate = f"{cur}\n\n{para}" if cur else para
            if len(candidate) <= soft_limit:
                cur = candidate
            else:
                if cur:
                    chunks.append(cur)
                cur = para
        else:
            words = para.split()
            for word in words:
                candidate = f"{cur} {word}".strip() if cur else word
                if len(candidate) <= soft_limit:
                    cur = candidate
                else:
                    if cur:
                        chunks.append(cur)
                    cur = word[:soft_limit]
    if cur:
        chunks.append(cur)

    total = len(chunks)
    if total == 1 and len(chunks[0]) <= limit:
        return chunks
    numbered = []
    for idx, ch in enumerate(chunks, start=1):
        suffix = f" ({idx}/{total})"
        max_body = limit - len(suffix)
        numbered.append((ch[:max_body].rstrip() if len(ch) > max_body else ch) + suffix)
    return numbered


def format_for_platform(platform: str, body: str) -> Tuple[str, List[str]]:
    """Normalizes draft text and enforces platform character/thread constraints."""
    plat = (platform or "generic").lower().strip()
    clean = (body or "").strip().replace("\r\n", "\n")
    if plat in ("x", "x_reply"):
        thread = split_x_thread(clean, limit=280)
        return (thread[0] if thread else ""), thread
    if plat == "linkedin":
        trimmed = clean[:2980].rstrip()
        return trimmed, ([trimmed] if trimmed else [])
    if plat == "linkedin_comment":
        trimmed = clean[:1200].rstrip()
        return trimmed, ([trimmed] if trimmed else [])
    if plat == "instagram":
        trimmed = clean[:2180].rstrip()
        return trimmed, ([trimmed] if trimmed else [])
    if plat == "whatsapp":
        trimmed = clean[:1500].rstrip()
        return trimmed, ([trimmed] if trimmed else [])
    return clean[:4000].rstrip(), ([clean[:4000].rstrip()] if clean else [])


def build_compose_url(platform: str, body: str, subject: str = "", recipient: str = "") -> Optional[str]:
    """Returns a safe one-click browser/app compose link (never posts automatically)."""
    plat = (platform or "").lower().strip()
    txt = (body or "").strip()
    if plat == "x":
        return f"https://twitter.com/intent/tweet?text={urllib.parse.quote(txt[:280], safe='')}"
    if plat == "linkedin":
        return f"https://www.linkedin.com/feed/?shareActive=true&text={urllib.parse.quote(txt[:2800], safe='')}"
    if plat == "email":
        to = urllib.parse.quote((recipient or "").strip(), safe="@.")
        sub = urllib.parse.quote((subject or "").strip(), safe="")
        b = urllib.parse.quote(txt[:1800], safe="")
        return f"mailto:{to}?subject={sub}&body={b}"
    if plat == "whatsapp":
        digits = re.sub(r"\D+", "", recipient or "")
        q_txt = urllib.parse.quote(txt[:1500], safe="")
        return f"https://wa.me/{digits}?text={q_txt}" if digits else f"https://wa.me/?text={q_txt}"
    return None


class OwnerHub:
    """
    SQLite WAL-backed personal life, work, social-media, and executive approval hub.
    Designed to plug directly into `MuseFlowEngine`, `CognitiveBrain`, `RemotePCController`,
    and the mobile gateway REST API.
    """

    _default_instance: Optional["OwnerHub"] = None
    _instance_lock = threading.Lock()

    def __init__(self, db_path: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path else root / "data" / "owner_hub.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    @classmethod
    def get_instance(cls) -> "OwnerHub":
        with cls._instance_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS owner_tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'work',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    due_at TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'todo',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS owner_schedule (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    start_at TEXT NOT NULL,
                    end_at TEXT NOT NULL DEFAULT '',
                    location TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'work',
                    status TEXT NOT NULL DEFAULT 'upcoming',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS owner_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    platform TEXT NOT NULL,
                    topic TEXT NOT NULL DEFAULT '',
                    recipient TEXT NOT NULL DEFAULT '',
                    subject TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL,
                    thread_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'pending_approval',
                    approval_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    posted_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS owner_wellness (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    energy INTEGER NOT NULL DEFAULT 3,
                    mood TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    logged_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS owner_preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            now = _now_iso()
            for key, val in DEFAULT_PREFERENCES.items():
                conn.execute(
                    "INSERT OR IGNORE INTO owner_preferences (key, value, updated_at) VALUES (?, ?, ?)",
                    (key, val, now),
                )

    # ── Preferences / Owner Voice Profile ─────────────────────────────────────

    def get_preferences(self) -> Dict[str, str]:
        with self._lock, self._connection() as conn:
            rows = conn.execute("SELECT key, value FROM owner_preferences ORDER BY key ASC").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def set_preference(self, key: str, value: str) -> Dict[str, str]:
        clean_k = re.sub(r"[^a-z0-9_]", "_", (key or "").strip().lower()).strip("_")
        if not clean_k:
            raise ValueError("Preference key is required.")
        now = _now_iso()
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO owner_preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (clean_k, (value or "").strip()[:800], now),
            )
        return self.get_preferences()

    # ── Tasks & Deadlines ─────────────────────────────────────────────────────

    def add_task(
        self,
        title: str,
        category: str = "work",
        priority: str = "normal",
        due_at: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("Task title is required.")
        cat = category.lower().strip() if category and category.lower().strip() in VALID_CATEGORIES else "work"
        prio = priority.lower().strip() if priority and priority.lower().strip() in VALID_PRIORITIES else "normal"
        now = _now_iso()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO owner_tasks (title, category, priority, due_at, notes, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'todo', ?, ?)
                """,
                (clean_title[:240], cat, prio, (due_at or "").strip()[:64], (notes or "").strip()[:1000], now, now),
            )
            tid = int(cur.lastrowid)
        return self.get_task(tid)

    def get_task(self, task_id: int) -> Dict[str, Any]:
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT * FROM owner_tasks WHERE id = ?", (int(task_id),)).fetchone()
        if row is None:
            raise KeyError(f"Task #{task_id} not found.")
        return dict(row)

    def list_tasks(
        self,
        status: Optional[str] = "open",
        category: Optional[str] = None,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if status == "open":
            clauses.append("status IN ('todo', 'in_progress')")
        elif status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if category and category in VALID_CATEGORIES:
            clauses.append("category = ?")
            params.append(category)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connection() as conn:
            rows = conn.execute(f"SELECT * FROM owner_tasks {where} ORDER BY id DESC LIMIT ?", (*params, int(limit))).fetchall()
        items = [dict(r) for r in rows]
        items.sort(key=lambda t: (PRIORITY_ORDER.get(t["priority"], 2), t["due_at"] or "9999", -t["id"]))
        return items

    def update_task_status(self, task_id: int, status: str) -> Dict[str, Any]:
        st = (status or "").strip().lower()
        if st not in {"todo", "in_progress", "done", "cancelled"}:
            raise ValueError(f"Invalid task status: {status}")
        now = _now_iso()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "UPDATE owner_tasks SET status = ?, updated_at = ? WHERE id = ?",
                (st, now, int(task_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Task #{task_id} not found.")
        return self.get_task(task_id)

    # ── Schedule & Agenda ─────────────────────────────────────────────────────

    def add_schedule_item(
        self,
        title: str,
        start_at: str,
        end_at: str = "",
        location: str = "",
        category: str = "work",
    ) -> Dict[str, Any]:
        clean_title = (title or "").strip()
        clean_start = (start_at or "").strip()
        if not clean_title or not clean_start:
            raise ValueError("Schedule title and start_at are required.")
        cat = category.lower().strip() if category and category.lower().strip() in VALID_CATEGORIES else "work"
        now = _now_iso()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO owner_schedule (title, start_at, end_at, location, category, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'upcoming', ?)
                """,
                (clean_title[:240], clean_start[:80], (end_at or "").strip()[:80], (location or "").strip()[:120], cat, now),
            )
            sid = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM owner_schedule WHERE id = ?", (sid,)).fetchone()
        return dict(row)

    def list_schedule(self, status: str = "upcoming", limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            if status == "all":
                rows = conn.execute("SELECT * FROM owner_schedule ORDER BY start_at ASC, id ASC LIMIT ?", (int(limit),)).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM owner_schedule WHERE status = ? ORDER BY start_at ASC, id ASC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
        return [dict(r) for r in rows]

    # ── Wellness Check-Ins ────────────────────────────────────────────────────

    def log_wellness(self, energy: int = 3, mood: str = "", note: str = "") -> Dict[str, Any]:
        lvl = max(1, min(5, int(energy)))
        now = _now_iso()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "INSERT INTO owner_wellness (energy, mood, note, logged_at) VALUES (?, ?, ?, ?)",
                (lvl, (mood or "").strip()[:80], (note or "").strip()[:500], now),
            )
            wid = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM owner_wellness WHERE id = ?", (wid,)).fetchone()
        return dict(row)

    def latest_wellness(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT * FROM owner_wellness ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    # ── Social Media / Outbound Drafts & Approval Queue ───────────────────────

    def stage_draft(
        self,
        platform: str,
        body: str,
        topic: str = "",
        recipient: str = "",
        subject: str = "",
    ) -> Dict[str, Any]:
        plat = (platform or "generic").lower().strip()
        if plat == "twitter":
            plat = "x"
        if plat not in VALID_PLATFORMS:
            plat = "generic"

        primary_body, thread = format_for_platform(plat, body)
        if not primary_body:
            raise ValueError("Draft body cannot be empty.")

        now = _now_iso()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO owner_drafts
                    (platform, topic, recipient, subject, body, thread_json, status, approval_note, created_at, updated_at, posted_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending_approval', '', ?, ?, '')
                """,
                (
                    plat,
                    (topic or "").strip()[:240],
                    (recipient or "").strip()[:160],
                    (subject or "").strip()[:200],
                    primary_body,
                    json.dumps(thread, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            did = int(cur.lastrowid)
        return self.get_draft(did)

    def get_draft(self, draft_id: int) -> Dict[str, Any]:
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT * FROM owner_drafts WHERE id = ?", (int(draft_id),)).fetchone()
        if row is None:
            raise KeyError(f"Draft #{draft_id} not found.")
        d = dict(row)
        d["thread"] = json.loads(d.pop("thread_json") or "[]")
        d["compose_url"] = build_compose_url(d["platform"], d["thread"][0] if d["thread"] else d["body"], d["subject"], d["recipient"])
        return d

    def list_drafts(self, status: Optional[str] = None, platform: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if platform:
            plat = "x" if platform.lower() == "twitter" else platform.lower()
            clauses.append("platform = ?")
            params.append(plat)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connection() as conn:
            rows = conn.execute(f"SELECT id FROM owner_drafts {where} ORDER BY id DESC LIMIT ?", (*params, int(limit))).fetchall()
        return [self.get_draft(int(r["id"])) for r in rows]

    def decide_draft(self, draft_id: int, decision: str, note: str = "") -> Dict[str, Any]:
        """Explicit owner gate: approve -> approved_ready, reject -> rejected, posted -> posted."""
        dec = (decision or "").strip().lower()
        mapping = {
            "approve": "approved_ready",
            "approved": "approved_ready",
            "reject": "rejected",
            "rejected": "rejected",
            "posted": "posted",
            "sent": "posted",
            "publish": "approved_ready",
        }
        if dec not in mapping:
            raise ValueError("Decision must be approve, reject, or posted.")
        new_status = mapping[dec]
        now = _now_iso()
        posted_at = now if new_status == "posted" else ""
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                UPDATE owner_drafts
                SET status = ?, approval_note = ?, updated_at = ?,
                    posted_at = CASE WHEN ? != '' THEN ? ELSE posted_at END
                WHERE id = ?
                """,
                (new_status, (note or "").strip()[:300], now, posted_at, posted_at, int(draft_id)),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Draft #{draft_id} not found.")
        return self.get_draft(draft_id)

    def draft_social_post(
        self,
        platform: str,
        topic: str,
        llm_caller: Optional[Callable[[List[Dict[str, str]], Dict[str, Any]], str]] = None,
        recipient: str = "",
        subject: str = "",
    ) -> Dict[str, Any]:
        """
        Generates a platform-native, owner-voice draft using local Ollama (`llm_caller`)
        and stages it in `pending_approval` (never auto-publishes).
        """
        plat = (platform or "generic").lower().strip()
        if plat in ("twitter", "tweet"):
            plat = "x"
        if plat not in VALID_PLATFORMS:
            plat = "generic"

        prefs = self.get_preferences()
        tone_key = "linkedin_tone" if plat == "linkedin" else ("x_tone" if plat == "x" else "voice_style")
        platform_rules = {
            "linkedin": "Write natural human LinkedIn copy: 1 punchy hook line, 2-3 short conversational takeaways, 1 closing question, max 3 hashtags. Under 1200 chars.",
            "linkedin_comment": "Write a sharp, authentic 1-2 sentence LinkedIn comment adding real engineering or product insight. Never say 'Great post!'. No hashtags.",
            "x": "Write natural human X/Twitter copy (single punchy post or short numbered thread). Each post MUST be crisp, authentic, under 250 chars, zero cringe hashtags.",
            "x_reply": "Write a crisp 1-2 sentence X/Twitter reply under 240 chars adding one real insight or sharp question. Zero hype.",
            "email": "Write a concise, clear, polite email body only (no greeting fluff, crisp ask at the end).",
            "whatsapp": "Write a short, warm, direct WhatsApp message (1-3 sentences).",
            "instagram": "Write a short authentic Instagram caption with max 4 relevant hashtags.",
            "generic": "Write a crisp, clear draft in the owner's voice.",
        }

        sys_prompt = (
            f"MODE: HUMAN SOCIAL COPYWRITER (NOT engineering reviewer).\n"
            f"You are ghostwriting directly as {prefs.get('owner_name', 'Arjun Singh')} ({prefs.get('role', 'Builder')}).\n"
            f"Voice: {prefs.get('voice_style', '')}.\n"
            f"Platform ({plat.upper()}) style: {prefs.get(tone_key, '')}.\n"
            f"Strict Rules: {platform_rules[plat]} "
            "NEVER use 'Verdict:', 'Reasoning:', 'Edge Case:', 'Next Move:', 'Architect Track:', markdown bullet templates, pip commands, or invented version numbers. "
            "Write plain, warm, human sentences and return ONLY the post text."
        )
        user_msg = f"Write this {plat.upper()} post now about: {topic.strip()}"
        if recipient:
            user_msg += f"\nRecipient: {recipient}"
        if subject:
            user_msg += f"\nSubject: {subject}"

        draft_text = ""
        if llm_caller is not None:
            try:
                draft_text = (
                    llm_caller(
                        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                        {"temperature": 0.55, "top_p": 0.88, "num_predict": 360, "num_ctx": 4096},
                    )
                    or ""
                ).strip()
            except Exception as exc:
                logger.warning("OwnerHub LLM drafting failed, using structured fallback: %s", exc)

        # Reject leaked engineering-review templates or hallucinated pip lines cleanly
        if re.search(r"(?i)\*\*\s*(?:verdict|reasoning|edge case|next move)\s*:\s*\*\*|pip install", draft_text):
            logger.info("OwnerHub rejected non-social template leak from LLM; using clean fallback.")
            draft_text = ""

        if not draft_text:
            draft_text = self._fallback_draft(plat, topic, recipient)

        clean_subject = subject.strip() or (topic.strip()[:80] if plat == "email" else "")
        return self.stage_draft(platform=plat, body=draft_text, topic=topic, recipient=recipient, subject=clean_subject)

    @staticmethod
    def _fallback_draft(platform: str, topic: str, recipient: str = "") -> str:
        t = (topic or "").strip()
        if platform == "x":
            return f"{t}\n\nBuilt, tested, and kept local-first. Details coming soon."
        if platform == "linkedin":
            return (
                f"Working on {t}.\n\n"
                "What mattered most:\n"
                "- Keeping it practical and verifiable.\n"
                "- Designing safety guardrails before automation.\n"
                "- Shipping iteratively instead of chasing hype.\n\n"
                "How are you approaching this in your own stack?"
            )
        if platform == "email":
            hi = f"Hi {recipient}," if recipient else "Hi,"
            return f"{hi}\n\nQuick note regarding {t}. Let me know what time works best to finalize next steps.\n\nBest,\nArjun"
        if platform == "whatsapp":
            return f"Hey{(' ' + recipient) if recipient else ''}, quick update on {t} — let me know when you're free."
        return f"Draft on: {t}"

    # ── Briefings & Context Snapshot ──────────────────────────────────────────

    def generate_briefing(self, period: str = "daily") -> Dict[str, Any]:
        tasks = self.list_tasks(status="open", limit=12)
        schedule = self.list_schedule(status="upcoming", limit=8)
        pending_drafts = self.list_drafts(status="pending_approval", limit=10)
        approved_drafts = self.list_drafts(status="approved_ready", limit=5)
        wellness = self.latest_wellness()
        prefs = self.get_preferences()

        high_tasks = [t for t in tasks if t["priority"] in ("critical", "high")]
        lines = [f"**{prefs.get('owner_name', 'Arjun')} — {period.title()} Executive Briefing**"]

        if high_tasks:
            lines.append(f"\n**Priority Work ({len(high_tasks)} urgent / {len(tasks)} total open):**")
            for t in high_tasks[:5]:
                due = f" (due {t['due_at']})" if t["due_at"] else ""
                lines.append(f"- [#{t['id']} {t['priority'].upper()}] {t['title']}{due}")
        elif tasks:
            lines.append(f"\n**Open Tasks ({len(tasks)}):**")
            for t in tasks[:5]:
                lines.append(f"- [#{t['id']} {t['category']}] {t['title']}")
        else:
            lines.append("\n**Tasks:** Clear slate — no open tasks logged.")

        if schedule:
            lines.append(f"\n**Upcoming Schedule ({len(schedule)}):**")
            for s in schedule[:5]:
                loc = f" @ {s['location']}" if s["location"] else ""
                lines.append(f"- {s['start_at']} — {s['title']}{loc}")
        else:
            lines.append("\n**Schedule:** No upcoming blocks queued.")

        if pending_drafts:
            lines.append(f"\n**Social / Outbound Approvals Pending ({len(pending_drafts)}):**")
            for d in pending_drafts[:5]:
                preview = (d["body"].replace("\n", " "))[:75]
                lines.append(f"- [Draft #{d['id']} {d['platform'].upper()}] {preview}{'...' if len(d['body']) > 75 else ''}")
            lines.append("Reply `approve draft <id>` or `reject draft <id>` (nothing posts automatically).")
        else:
            lines.append("\n**Social / Approvals:** Nothing waiting for sign-off.")

        if approved_drafts:
            lines.append(f"\n**Ready to Post ({len(approved_drafts)} approved):** " + ", ".join(f"#{d['id']} ({d['platform']})" for d in approved_drafts))

        if wellness:
            lines.append(f"\n**Wellness Check:** Energy {wellness['energy']}/5" + (f" — {wellness['mood']}" if wellness["mood"] else "") + (f" ({wellness['note']})" if wellness["note"] else ""))
        lines.append(f"**Focus Window:** {prefs.get('focus_hours', '')} | Sleep Target: {prefs.get('sleep_target', '')}")

        return {
            "text": "\n".join(lines),
            "counts": {
                "open_tasks": len(tasks),
                "high_priority": len(high_tasks),
                "upcoming_schedule": len(schedule),
                "pending_approvals": len(pending_drafts),
                "approved_ready": len(approved_drafts),
            },
            "tasks": tasks[:8],
            "schedule": schedule[:6],
            "pending_drafts": pending_drafts[:6],
            "wellness": wellness,
        }

    def get_context_snapshot(self) -> str:
        """Compact 2-4 line live summary for CognitiveBrain system context."""
        tasks = self.list_tasks(status="open", limit=4)
        pending = self.list_drafts(status="pending_approval", limit=3)
        sched = self.list_schedule(status="upcoming", limit=2)
        if not tasks and not pending and not sched:
            return ""
        parts = ["[OWNER LIFE-OS STATE]"]
        if tasks:
            parts.append("Open Tasks: " + "; ".join(f"#{t['id']}({t['priority']}): {t['title'][:50]}" for t in tasks))
        if sched:
            parts.append("Next Schedule: " + "; ".join(f"{s['start_at']} {s['title'][:40]}" for s in sched))
        if pending:
            parts.append("Drafts Awaiting Approval: " + ", ".join(f"#{d['id']}({d['platform']})" for d in pending))
        return "\n".join(parts)

    # ── Natural-Language Executive Router ─────────────────────────────────────

    def handle_natural_command(
        self,
        text: str,
        llm_caller: Optional[Callable[[List[Dict[str, str]], Dict[str, Any]], str]] = None,
        channel: str = "ARJUN",
    ) -> Optional[Dict[str, Any]]:
        """
        Matches personal life, work, LinkedIn/X/email/WhatsApp drafting, briefing,
        task, schedule, wellness, and approval commands. Returns `None` if unrelated.
        """
        raw = (text or "").strip()
        if not raw:
            return None
        if (channel or "ARJUN").upper() == "CALL":
            return None

        low = raw.lower()

        # 1. Briefings
        if re.search(r"\b(daily|morning|evening|my|executive|life)\s+(brief|briefing|wrap|agenda|summary|digest)\b|\bwhat'?s\s+on\s+my\s+plate\b", low):
            period = "morning" if "morning" in low else ("evening" if "evening" in low else "daily")
            brief = self.generate_briefing(period=period)
            return {"action": "owner_briefing", "reply": brief["text"], "data": brief}

        # 2. Approve / Reject / Mark Posted Draft
        dec_m = re.match(r"^(approve|reject|mark)\s+(?:draft\s+|post\s+)?#?(\d+)(?:\s+(?:as\s+)?(posted|sent))?(?:\s+(.+))?$", raw, re.IGNORECASE)
        if dec_m:
            verb, did_s, mark_state, extra_note = dec_m.group(1).lower(), dec_m.group(2), dec_m.group(3), dec_m.group(4) or ""
            if verb == "mark":
                decision = mark_state.lower() if mark_state else "posted"
            else:
                decision = verb
            try:
                draft = self.decide_draft(int(did_s), decision, note=extra_note.strip())
            except KeyError as exc:
                return {"action": "owner_draft_decision", "reply": str(exc), "data": None}
            url_hint = f"\nOne-click compose: {draft['compose_url']}" if draft["status"] == "approved_ready" and draft.get("compose_url") else ""
            return {
                "action": "owner_draft_decision",
                "reply": f"Draft #{draft['id']} ({draft['platform'].upper()}) marked **{draft['status']}**.{url_hint}",
                "data": draft,
            }

        # 3. Pending Approvals / List Drafts
        if re.search(r"\b(pending|show|list|my|view)\s+(drafts?|approvals?|posts?|approval\s+queue)\b", low):
            status_filter = "pending_approval" if "pending" in low or "approval" in low else "all"
            drafts = self.list_drafts(status=status_filter, limit=15)
            if not drafts:
                return {"action": "owner_list_drafts", "reply": "No drafts in that queue right now.", "data": []}
            lines = [f"**Draft Queue ({len(drafts)}):**"]
            for d in drafts:
                snip = d["body"].replace("\n", " ")[:90]
                lines.append(f"- [#{d['id']} {d['platform'].upper()} | {d['status']}] {snip}{'...' if len(d['body']) > 90 else ''}")
            lines.append("Use `approve draft <id>` or `reject draft <id>` to decide.")
            return {"action": "owner_list_drafts", "reply": "\n".join(lines), "data": drafts}

        # 4. Social / Email / WhatsApp Drafting (Always Staged for Approval!)
        social_m = re.match(
            r"^(?:draft|write|compose|create|make|prepare)\s+(?:a\s+|an\s+)?(linkedin|x|twitter|tweet|instagram|email|whatsapp)(?:\s+(?:post|thread|tweet|caption|message|dm|reply))?\s*(?:to\s+([^:,]+?)\s+)?(?:about|on|for|saying|regarding|:)\s*(.+)$",
            raw,
            re.IGNORECASE,
        )
        if not social_m:
            social_m = re.match(r"^(linkedin|x|twitter|tweet|instagram|email|whatsapp)\s*:\s*(.+)$", raw, re.IGNORECASE)
            if social_m:
                plat, recipient, topic = social_m.group(1), "", social_m.group(2)
            else:
                plat = recipient = topic = ""
        else:
            plat, recipient, topic = social_m.group(1), (social_m.group(2) or "").strip(), social_m.group(3).strip()

        if plat and topic:
            draft = self.draft_social_post(platform=plat, topic=topic, llm_caller=llm_caller, recipient=recipient)
            parts = [f"**Staged {draft['platform'].upper()} Draft #{draft['id']}** (`pending_approval` — nothing posted automatically):"]
            if len(draft["thread"]) > 1:
                for i, chunk in enumerate(draft["thread"], start=1):
                    parts.append(f"\nTweet {i}:\n{chunk}")
            else:
                parts.append(f"\n{draft['body']}")
            if draft.get("compose_url"):
                parts.append(f"\nSafe Compose Link: {draft['compose_url']}")
            parts.append(f"\nReply `approve draft {draft['id']}` to mark ready, or `reject draft {draft['id']}` to discard.")
            return {"action": "owner_draft_staged", "reply": "\n".join(parts), "data": draft}

        # 5. Complete / Done Task
        done_m = re.match(r"^(?:complete|finish|close|done)\s+task\s+#?(\d+)$", raw, re.IGNORECASE)
        if done_m:
            try:
                task = self.update_task_status(int(done_m.group(1)), "done")
                return {"action": "owner_task_done", "reply": f"Completed task #{task['id']}: **{task['title']}**.", "data": task}
            except KeyError as exc:
                return {"action": "owner_task_done", "reply": str(exc), "data": None}

        # 6. Add Task / Todo / Reminder
        task_m = re.match(
            r"^(?:add\s+(?:a\s+)?(?:(critical|high|low)\s+(?:priority\s+)?)?(?:(work|personal|social|health|finance|admin)\s+)?task|todo|remind\s+me\s+to)\s*:?\s+(.+)$",
            raw,
            re.IGNORECASE,
        )
        if task_m:
            prio = (task_m.group(1) or "normal").lower()
            cat = (task_m.group(2) or "work").lower()
            body = task_m.group(3).strip()
            due_m = re.search(r"\b(?:due|by)\s+([0-9]{4}-[0-9]{2}-[0-9]{2}|today|tomorrow|[a-z]+\s+\d{1,2})\s*$", body, re.IGNORECASE)
            due = ""
            if due_m:
                due = due_m.group(1)
                body = body[: due_m.start()].strip(" ,-")
            task = self.add_task(body, category=cat, priority=prio, due_at=due)
            due_txt = f", due {task['due_at']}" if task["due_at"] else ""
            return {
                "action": "owner_task_added",
                "reply": f"Added task **#{task['id']}** [{task['priority'].upper()} / {task['category']}{due_txt}]: {task['title']}",
                "data": task,
            }

        # 7. List Tasks
        if re.search(r"\b(show|list|my|check|view)\s+(?:open\s+)?tasks?\b|\bmy\s+todos?\b", low):
            tasks = self.list_tasks(status="open", limit=20)
            if not tasks:
                return {"action": "owner_list_tasks", "reply": "No open tasks — your list is clear.", "data": []}
            lines = [f"**Open Tasks ({len(tasks)}):**"]
            for t in tasks:
                due = f" (due {t['due_at']})" if t["due_at"] else ""
                lines.append(f"- [#{t['id']} {t['priority'].upper()} | {t['category']}] {t['title']}{due}")
            return {"action": "owner_list_tasks", "reply": "\n".join(lines), "data": tasks}

        # 8. Schedule Add / View
        sched_m = re.match(r"^schedule\s+(.+?)\s+(?:at|on|for)\s+(.+)$", raw, re.IGNORECASE)
        if sched_m:
            item = self.add_schedule_item(sched_m.group(1).strip(), sched_m.group(2).strip())
            return {
                "action": "owner_schedule_added",
                "reply": f"Scheduled **#{item['id']}**: {item['title']} at **{item['start_at']}**.",
                "data": item,
            }
        if re.search(r"\b(my|show|list|view)\s+(?:schedule|calendar|agenda)\b", low):
            items = self.list_schedule(status="upcoming", limit=15)
            if not items:
                return {"action": "owner_list_schedule", "reply": "No upcoming schedule blocks saved.", "data": []}
            lines = [f"**Upcoming Schedule ({len(items)}):**"]
            for s in items:
                lines.append(f"- [#{s['id']}] {s['start_at']} — {s['title']}")
            return {"action": "owner_list_schedule", "reply": "\n".join(lines), "data": items}

        # 9. Wellness Check-In
        well_m = re.match(r"^(?:log\s+)?(?:energy|wellness)\s+(?:is\s+)?([1-5])(?:/5)?(?:\s*[-,:]?\s*(.+))?$", raw, re.IGNORECASE)
        if well_m:
            w = self.log_wellness(energy=int(well_m.group(1)), note=(well_m.group(2) or "").strip())
            advice = " Take a 15-minute reset, drink water, and postpone heavy work." if w["energy"] <= 2 else " Solid momentum — protect your focus window."
            return {"action": "owner_wellness_logged", "reply": f"Logged energy **{w['energy']}/5**.{advice}", "data": w}

        # 10. Preferences / Voice Profile
        pref_m = re.match(r"^set\s+(linkedin\s+tone|x\s+tone|voice\s+style|focus\s+hours|sleep\s+target|priorities|role)\s+(?:to\s+)?(.+)$", raw, re.IGNORECASE)
        if pref_m:
            key = pref_m.group(1).lower().replace(" ", "_")
            prefs = self.set_preference(key, pref_m.group(2).strip())
            return {"action": "owner_pref_updated", "reply": f"Updated `{key}` → `{prefs[key]}`.", "data": prefs}
        if re.search(r"\b(my|show|view)\s+(?:owner\s+)?(?:preferences|voice\s+profile|writing\s+voice)\b", low):
            prefs = self.get_preferences()
            lines = ["**Owner Voice & Life Preferences:**"] + [f"- **{k}:** {v}" for k, v in prefs.items()]
            return {"action": "owner_preferences", "reply": "\n".join(lines), "data": prefs}

        # 11. Owner Identity ("who am i" / "my profile")
        if re.search(r"\b(who\s+am\s+i|about\s+me|my\s+profile|tell\s+me\s+about\s+myself)\b", low):
            md = load_user_profile_md(1800)
            if md:
                return {"action": "owner_profile", "reply": md, "data": {"profile_path": str(USER_PROFILE_PATH)}}
            prefs = self.get_preferences()
            return {"action": "owner_profile", "reply": f"{prefs.get('owner_name')} — {prefs.get('role')}", "data": prefs}

        # 12. Git Digest & Build-in-Public Post Generator
        if re.search(r"\b(git\s+digest|recent\s+commits|build\s+in\s+public|commits?\s+(?:to|into)\s+(?:a\s+)?linkedin)\b", low):
            from paigen.tools.git_digest import collect_git_digest, build_public_post_brief
            digest = collect_git_digest()
            if not digest.get("ok"):
                return {"action": "owner_git_digest", "reply": digest.get("error", "Git digest unavailable."), "data": digest}
            if "linkedin" in low or "build in public" in low or "post" in low:
                brief = build_public_post_brief(digest)
                draft = self.draft_social_post("linkedin", topic=brief, llm_caller=llm_caller)
                return {
                    "action": "owner_git_build_in_public",
                    "reply": f"{digest['summary_text']}\n\n**Staged Build-in-Public LinkedIn Draft #{draft['id']}** (`pending_approval`):\n\n{draft['body']}\n\nReply `approve draft {draft['id']}` to mark ready.",
                    "data": {"digest": digest, "draft": draft},
                }
            return {"action": "owner_git_digest", "reply": digest["summary_text"], "data": digest}

        # 13. Daily Engineering / DSA / Google APM Coaching Drill
        if re.search(r"\b(daily\s+drill|dsa\s+drill|apm\s+case|product\s+case|coach\s+me|study\s+plan)\b", low):
            from paigen.tools.skill_coach import format_daily_coaching_plan
            plan_txt = format_daily_coaching_plan()
            return {"action": "owner_skill_coach", "reply": plan_txt, "data": {"plan": plan_txt}}

        # 14. HITL Official LinkedIn Publishing (ONLY after explicit approve draft <id>!)
        pub_m = re.match(r"^(?:publish|post)\s+(?:draft\s+)?#?(\d+)(?:\s+(?:to|on)\s+linkedin)?$", raw, re.IGNORECASE)
        if pub_m:
            did = int(pub_m.group(1))
            try:
                draft = self.get_draft(did)
            except KeyError as exc:
                return {"action": "owner_linkedin_publish", "reply": str(exc), "data": None}
            if draft["status"] != "approved_ready":
                return {
                    "action": "owner_linkedin_publish",
                    "reply": f"Blocked by MuseSentinel HITL gate: Draft #{did} is `{draft['status']}`. Run `approve draft {did}` first before publishing.",
                    "data": draft,
                }
            from paigen.tools.linkedin_publisher import LinkedInPublisher
            pub_res = LinkedInPublisher().publish_post(draft["body"], hitl_approved=True)
            if pub_res.get("status") == "published":
                self.decide_draft(did, "posted", note=f"urn={pub_res.get('post_urn', '')}")
                return {"action": "owner_linkedin_publish", "reply": f"Published Draft #{did} via official LinkedIn Posts API (`{pub_res.get('post_urn', '')}`).", "data": pub_res}
            return {
                "action": "owner_linkedin_publish",
                "reply": f"{pub_res.get('message') or pub_res.get('error')}\nSafe Compose Link: {pub_res.get('compose_url', draft.get('compose_url', ''))}",
                "data": pub_res,
            }

        # 15. Hover / Switch Screen & Draft Comment Under Visible LinkedIn or X Post (NEVER auto-submits!)
        cmt_m = re.search(r"\b(?:hover|switch|read|comment|reply)\b.*\b(linkedin|x|twitter)\b|\b(linkedin|x|twitter)\s+comment\b", low)
        if cmt_m and ("comment" in low or "reply" in low):
            plat = (cmt_m.group(1) or cmt_m.group(2) or "linkedin").lower()
            from paigen.tools.social_copilot import MuseSocialCopilot
            res = MuseSocialCopilot.inspect_and_draft_comment(plat, owner_hub=self, llm_caller=llm_caller, switch_screen=True)
            if not res.get("ok"):
                return {"action": "owner_social_comment", "reply": res.get("error", "Could not inspect post on screen."), "data": res}
            d = res["draft"]
            return {
                "action": "owner_social_comment",
                "reply": (
                    f"**Staged {d['platform'].upper()} Draft #{d['id']}** (`pending_approval` — nothing auto-submitted):\n\n"
                    f"{d['body']}\n\n"
                    f"Reply `approve draft {d['id']}` then `type draft {d['id']}` to type it into the focused comment box without pressing Post."
                ),
                "data": res,
            }

        # 16. Type Approved Draft Into Focused Comment Box (NEVER presses Enter/Post!)
        type_m = re.match(r"^type\s+(?:draft|comment|reply)\s+#?(\d+)$", raw, re.IGNORECASE)
        if type_m:
            did = int(type_m.group(1))
            try:
                draft = self.get_draft(did)
            except KeyError as exc:
                return {"action": "owner_type_draft", "reply": str(exc), "data": None}
            from paigen.tools.social_copilot import MuseSocialCopilot
            tr = MuseSocialCopilot.type_approved_draft(draft, auto_submit=False)
            if tr.get("ok"):
                return {
                    "action": "owner_type_draft",
                    "reply": f"Typed approved Draft #{did} ({tr['chars_typed']} chars) into the focused input box. Review and click Post/Enter yourself (auto-submit disabled for account safety).",
                    "data": tr,
                }
            return {"action": "owner_type_draft", "reply": tr.get("error", "Could not type draft."), "data": tr}

        return None

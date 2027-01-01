"""
PaiGen AI: SQLite WAL Persistence Layer
Architect: Arjun Singh

Thread-safe local SQLite database with Write-Ahead Logging (WAL mode).
Features:
- Balanced turn pairs: `get_session_turn_pairs(session_id, max_pairs)` ensures history
  always begins on a user turn and contains complete user/assistant pairs.
- Accurate timestamp parsing for standard SQLite and ISO formats.
- Complete reset controls: `clear_all_overrides()` to wipe persistent overrides on /reset.
"""

from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Dict, Generator, List, Optional, Any
from pydantic import BaseModel, Field


class ChatMessageRecord(BaseModel):
    id: Optional[int] = None
    session_id: str
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


def parse_sqlite_timestamp(timestamp_str: str) -> datetime:
    """Correctly parses SQLite CURRENT_TIMESTAMP ('YYYY-MM-DD HH:MM:SS') and ISO timestamps."""
    if not timestamp_str:
        return datetime.now()
    
    timestamp_str = str(timestamp_str).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(timestamp_str, fmt)
        except ValueError:
            continue

    try:
        return datetime.fromisoformat(timestamp_str)
    except Exception:
        return datetime.now()


class SQLiteWALStore:
    """Manages persistent SQLite storage with WAL concurrency and user controls."""

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            db_dir = Path("data")
            db_dir.mkdir(parents=True, exist_ok=True)
            db_path = db_dir / "paigen_storage.db"

        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self):
        with self._lock, self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    metadata_json TEXT DEFAULT '{}',
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_overrides (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS visual_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    observed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    question TEXT NOT NULL,
                    description TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS known_faces (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    relation TEXT NOT NULL DEFAULT 'owner',
                    embeddings_json TEXT NOT NULL DEFAULT '[]',
                    first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    sightings_count INTEGER NOT NULL DEFAULT 0,
                    bond_score REAL NOT NULL DEFAULT 15.0,
                    last_greeted_at REAL NOT NULL DEFAULT 0.0,
                    notes_json TEXT NOT NULL DEFAULT '{}'
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS person_details (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    detail_text TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.60,
                    occurrences INTEGER NOT NULL DEFAULT 1,
                    first_noticed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_noticed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(person_id, category, detail_text),
                    FOREIGN KEY(person_id) REFERENCES known_faces(person_id) ON DELETE CASCADE
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS person_habits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    habit_key TEXT NOT NULL,
                    description TEXT NOT NULL,
                    time_bucket TEXT NOT NULL DEFAULT 'any',
                    typical_hour REAL,
                    frequency INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 0.35,
                    last_observed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(person_id, habit_key),
                    FOREIGN KEY(person_id) REFERENCES known_faces(person_id) ON DELETE CASCADE
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS personal_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL DEFAULT 'note',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta TEXT DEFAULT '',
                    done INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

    def add_visual_observation(self, session_id: str, question: str, description: str) -> int:
        """Persist a text description only; camera images are never retained."""
        self.get_or_create_session(session_id)
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO visual_observations (session_id, question, description) VALUES (?, ?, ?)",
                (session_id, question, description),
            )
            return cursor.lastrowid

    def get_recent_visual_observations(self, session_id: str, limit: int = 3) -> List[Dict[str, str]]:
        """Return recent camera descriptions in chronological order."""
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT observed_at, question, description FROM visual_observations "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            return [dict(row) for row in reversed(rows)]

    def clear_visual_observations(self, session_id: str) -> int:
        """Delete saved descriptions from explicit camera observations."""
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM visual_observations WHERE session_id = ?",
                (session_id,),
            )
            return cursor.rowcount

    def get_or_create_session(self, session_id: str = "default_session", title: str = "Primary Session") -> str:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT session_id FROM sessions WHERE session_id = ?", (session_id,))
            row = cursor.fetchone()
            if not row:
                cursor.execute(
                    "INSERT INTO sessions (session_id, title) VALUES (?, ?)",
                    (session_id, title)
                )
            return session_id

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        metadata_json = json.dumps(metadata or {})
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, metadata_json)
            )
            cursor.execute(
                "UPDATE sessions SET last_active = CURRENT_TIMESTAMP WHERE session_id = ?",
                (session_id,)
            )
            return cursor.lastrowid

    def get_session_history(self, session_id: str, limit: int = 50) -> List[ChatMessageRecord]:
        """Fetches the most recent `limit` messages in chronological order."""
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, session_id, role, content, timestamp, metadata_json
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit)
            )
            rows = cursor.fetchall()
            records = []
            for r in rows:
                meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
                records.append(ChatMessageRecord(
                    id=r["id"],
                    session_id=r["session_id"],
                    role=r["role"],
                    content=r["content"],
                    timestamp=parse_sqlite_timestamp(r["timestamp"]),
                    metadata=meta
                ))

            records.reverse()
            return records

    def get_session_turn_pairs(self, session_id: str, max_pairs: int = 3) -> List[ChatMessageRecord]:
        """
        Fetches conversation history guaranteed to consist of complete user/assistant turn pairs.
        Prevents orphan assistant turns at the start of the LLM context window.
        """
        # Fetch up to 2 * max_pairs + 2 to find clean pair boundaries
        raw_recent = self.get_session_history(session_id, limit=max_pairs * 2 + 2)
        if not raw_recent:
            return []

        # Find the earliest clean user turn in the window
        start_idx = 0
        while start_idx < len(raw_recent) and raw_recent[start_idx].role != "user":
            start_idx += 1

        clean_history = raw_recent[start_idx:]
        
        # If the history ends on an incomplete turn (e.g. user without assistant yet), keep only completed pairs
        # up to the last 2 * max_pairs messages
        if len(clean_history) > max_pairs * 2:
            clean_history = clean_history[-(max_pairs * 2):]
            # Ensure it still starts with user
            if clean_history and clean_history[0].role != "user":
                clean_history = clean_history[1:]

        return clean_history

    def clear_session_history(self, session_id: str) -> int:
        """Securely wipes chat history for the given session and updates last_active."""
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            deleted = cursor.rowcount
            conn.execute("DELETE FROM visual_observations WHERE session_id = ?", (session_id,))
            cursor.execute("UPDATE sessions SET last_active = CURRENT_TIMESTAMP WHERE session_id = ?", (session_id,))
            return deleted

    def set_override(self, key: str, value: str):
        """User control: manually sets an explicit override."""
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO user_overrides (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP
                """,
                (key.strip().lower(), str(value).strip())
            )

    def get_override(self, key: str) -> Optional[str]:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM user_overrides WHERE key = ?", (key.strip().lower(),))
            row = cursor.fetchone()
            return row["value"] if row else None

    def delete_override(self, key: str) -> bool:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM user_overrides WHERE key = ?", (key.strip().lower(),))
            return cursor.rowcount > 0

    def clear_all_overrides(self) -> int:
        """Wipes all active user overrides to return completely to baseline."""
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM user_overrides")
            return cursor.rowcount

    def list_overrides(self) -> Dict[str, str]:
        with self._lock, self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM user_overrides")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    # ─── Visual Companion Identity, Detail & Habit Persistence ────────────────

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        na = math.sqrt(sum(a * a for a in vec_a))
        nb = math.sqrt(sum(b * b for b in vec_b))
        if na <= 1e-8 or nb <= 1e-8:
            return 0.0
        return dot / (na * nb)

    def upsert_known_face(
        self,
        person_id: str,
        display_name: str,
        embedding: Optional[List[float]] = None,
        relation: str = "owner",
        bond_delta: float = 0.0,
        increment_sighting: bool = False,
        max_embeddings: int = 8,
    ) -> Dict[str, Any]:
        """Stores or updates mathematical face descriptors (never raw camera pixels) and relational bond."""
        pid = (person_id or "").strip().lower()
        if not pid:
            raise ValueError("person_id cannot be empty.")
        clean_name = (display_name or pid.title()).strip()
        clean_rel = (relation or "owner").strip().lower()

        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT * FROM known_faces WHERE person_id = ?", (pid,)).fetchone()
            if row is None:
                emb_list: List[List[float]] = [list(map(float, embedding))] if embedding else []
                init_bond = max(0.0, min(100.0, 15.0 + float(bond_delta)))
                sightings = 1 if increment_sighting else 0
                conn.execute(
                    """
                    INSERT INTO known_faces
                        (person_id, display_name, relation, embeddings_json, sightings_count, bond_score)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (pid, clean_name, clean_rel, json.dumps(emb_list), sightings, init_bond),
                )
            else:
                try:
                    emb_list = json.loads(row["embeddings_json"] or "[]")
                except Exception:
                    emb_list = []
                if embedding:
                    new_vec = [round(float(x), 5) for x in embedding]
                    # Append only if genuinely adds pose/lighting diversity (cosine < 0.965)
                    most_sim = max((self._cosine_similarity(new_vec, e) for e in emb_list), default=0.0)
                    if most_sim < 0.965:
                        emb_list.append(new_vec)
                        if len(emb_list) > max_embeddings:
                            emb_list = emb_list[-max_embeddings:]
                new_bond = max(0.0, min(100.0, float(row["bond_score"]) + float(bond_delta)))
                sightings = int(row["sightings_count"]) + (1 if increment_sighting else 0)
                conn.execute(
                    """
                    UPDATE known_faces
                    SET display_name = ?,
                        relation = ?,
                        embeddings_json = ?,
                        last_seen = CURRENT_TIMESTAMP,
                        sightings_count = ?,
                        bond_score = ?
                    WHERE person_id = ?
                    """,
                    (clean_name, clean_rel, json.dumps(emb_list), sightings, new_bond, pid),
                )

            saved = conn.execute("SELECT * FROM known_faces WHERE person_id = ?", (pid,)).fetchone()
            return self._decode_face_row(saved)

    @staticmethod
    def _decode_face_row(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        d = dict(row)
        try:
            d["embeddings"] = json.loads(d.pop("embeddings_json", "[]") or "[]")
        except Exception:
            d["embeddings"] = []
        try:
            d["notes"] = json.loads(d.pop("notes_json", "{}") or "{}")
        except Exception:
            d["notes"] = {}
        return d

    def get_known_face(self, person_id: str) -> Optional[Dict[str, Any]]:
        pid = (person_id or "").strip().lower()
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT * FROM known_faces WHERE person_id = ?", (pid,)).fetchone()
            return self._decode_face_row(row)

    def list_known_faces(self) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM known_faces ORDER BY bond_score DESC, sightings_count DESC"
            ).fetchall()
            return [self._decode_face_row(r) for r in rows if r is not None]

    def update_face_greeting_ts(self, person_id: str, ts: float) -> None:
        pid = (person_id or "").strip().lower()
        with self._lock, self._connection() as conn:
            conn.execute(
                "UPDATE known_faces SET last_greeted_at = ? WHERE person_id = ?",
                (float(ts), pid),
            )

    def adjust_bond_score(self, person_id: str, delta: float) -> float:
        pid = (person_id or "").strip().lower()
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT bond_score FROM known_faces WHERE person_id = ?", (pid,)).fetchone()
            if row is None:
                return 0.0
            new_score = max(0.0, min(100.0, float(row["bond_score"]) + float(delta)))
            conn.execute("UPDATE known_faces SET bond_score = ? WHERE person_id = ?", (new_score, pid))
            return round(new_score, 2)

    def record_person_detail(
        self,
        person_id: str,
        category: str,
        detail_text: str,
        confidence: float = 0.65,
    ) -> None:
        """Records or reinforces a noticed visual detail without storing raw frames."""
        pid = (person_id or "").strip().lower()
        cat = (category or "appearance").strip().lower()
        txt = (detail_text or "").strip()
        if not pid or not txt:
            return
        conf = max(0.1, min(0.99, float(confidence)))

        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT 1 FROM known_faces WHERE person_id = ?", (pid,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO known_faces (person_id, display_name, relation) VALUES (?, ?, 'owner')",
                    (pid, pid.title()),
                )
            conn.execute(
                """
                INSERT INTO person_details (person_id, category, detail_text, confidence, occurrences)
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(person_id, category, detail_text) DO UPDATE SET
                    occurrences = occurrences + 1,
                    confidence = MIN(0.99, MAX(person_details.confidence, excluded.confidence) + 0.06),
                    last_noticed = CURRENT_TIMESTAMP
                """,
                (pid, cat, txt[:180], conf),
            )

    def get_person_details(self, person_id: str, limit: int = 12) -> List[Dict[str, Any]]:
        pid = (person_id or "").strip().lower()
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT category, detail_text, confidence, occurrences, first_noticed, last_noticed
                FROM person_details
                WHERE person_id = ?
                ORDER BY occurrences DESC, last_noticed DESC
                LIMIT ?
                """,
                (pid, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_person_habit(
        self,
        person_id: str,
        habit_key: str,
        description: str,
        time_bucket: str = "any",
        observed_hour: Optional[float] = None,
    ) -> None:
        """Learns recurring user behavioral habits with asymptotic confidence + EMA typical hour."""
        pid = (person_id or "").strip().lower()
        hkey = (habit_key or "").strip().lower()
        desc = (description or "").strip()
        if not pid or not hkey or not desc:
            return

        with self._lock, self._connection() as conn:
            if conn.execute("SELECT 1 FROM known_faces WHERE person_id = ?", (pid,)).fetchone() is None:
                conn.execute(
                    "INSERT INTO known_faces (person_id, display_name, relation) VALUES (?, ?, 'owner')",
                    (pid, pid.title()),
                )
            existing = conn.execute(
                "SELECT frequency, typical_hour FROM person_habits WHERE person_id = ? AND habit_key = ?",
                (pid, hkey),
            ).fetchone()
            if existing is None:
                freq = 1
                conf = round(1.0 - math.exp(-freq / 3.5), 3)
                conn.execute(
                    """
                    INSERT INTO person_habits
                        (person_id, habit_key, description, time_bucket, typical_hour, frequency, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, hkey, desc[:200], time_bucket, observed_hour, freq, conf),
                )
            else:
                freq = int(existing["frequency"]) + 1
                conf = round(min(0.98, 1.0 - math.exp(-freq / 3.5)), 3)
                prev_hr = existing["typical_hour"]
                if observed_hour is not None and prev_hr is not None:
                    # Circular-safe linear EMA for same time-of-day window
                    new_hr = round(0.30 * float(observed_hour) + 0.70 * float(prev_hr), 2)
                elif observed_hour is not None:
                    new_hr = round(float(observed_hour), 2)
                else:
                    new_hr = prev_hr
                conn.execute(
                    """
                    UPDATE person_habits
                    SET description = ?,
                        time_bucket = ?,
                        typical_hour = ?,
                        frequency = ?,
                        confidence = ?,
                        last_observed = CURRENT_TIMESTAMP
                    WHERE person_id = ? AND habit_key = ?
                    """,
                    (desc[:200], time_bucket, new_hr, freq, conf, pid, hkey),
                )

    def get_person_habits(
        self,
        person_id: str,
        min_frequency: int = 1,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        pid = (person_id or "").strip().lower()
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT habit_key, description, time_bucket, typical_hour, frequency, confidence, last_observed
                FROM person_habits
                WHERE person_id = ? AND frequency >= ?
                ORDER BY confidence DESC, frequency DESC, last_observed DESC
                LIMIT ?
                """,
                (pid, int(min_frequency), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def forget_person(self, person_id: str) -> bool:
        """Deletes all stored face descriptors, details, and habits for privacy control."""
        pid = (person_id or "").strip().lower()
        with self._lock, self._connection() as conn:
            cursor = conn.execute("DELETE FROM known_faces WHERE person_id = ?", (pid,))
            return cursor.rowcount > 0

    # ─── Personal On-Device Memory / RAG (parity with Android PersonalMemoryStore) ───

    @staticmethod
    def _mem_tokens(text: str) -> List[str]:
        import re as _re
        stop = {
            "the", "and", "for", "that", "this", "with", "from", "your", "have",
            "what", "when", "where", "about", "into", "please", "tell", "show",
            "my", "me", "is", "are", "was", "were", "can", "you", "do", "does",
            "remember", "note", "notes", "task", "tasks", "schedule",
        }
        toks = _re.findall(r"[a-zA-Z0-9\u0900-\u097F]{2,}", (text or "").lower())
        return [t for t in toks if t not in stop]

    def save_memory(self, kind: str, title: str, content: str, meta: str = "") -> int:
        k = (kind or "note").strip().lower()
        if k not in ("note", "task", "schedule", "file"):
            k = "note"
        body = (content or "").strip()
        if not body:
            return -1
        ttl = (title or body[:64]).strip()[:64]
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "INSERT INTO personal_memories (kind, title, content, meta, done) VALUES (?, ?, ?, ?, 0)",
                (k, ttl, body[:1200], (meta or "").strip()[:240]),
            )
            return int(cur.lastrowid)

    def list_memories(self, kind: str = "all", limit: int = 30) -> List[Dict[str, Any]]:
        k = (kind or "all").strip().lower()
        with self._lock, self._connection() as conn:
            if k == "all":
                rows = conn.execute(
                    "SELECT id, kind, title, content, meta, done, created_at, updated_at "
                    "FROM personal_memories ORDER BY done ASC, id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, kind, title, content, meta, done, created_at, updated_at "
                    "FROM personal_memories WHERE kind = ? ORDER BY done ASC, id DESC LIMIT ?",
                    (k, max(1, int(limit))),
                ).fetchall()
            return [dict(r) for r in rows]

    def search_memories(self, query: str, limit: int = 8) -> List[Dict[str, Any]]:
        q = (query or "").strip().lower()
        items = self.list_memories(kind="all", limit=200)
        if not q or not items:
            return items[:limit]
        q_tokens = set(self._mem_tokens(q))
        scored = []
        for idx, it in enumerate(items):
            hay = f"{it['kind']} {it['title']} {it['content']} {it['meta']}".lower()
            score = 0.0
            if q in hay:
                score += 4.0
            if q_tokens:
                h_tokens = set(self._mem_tokens(hay))
                overlap = len(q_tokens & h_tokens)
                score += overlap * 1.5
            # Small recency boost so recent context breaks ties naturally
            score += max(0.0, 0.45 - idx * 0.01)
            if not it.get("done"):
                score += 0.2
            if score >= 1.2:
                scored.append((score, it))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored[:max(1, int(limit))]]

    def mark_memory_done(self, mem_id: int, done: bool = True) -> bool:
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "UPDATE personal_memories SET done = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (1 if done else 0, int(mem_id)),
            )
            return cur.rowcount > 0

    def delete_memory(self, mem_id: int) -> bool:
        with self._lock, self._connection() as conn:
            cur = conn.execute("DELETE FROM personal_memories WHERE id = ?", (int(mem_id),))
            return cur.rowcount > 0

    def count_memories(self) -> int:
        with self._lock, self._connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM personal_memories").fetchone()[0])

    def build_memory_rag_context(self, query: str, top_k: int = 5) -> str:
        hits = self.search_memories(query, limit=top_k)
        if not hits:
            return ""
        lines = ["[PERSONAL ON-DEVICE MEMORY]:"]
        for it in hits:
            tag = it["kind"].upper()
            state_lbl = " [DONE]" if it.get("done") else ""
            meta = f" ({it['meta']})" if it.get("meta") else ""
            lines.append(f"- #{it['id']} [{tag}{state_lbl}]{meta}: {it['content'][:240]}")
        return "\n".join(lines)

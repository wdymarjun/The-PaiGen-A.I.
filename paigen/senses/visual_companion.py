"""
PaiGen AI: Edge Visual Person Memory, Micro-Habit & Relational Bonding Engine
Architect: Arjun Singh

Upgrades PaiGen's camera from stateless motion/frame snapshots into a local,
privacy-first human companion:
1. Illumination-Invariant Face Recognition (`extract_face_descriptor`):
   Extracts a 128-D L2-normalized CLAHE + multi-grid spatial/Sobel descriptor
   directly on CPU in milliseconds. Never saves raw images to disk.
2. Subtle Detail & Change Noticing (`ingest_visual_details`):
   Tracks persistent vs. newly noticed details (glasses, headphones, coffee/water
   mug, posture, room lighting) and spots small human changes naturally.
3. Time-of-Day Habit ML (`_learn_habits_from_observation`):
   Learns recurring schedules and micro-habits using EMA typical hour and
   asymptotic frequency confidence in SQLiteWALStore.
4. Organic Relational Bond (`evaluate_human_checkin`):
   Tracks familiarity tier, return-after-absence warmth, and gentle care prompts
   when deep work or fatigue accumulates.
"""

import base64
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import os
import re
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from paigen.database.sqlite_store import SQLiteWALStore

logger = logging.getLogger("PaiGen.Senses.VisualCompanion")

try:
    import cv2
    CV2_OK = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    CV2_OK = False

OLLAMA_URL = os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434")
VISION_MODEL = os.getenv("PAIGEN_VISION_MODEL", "qwen2.5vl:3b")


def _cosine_sim(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _time_bucket_for_hour(hour: float) -> str:
    h = hour % 24.0
    if 5.5 <= h < 12.0:
        return "morning"
    if 12.0 <= h < 17.0:
        return "afternoon"
    if 17.0 <= h < 22.0:
        return "evening"
    return "late_night"


def familiarity_tier(bond_score: float) -> str:
    if bond_score >= 80.0:
        return "Close Confidant"
    if bond_score >= 50.0:
        return "Trusted Companion"
    if bond_score >= 25.0:
        return "Familiar Friend"
    return "New Acquaintance"


def extract_face_descriptor(face_img: Any) -> Optional[List[float]]:
    """
    Computes an illumination-normalized 128-D face embedding from a BGR or grayscale crop.
    Combines an 8x8 local intensity layout (64-D) with a 4x4 x 4-bin Sobel gradient
    histogram (64-D) after CLAHE contrast equalization, L2-normalized.
    """
    if face_img is None or not hasattr(face_img, "ndim") or face_img.size == 0:
        return None
    try:
        arr = np.asarray(face_img)
        if arr.ndim == 3:
            if CV2_OK:
                gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            else:
                gray = np.mean(arr[:, :, :3], axis=2).astype(np.uint8)
        elif arr.ndim == 2:
            gray = arr.astype(np.uint8, copy=False)
        else:
            return None

        h, w = gray.shape[:2]
        if h < 12 or w < 12:
            return None

        # Trim outer 10% border to suppress background clutter behind ears/hair
        dy, dx = int(h * 0.10), int(w * 0.10)
        core = gray[dy : h - dy, dx : w - dx]
        if core.shape[0] < 8 or core.shape[1] < 8:
            core = gray

        if CV2_OK:
            resized = cv2.resize(core, (48, 48), interpolation=cv2.INTER_AREA)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            norm_img = clahe.apply(resized).astype(np.float32)
            gx = cv2.Sobel(norm_img, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(norm_img, cv2.CV_32F, 0, 1, ksize=3)
            grid_8 = cv2.resize(norm_img, (8, 8), interpolation=cv2.INTER_AREA).reshape(-1)
        else:
            # Pure-NumPy fallback resize to 48x48
            yi = np.linspace(0, core.shape[0] - 1, 48).astype(int)
            xi = np.linspace(0, core.shape[1] - 1, 48).astype(int)
            norm_img = core[np.ix_(yi, xi)].astype(np.float32)
            p_min, p_max = float(norm_img.min()), float(norm_img.max())
            if p_max > p_min:
                norm_img = (norm_img - p_min) * (255.0 / (p_max - p_min))
            gy, gx = np.gradient(norm_img)
            yi8 = np.linspace(0, 47, 8).astype(int)
            xi8 = np.linspace(0, 47, 8).astype(int)
            grid_8 = norm_img[np.ix_(yi8, xi8)].reshape(-1)

        # Zero-mean unit-variance intensity layout (64 dims)
        g_std = float(np.std(grid_8))
        spatial_feat = (grid_8 - float(np.mean(grid_8))) / (g_std if g_std > 1e-5 else 1.0)

        # 4x4 spatial cells x 4-bin unsigned orientation histogram (64 dims)
        mag = np.hypot(gx, gy)
        ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)
        bins = np.clip((ang // 45.0).astype(int), 0, 3)

        hog_feats: List[float] = []
        cell_h, cell_w = 12, 12
        for cy in range(4):
            for cx in range(4):
                c_mag = mag[cy * cell_h : (cy + 1) * cell_h, cx * cell_w : (cx + 1) * cell_w]
                c_bin = bins[cy * cell_h : (cy + 1) * cell_h, cx * cell_w : (cx + 1) * cell_w]
                for b in range(4):
                    hog_feats.append(float(np.sum(c_mag[c_bin == b])))

        hog_arr = np.asarray(hog_feats, dtype=np.float32)
        hog_norm = float(np.linalg.norm(hog_arr))
        if hog_norm > 1e-6:
            hog_arr /= hog_norm
        sp_norm = float(np.linalg.norm(spatial_feat))
        if sp_norm > 1e-6:
            spatial_feat = spatial_feat / sp_norm

        vec = np.concatenate([spatial_feat.astype(np.float32), hog_arr], axis=0)
        total_norm = float(np.linalg.norm(vec))
        if total_norm <= 1e-8:
            return None
        vec /= total_norm
        return [round(float(x), 5) for x in vec.tolist()]
    except Exception as exc:
        logger.debug("Face descriptor extraction failed: %s", exc)
        return None


@dataclass
class FaceMatchResult:
    recognized: bool
    person_id: Optional[str] = None
    display_name: str = "Unknown Visitor"
    relation: str = "visitor"
    confidence: float = 0.0
    bond_score: float = 15.0
    familiarity: str = "New Acquaintance"
    sightings_count: int = 0
    is_returning_after_break: bool = False
    greeting_suggestion: str = ""
    fresh_notices: List[str] = field(default_factory=list)


class VisualCompanion:
    """
    Edge-first visual person recognition, subtle-detail observer, habit learner,
    and human-like relational bonding memory.
    """

    _default_instance: Optional["VisualCompanion"] = None
    _inst_lock = threading.Lock()

    def __init__(
        self,
        db_store: Optional[SQLiteWALStore] = None,
        match_threshold: float = 0.82,
    ):
        self.db = db_store or SQLiteWALStore()
        self.match_threshold = float(match_threshold)
        self._lock = threading.RLock()
        self._cascade = None

        # Ephemeral live session continuity (in-RAM only)
        self.active_person_id: Optional[str] = None
        self.active_display_name: str = ""
        self.active_confidence: float = 0.0
        self.session_first_seen_ts: float = 0.0
        self.last_face_seen_ts: float = 0.0
        self.last_care_prompt_ts: float = 0.0
        self._last_attr_state: Dict[str, Any] = {}
        self._fresh_notices: List[str] = []
        self._session_sighting_counted: set = set()

    @classmethod
    def get_instance(cls, db_store: Optional[SQLiteWALStore] = None) -> "VisualCompanion":
        with cls._inst_lock:
            if cls._default_instance is None:
                cls._default_instance = cls(db_store=db_store)
            return cls._default_instance

    def _ensure_cascade(self):
        if not CV2_OK:
            return None
        if self._cascade is not None:
            return self._cascade
        try:
            path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(path):
                fc = cv2.CascadeClassifier(path)
                if not fc.empty():
                    self._cascade = fc
        except Exception:
            self._cascade = None
        return self._cascade

    def detect_largest_face_box(self, frame_bgr: Any) -> Optional[Tuple[int, int, int, int]]:
        """Finds the largest frontal face box (x, y, w, h) in BGR/gray frame."""
        if not CV2_OK or frame_bgr is None or not hasattr(frame_bgr, "ndim") or frame_bgr.size == 0:
            return None
        fc = self._ensure_cascade()
        if fc is None:
            return None
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
            h, w = gray.shape[:2]
            scale = 1.0
            probe = gray
            if w > 320:
                scale = 320.0 / float(w)
                probe = cv2.resize(gray, (320, max(24, int(h * scale))))
            faces = fc.detectMultiScale(probe, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
            if len(faces) == 0:
                return None
            fx, fy, fw, fh = max(faces, key=lambda r: int(r[2]) * int(r[3]))
            return (int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale))
        except Exception:
            return None

    @staticmethod
    def _crop_face(frame_bgr: Any, box: Tuple[int, int, int, int]) -> Any:
        x, y, w, h = box
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(fw, x + w)
        y2 = min(fh, y + h)
        return frame_bgr[y1:y2, x1:x2]

    @staticmethod
    def _slugify_person(name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
        return slug or "visitor"

    def enroll_face(
        self,
        frame_or_crop: Any,
        display_name: str,
        relation: str = "owner",
        face_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        """Enrolls a person's mathematical face descriptor into local SQLite memory."""
        if frame_or_crop is None or not hasattr(frame_or_crop, "ndim") or frame_or_crop.size == 0:
            return {"status": "error", "message": "No valid camera frame provided for enrollment."}

        crop = frame_or_crop
        box = face_box or self.detect_largest_face_box(frame_or_crop)
        if box is not None:
            crop = self._crop_face(frame_or_crop, box)

        emb = extract_face_descriptor(crop)
        if emb is None:
            return {"status": "error", "message": "Could not extract clear facial features."}

        pid = self._slugify_person(display_name)
        saved = self.db.upsert_known_face(
            person_id=pid,
            display_name=display_name.strip().title(),
            embedding=emb,
            relation=relation,
            bond_delta=5.0,
            increment_sighting=True,
        )
        with self._lock:
            self.active_person_id = pid
            self.active_display_name = saved["display_name"]
            self.active_confidence = 1.0
            now = time.time()
            self.session_first_seen_ts = self.session_first_seen_ts or now
            self.last_face_seen_ts = now
            self._session_sighting_counted.add(pid)
        return {
            "status": "success",
            "person_id": pid,
            "display_name": saved["display_name"],
            "embeddings_stored": len(saved.get("embeddings", [])),
            "bond_score": round(float(saved.get("bond_score", 20.0)), 1),
        }

    def recognize_descriptor(self, embedding: List[float]) -> Optional[Tuple[Dict[str, Any], float]]:
        """Matches a 128-D face vector against known faces in SQLite."""
        known = self.db.list_known_faces()
        best_row: Optional[Dict[str, Any]] = None
        best_sim = 0.0
        for row in known:
            embs = row.get("embeddings") or []
            for ref in embs:
                sim = _cosine_sim(embedding, ref)
                if sim > best_sim:
                    best_sim = sim
                    best_row = row
        if best_row is not None and best_sim >= self.match_threshold:
            return best_row, round(best_sim, 4)
        return None

    def observe_frame(
        self,
        frame_bgr: Any,
        face_box: Optional[Tuple[int, int, int, int]] = None,
        now_ts: Optional[float] = None,
        current_hour: Optional[float] = None,
    ) -> FaceMatchResult:
        """
        Detects and recognizes the person in front of the camera, learns ambient room cues,
        refines face prototypes online, and tracks relational continuity/greetings.
        """
        now = time.time() if now_ts is None else float(now_ts)
        if frame_bgr is None or not hasattr(frame_bgr, "ndim") or frame_bgr.size == 0:
            return FaceMatchResult(recognized=False)

        box = face_box or self.detect_largest_face_box(frame_bgr)
        if box is None:
            # If whole passed image looks like an already-cropped face portrait (small), use it cleanly
            fh, fw = frame_bgr.shape[:2]
            if max(fh, fw) <= 160 and min(fh, fw) >= 24:
                box = (0, 0, fw, fh)
            else:
                return FaceMatchResult(recognized=False)

        crop = self._crop_face(frame_bgr, box)
        emb = extract_face_descriptor(crop)
        if emb is None:
            return FaceMatchResult(recognized=False)

        match = self.recognize_descriptor(emb)
        if match is None:
            with self._lock:
                self.active_confidence = 0.0
            return FaceMatchResult(recognized=False, display_name="Unknown Visitor")

        row, sim = match
        pid = row["person_id"]
        dname = row["display_name"]
        rel = row.get("relation", "owner")

        # Determine return-after-absence vs continuous presence
        with self._lock:
            was_away_sec = (now - self.last_face_seen_ts) if self.last_face_seen_ts > 0 else 99999.0
            switched_person = (self.active_person_id is not None and self.active_person_id != pid)
            returning = was_away_sec >= 1200.0 or switched_person or (pid not in self._session_sighting_counted)

            if switched_person or was_away_sec >= 1200.0 or self.session_first_seen_ts <= 0:
                self.session_first_seen_ts = now
            self.active_person_id = pid
            self.active_display_name = dname
            self.active_confidence = sim
            self.last_face_seen_ts = now

            first_session_sighting = pid not in self._session_sighting_counted
            self._session_sighting_counted.add(pid)

        # Online prototype evolution when high-confidence lighting/pose variation appears
        bond_delta = 0.6 if first_session_sighting else 0.0
        updated = self.db.upsert_known_face(
            person_id=pid,
            display_name=dname,
            embedding=emb if sim >= 0.87 else None,
            relation=rel,
            bond_delta=bond_delta,
            increment_sighting=first_session_sighting,
        )
        bond_val = float(updated.get("bond_score", row.get("bond_score", 15.0)))

        # Edge zero-VLM ambient cues: low ambient lighting & leaning close to camera
        hr = current_hour if current_hour is not None else (datetime.now().hour + datetime.now().minute / 60.0)
        self._learn_edge_ambient_cues(pid, frame_bgr, box, hr, now)

        greeting = ""
        last_greeted = float(updated.get("last_greeted_at") or 0.0)
        if returning and (last_greeted <= 0.0 or (now - last_greeted) >= 1800.0):
            self.db.update_face_greeting_ts(pid, now)
            greeting = self._compose_warm_greeting(pid, dname, bond_val, hr)
        else:
            care_msg = self.evaluate_caring_checkin(pid, now_ts=now)
            if care_msg:
                greeting = care_msg

        with self._lock:
            notices = list(self._fresh_notices[-3:])

        return FaceMatchResult(
            recognized=True,
            person_id=pid,
            display_name=dname,
            relation=rel,
            confidence=sim,
            bond_score=round(bond_val, 1),
            familiarity=familiarity_tier(bond_val),
            sightings_count=int(updated.get("sightings_count", 0)),
            is_returning_after_break=returning,
            greeting_suggestion=greeting,
            fresh_notices=notices,
        )

    def _learn_edge_ambient_cues(
        self,
        person_id: str,
        frame_bgr: Any,
        box: Tuple[int, int, int, int],
        hour: float,
        now_ts: float,
    ) -> None:
        """Zero-VLM edge heuristic for lighting, posture distance, and sitting streak habits."""
        try:
            fh, fw = frame_bgr.shape[:2]
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if (CV2_OK and frame_bgr.ndim == 3) else np.mean(frame_bgr[:, :, :3], axis=2) if frame_bgr.ndim == 3 else frame_bgr
            mean_luma = float(np.mean(gray))
            face_area_ratio = float(box[2] * box[3]) / float(max(1, fw * fh))

            bucket = _time_bucket_for_hour(hour)
            if bucket == "late_night":
                self.db.record_person_habit(
                    person_id,
                    "late_night_sessions",
                    "Often works or stays awake late at night in front of the laptop.",
                    time_bucket="late_night",
                    observed_hour=hour,
                )
            elif bucket == "morning":
                self.db.record_person_habit(
                    person_id,
                    "morning_start",
                    "Starts the day in front of the laptop in the morning.",
                    time_bucket="morning",
                    observed_hour=hour,
                )

            if mean_luma < 52.0:
                self._note_fresh_change("room lighting is quite dim (mostly screen glow)")
                self.db.record_person_detail(person_id, "environment", "often works under dim screen glow at night", confidence=0.60)
            if face_area_ratio > 0.24:
                self._note_fresh_change("leaning very close to the camera/screen")
                self.db.record_person_detail(person_id, "posture", "tends to lean close into the monitor", confidence=0.62)

            with self._lock:
                present_mins = (now_ts - self.session_first_seen_ts) / 60.0 if self.session_first_seen_ts > 0 else 0.0
            if present_mins >= 50.0:
                self.db.record_person_habit(
                    person_id,
                    "long_unbroken_sprints",
                    "Gets absorbed into 50+ minute unbroken focus streaks at the desk.",
                    time_bucket=bucket,
                    observed_hour=hour,
                )
        except Exception:
            pass

    def _note_fresh_change(self, phrase: str) -> None:
        clean = (phrase or "").strip()
        if not clean:
            return
        with self._lock:
            if clean not in self._fresh_notices:
                self._fresh_notices.append(clean)
                self._fresh_notices = self._fresh_notices[-6:]

    def analyze_details_with_vlm(
        self,
        frame_b64: str,
        person_id: Optional[str] = None,
        question: str = "",
        timeout: int = 30,
        ollama_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Runs a structured micro-detail & habit extraction pass over one camera frame
        and updates persistent visual memory + subtle change notices.
        """
        schema: Dict[str, Any] = {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "enum": ["happy", "smiling", "focused", "tired", "exhausted", "stressed", "surprised", "sad", "angry", "neutral"],
                },
                "glasses_worn": {"type": "boolean"},
                "headphones_worn": {"type": "boolean"},
                "outfit_note": {"type": "string"},
                "held_or_desk_item": {"type": "string"},
                "posture_cue": {
                    "type": "string",
                    "enum": ["upright", "leaning_close", "slouched", "resting_head_on_hand", "rubbing_eyes", "stretching", "absent"],
                },
                "lighting": {"type": "string", "enum": ["daylight", "warm_lamp", "dark_screen_glow"]},
                "notable_detail": {"type": "string"},
            },
            "required": ["expression", "glasses_worn", "headphones_worn", "posture_cue", "notable_detail"],
        }
        prompt = (
            "Observe the person and immediate surroundings gently and accurately. "
            "Notice small human details (glasses, headphones, mug/water bottle on desk, posture, lighting, fatigue/smile). "
            "Do not invent facts not visible."
            + (f" User context question: {question}" if question else "")
        )
        msg = {"role": "user", "content": prompt, "images": [frame_b64]}
        target_model = model_name or VISION_MODEL
        target_url = (ollama_url or OLLAMA_URL).rstrip("/")
        payload = {
            "model": target_model,
            "stream": False,
            "keep_alive": "20s",
            "format": schema,
            "messages": [msg],
            "options": {"temperature": 0.15},
        }
        parsed: Optional[Dict[str, Any]] = None
        req = urllib.request.Request(
            f"{target_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
                parsed = json.loads(raw)
        except Exception:
            try:
                from paigen.brain import gemini_provider
                if gemini_provider.is_configured():
                    parsed = gemini_provider.generate_json(prompt, schema, b64_jpeg=frame_b64)
            except Exception:
                parsed = None

        if not isinstance(parsed, dict):
            return {}

        pid = person_id or self.active_person_id
        return self.ingest_visual_details(parsed, person_id=pid)

    def ingest_visual_details(
        self,
        details: Dict[str, Any],
        person_id: Optional[str] = None,
        current_hour: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Ingests structured visual details, compares with previous state to notice subtle
        changes, reinforces recurring traits/habits in SQLite, and nurtures bond score.
        """
        pid = (person_id or self.active_person_id or "").strip().lower()
        hr = current_hour if current_hour is not None else (datetime.now().hour + datetime.now().minute / 60.0)
        bucket = _time_bucket_for_hour(hr)

        expr = str(details.get("expression") or "neutral").strip().lower()
        glasses = bool(details.get("glasses_worn", False))
        headphones = bool(details.get("headphones_worn", False))
        outfit = str(details.get("outfit_note") or "").strip()
        desk_item = str(details.get("held_or_desk_item") or "").strip()
        posture = str(details.get("posture_cue") or "upright").strip().lower()
        lighting = str(details.get("lighting") or "").strip().lower()
        notable = str(details.get("notable_detail") or "").strip()

        changes: List[str] = []
        with self._lock:
            prev = dict(self._last_attr_state)
            if prev:
                if glasses and not prev.get("glasses_worn"):
                    changes.append("put on glasses")
                elif (not glasses) and prev.get("glasses_worn"):
                    changes.append("took off glasses")
                if headphones and not prev.get("headphones_worn"):
                    changes.append("put on headphones")
            elif glasses:
                changes.append("wearing glasses today")
            if desk_item and desk_item.lower() not in ("none", "nothing", "n/a"):
                changes.append(f"has {desk_item} nearby")
            if posture in ("rubbing_eyes", "slouched", "resting_head_on_hand"):
                changes.append(posture.replace("_", " "))
            if outfit and outfit.lower() not in ("none", "unknown", "") and outfit.lower() != str(prev.get("outfit_note", "")).lower():
                changes.append(f"wearing {outfit}")

            self._last_attr_state = {
                "expression": expr,
                "glasses_worn": glasses,
                "headphones_worn": headphones,
                "outfit_note": outfit,
                "held_or_desk_item": desk_item,
                "posture_cue": posture,
                "lighting": lighting,
            }

        for ch in changes:
            self._note_fresh_change(ch)

        if pid:
            if glasses:
                self.db.record_person_detail(pid, "appearance", "wears glasses while at screen", confidence=0.78)
                self.db.record_person_habit(
                    pid,
                    "screen_glasses_habit",
                    "Usually puts on glasses when focusing on screen work.",
                    time_bucket=bucket,
                    observed_hour=hr,
                )
            if headphones:
                self.db.record_person_detail(pid, "appearance", "uses headphones during sessions", confidence=0.78)
                if expr in ("focused", "neutral"):
                    self.db.record_person_habit(
                        pid,
                        "headphones_deep_focus",
                        "Goes into headphone-on deep focus mode.",
                        time_bucket=bucket,
                        observed_hour=hr,
                    )
            if desk_item and desk_item.lower() not in ("none", "nothing", "n/a"):
                self.db.record_person_detail(pid, "object", f"keeps {desk_item.lower()} on desk", confidence=0.72)
                if any(k in desk_item.lower() for k in ("coffee", "tea", "chai", "mug", "cup")):
                    self.db.record_person_habit(
                        pid,
                        "tea_coffee_desk_habit",
                        "Often keeps tea or coffee by the laptop during work.",
                        time_bucket=bucket,
                        observed_hour=hr,
                    )
                elif "water" in desk_item.lower() or "bottle" in desk_item.lower():
                    self.db.record_person_habit(
                        pid,
                        "hydration_bottle_habit",
                        "Keeps a water bottle handy at the desk.",
                        time_bucket=bucket,
                        observed_hour=hr,
                    )
            if posture in ("rubbing_eyes", "slouched", "resting_head_on_hand") or expr in ("tired", "exhausted"):
                self.db.record_person_habit(
                    pid,
                    "pushing_past_fatigue",
                    "Pushes through eye strain or slumped posture before resting.",
                    time_bucket=bucket,
                    observed_hour=hr,
                )
            if lighting == "dark_screen_glow":
                self.db.record_person_detail(pid, "environment", "prefers dim/dark room lighting while working", confidence=0.70)

            # Warm smile / positive shared moments organically grow relational bond
            if expr in ("happy", "smiling"):
                self.db.adjust_bond_score(pid, 0.7)
            else:
                self.db.adjust_bond_score(pid, 0.25)

        out = dict(details)
        out["person_id"] = pid or None
        out["fresh_changes"] = changes
        out["scene_summary"] = self._format_scene_summary(out)
        return out

    @staticmethod
    def _format_scene_summary(details: Dict[str, Any]) -> str:
        parts = []
        if details.get("notable_detail"):
            parts.append(str(details["notable_detail"]).strip())
        if details.get("posture_cue") and details["posture_cue"] not in ("upright", "absent"):
            parts.append(f"posture: {details['posture_cue'].replace('_', ' ')}")
        if details.get("held_or_desk_item") and str(details["held_or_desk_item"]).lower() not in ("none", "nothing"):
            parts.append(f"desk item: {details['held_or_desk_item']}")
        if details.get("lighting"):
            parts.append(f"lighting: {details['lighting'].replace('_', ' ')}")
        return "; ".join(parts)

    def _compose_warm_greeting(self, person_id: str, display_name: str, bond_score: float, hour: float) -> str:
        bucket = _time_bucket_for_hour(hour)
        time_line = {
            "morning": f"Good morning, {display_name}",
            "afternoon": f"Good afternoon, {display_name}",
            "evening": f"Good evening, {display_name}",
            "late_night": f"Still up late, {display_name}?",
        }[bucket]

        details = self.db.get_person_details(person_id, limit=4)
        habits = self.db.get_person_habits(person_id, min_frequency=2, limit=3)

        if bond_score >= 50.0 and details:
            fav = details[0]["detail_text"]
            return f"{time_line} Good to see you back—noticed you're settling in ({fav})."
        if habits:
            return f"{time_line} Always good having you back around here."
        return f"{time_line} Nice to see your face again."

    def evaluate_caring_checkin(self, person_id: str, now_ts: Optional[float] = None) -> str:
        """Emits a sparse, caring check-in when a user sits unbroken for 55+ minutes."""
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            if not self.session_first_seen_ts or (self.last_care_prompt_ts > 0.0 and (now - self.last_care_prompt_ts) < 2700.0):
                return ""
            mins = (now - self.session_first_seen_ts) / 60.0
            if mins < 55.0:
                return ""
            self.last_care_prompt_ts = now
        row = self.db.get_known_face(person_id)
        name = row["display_name"] if row else person_id.title()
        return f"Hey {name}, you've been locked in for about {int(mins)} minutes straight—take a quick water & eye break."

    def get_active_memory_summary(self, person_id: Optional[str] = None) -> Dict[str, Any]:
        """Returns structured identity, small details, habits, and bond context for LLM/fusion."""
        with self._lock:
            pid = (person_id or self.active_person_id or "").strip().lower()
            conf = self.active_confidence
            present_mins = (
                max(0, int((time.time() - self.session_first_seen_ts) / 60))
                if self.session_first_seen_ts > 0 and (time.time() - self.last_face_seen_ts) < 300.0
                else 0
            )
            fresh = list(self._fresh_notices[-4:])

        if not pid:
            faces = self.db.list_known_faces()
            if not faces:
                return {"recognized": False}
            pid = faces[0]["person_id"]
            conf = 0.0

        row = self.db.get_known_face(pid)
        if not row:
            return {"recognized": False}

        details = self.db.get_person_details(pid, limit=6)
        habits = self.db.get_person_habits(pid, min_frequency=1, limit=5)
        bond = float(row.get("bond_score", 15.0))
        return {
            "recognized": True,
            "person_id": pid,
            "display_name": row["display_name"],
            "relation": row.get("relation", "owner"),
            "confidence": round(conf, 3),
            "bond_score": round(bond, 1),
            "familiarity": familiarity_tier(bond),
            "sightings_count": int(row.get("sightings_count", 0)),
            "continuous_present_mins": present_mins,
            "details": [d["detail_text"] for d in details],
            "reinforced_details": [
                f"{d['detail_text']} ({d['occurrences']}x)" for d in details if int(d.get("occurrences", 1)) >= 2
            ],
            "habits": [
                f"{h['description']} (seen {h['frequency']}x, conf {h['confidence']:.0%})" for h in habits
            ],
            "fresh_notices": fresh,
        }

    def format_prompt_context(self, person_id: Optional[str] = None) -> str:
        """Formats a concise human-attuned memory block for CognitiveBrain."""
        mem = self.get_active_memory_summary(person_id=person_id)
        if not mem.get("recognized"):
            return ""
        lines = [
            f"RECOGNIZED COMPANION MEMORY (Camera + Relational Bond):",
            f"- Person: {mem['display_name']} ({mem['relation']}, {mem['familiarity']}, "
            f"Bond {mem['bond_score']:.0f}/100, Seen {mem['sightings_count']}x"
            + (f", CamMatch {mem['confidence']:.0%}" if mem["confidence"] > 0 else "")
            + (f", Present ~{mem['continuous_present_mins']}m" if mem["continuous_present_mins"] > 0 else "")
            + ")",
        ]
        if mem.get("fresh_notices"):
            lines.append("- Just Noticed in This Session: " + "; ".join(mem["fresh_notices"][:3]))
        if mem.get("details"):
            lines.append("- Remembered Small Details: " + "; ".join(mem["details"][:4]))
        if mem.get("habits"):
            lines.append("- Learned Habits & Patterns: " + "; ".join(mem["habits"][:3]))
        lines.append(
            "COMPANION BOND RULE: Reference small noticed details or habits warmly and naturally like a close human "
            "friend ONLY when relevant to the moment—never dump raw stats or sound robotic."
        )
        return "\n".join(lines)

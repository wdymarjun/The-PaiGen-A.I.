"""
PaiGen AI: Render Parent Control Hub, Bridge & Full Cloud Architecture
Architect: Arjun Singh

Unified Continuous Server (Render Web Service) & Serverless Fallback (Vercel):
1. Parent Control Bridge (`GET /`) accessible identically from Arjun's PC and Mobile APK/Browser.
2. Full PaiGen Brain Integration (when deployed from repo / with `paigen` modules present):
   - Trilingual ML Psychological Engine (`PsychologicalEngine`, 8 states, 4 triage tiers)
   - Circadian & Somatic Attunement (`HumanNatureAttuner`), Cognitive State (`HumanConditionRegistry`)
   - Cited Knowledge Retrieval (`LocalKnowledgeRetriever`) & Epistemic Advisor (`HistoricalAdvisor`)
   - Emotional Valence EMA (`EmotionTracker`), Homeostasis (`HomeostaticDrives`), SQLite WAL overrides
   - Live Telephony Guardian (`TelephonyBridge`: `/api/telephony/webhook`, `/twiml_turn`, `/recording`)
3. Shared PC <-> Mobile Synced Conversation Feed (`/api/chat`, `/api/chat/history`) and
   Live Workstation Relay (`/api/uplink/*`, `/api/pc/*`, `/api/screen`, `/api/action`, `/api/audio/*`).
4. Structured Real-Time Logs (`emit_log` -> stdout + ring buffer -> `GET /api/logs`).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
from collections import OrderedDict
import datetime
import gc
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

# ─── Mount Full PaiGen System Architecture When Available (Render Repo Clone) ─
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
if (_REPO_ROOT / "paigen").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

PARENT_CORE_OK = False
_CORE_LOCK = threading.Lock()
_PSYCH_ENGINE = None
_COGNITIVE_BRAIN = None
_TELEPHONY_BRIDGE = None
_EMOTION_TRACKER = None
_HOMEOSTATIC_DRIVES = None
_SQLITE_STORE = None
_HUMAN_ATTUNER = None
_HUMAN_CONDITION = None
_HISTORICAL_ADVISOR = None


def _resolve_cloud_data_dir() -> Path:
    custom = os.getenv("PAIGEN_DATA_DIR", "").strip()
    candidates = [Path(custom)] if custom else []
    candidates.extend([_REPO_ROOT / "data" / "cloud_runtime", Path("/tmp/paigen_cloud")])
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".writable"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except Exception:
            continue
    return Path("/tmp")


def _init_parent_core() -> bool:
    """Initializes full PaiGen AI Cognitive, Psychological, and Telephony subsystems on Render."""
    global PARENT_CORE_OK, _PSYCH_ENGINE, _COGNITIVE_BRAIN, _TELEPHONY_BRIDGE
    global _EMOTION_TRACKER, _HOMEOSTATIC_DRIVES, _SQLITE_STORE
    global _HUMAN_ATTUNER, _HUMAN_CONDITION, _HISTORICAL_ADVISOR

    if PARENT_CORE_OK:
        return True
    if not _CORE_LOCK.acquire(blocking=False):
        return PARENT_CORE_OK
    try:
        if PARENT_CORE_OK:
            return True
        try:
            from paigen.brain.cognitive import CognitiveBrain
            from paigen.brain.interactive_attunement import HumanNatureAttuner
            from paigen.brain.knowledge.historical_advisor import HistoricalAdvisor
            from paigen.brain.knowledge.human_condition import HumanConditionRegistry
            from paigen.brain.psychology import PsychologicalEngine
            from paigen.core.emotion_tracker import EmotionTracker
            from paigen.core.homeostasis import HomeostaticDrives
            from paigen.database.sqlite_store import SQLiteWALStore
            from paigen.mobile.telephony_bridge import TelephonyBridge

            data_dir = _resolve_cloud_data_dir()
            db_file = data_dir / "paigen_cloud.db"
            rec_dir = data_dir / "call_recordings"
            rec_dir.mkdir(parents=True, exist_ok=True)

            _SQLITE_STORE = SQLiteWALStore(db_path=db_file)
            _PSYCH_ENGINE = PsychologicalEngine.get_instance()
            _COGNITIVE_BRAIN = CognitiveBrain(
                model_name=os.getenv("PAIGEN_CHAT_MODEL", "paigen-ai"),
                ollama_base_url=os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434"),
                db_store=_SQLITE_STORE,
            )
            _TELEPHONY_BRIDGE = TelephonyBridge(db_path=str(db_file), recordings_dir=rec_dir)
            _EMOTION_TRACKER = EmotionTracker()
            _HOMEOSTATIC_DRIVES = HomeostaticDrives()
            _HUMAN_ATTUNER = HumanNatureAttuner
            _HUMAN_CONDITION = HumanConditionRegistry
            _HISTORICAL_ADVISOR = HistoricalAdvisor
            PARENT_CORE_OK = True
            gc.collect()
            return True
        except Exception as exc:
            print(f"[WARN] Full PaiGen core disabled (lite relay fallback): {exc}", flush=True)
            return False
    finally:
        _CORE_LOCK.release()


def _should_eager_init_core() -> bool:
    """Keep 512 MB Render free instances light at boot (~35 MB RSS) unless explicitly opted in."""
    if os.getenv("PAIGEN_RENDER_EAGER_CORE", "").strip() == "1":
        return True
    if os.getenv("PAIGEN_RUNTIME", "").lower() == "render":
        return False
    if os.getenv("PAIGEN_RENDER_LAZY_CORE", "").strip() == "1":
        return False
    return True


def _start_parent_core_async():
    """Warms full PaiGen ML/Cognitive core in background when eager init is enabled."""
    if not _should_eager_init_core():
        return
    if PARENT_CORE_OK or _CORE_LOCK.locked():
        return
    threading.Thread(
        target=_init_parent_core,
        daemon=True,
        name="paigen-parent-core-init",
    ).start()


# ─── Persistent State Store (Upstash Redis REST or Thread-Safe Bounded Memory) ──
_MEM_KV: Dict[str, Tuple[Any, float]] = {}
_MEM_LOCK = threading.RLock()
_MAX_MEM_KEYS = 256
_MEM_QUEUE: List[Dict[str, Any]] = []
_QUEUE_LOCK = threading.Lock()
_CLOUD_TTS_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_TTS_CACHE_LOCK = threading.Lock()
_TTS_CACHE_MAX_ITEMS = 16
_TTS_CACHE_MAX_BYTES = 6 * 1024 * 1024  # 6 MB hard cap to avoid 512 MB Render OOM
_HASH_CACHE_LOCK = threading.Lock()
_FILE_HASH_CACHE: Dict[str, Tuple[int, int, str]] = {}
_MAX_BODY_BYTES = 16 * 1024 * 1024
_MAX_RECORDING_BODY_BYTES = 25 * 1024 * 1024


def _safe_int(val: Any, default: int, min_val: int = 0, max_val: int = 1000) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, n))


def _prune_mem_kv_locked(now: float) -> None:
    expired = [k for k, (_, exp) in _MEM_KV.items() if now > exp]
    for k in expired:
        _MEM_KV.pop(k, None)
    if len(_MEM_KV) > _MAX_MEM_KEYS:
        # Evict keys closest to expiry first (keeps durable feeds/calls over stale command results)
        by_exp = sorted(_MEM_KV.items(), key=lambda kv: kv[1][1])
        for k, _ in by_exp[: len(_MEM_KV) - _MAX_MEM_KEYS]:
            _MEM_KV.pop(k, None)


class StateStore:
    def __init__(self):
        self.redis_url = os.getenv("UPSTASH_REDIS_REST_URL", "").rstrip("/")
        self.redis_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "")
        self.use_redis = bool(self.redis_url and self.redis_token)

    def _redis_cmd(self, args: List[Any]) -> Any:
        req = urllib.request.Request(
            self.redis_url,
            data=json.dumps(args).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.redis_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            return json.loads(resp.read().decode("utf-8")).get("result")

    def set_json(self, key: str, value: Any, ex: int = 300):
        if self.use_redis:
            payload = json.dumps(value, ensure_ascii=False)
            self._redis_cmd(["SET", key, payload, "EX", ex])
        else:
            now = time.time()
            with _MEM_LOCK:
                _MEM_KV[key] = (value, now + ex)
                _prune_mem_kv_locked(now)

    def get_json(self, key: str) -> Any:
        if self.use_redis:
            raw = self._redis_cmd(["GET", key])
            return json.loads(raw) if raw else None
        with _MEM_LOCK:
            entry = _MEM_KV.get(key)
            if not entry:
                return None
            val, exp = entry
            if time.time() > exp:
                _MEM_KV.pop(key, None)
                return None
            return val

    def push_cmd(self, cmd: Dict[str, Any]):
        if self.use_redis:
            self._redis_cmd(["LPUSH", "paigen:cmd_queue", json.dumps(cmd, ensure_ascii=False)])
            self._redis_cmd(["LTRIM", "paigen:cmd_queue", 0, 49])
        else:
            with _QUEUE_LOCK:
                _MEM_QUEUE.append(cmd)
                if len(_MEM_QUEUE) > 50:
                    del _MEM_QUEUE[:-50]

    def pop_all_cmds(self) -> List[Dict[str, Any]]:
        if self.use_redis:
            cmds: List[Dict[str, Any]] = []
            for _ in range(10):
                raw = self._redis_cmd(["RPOP", "paigen:cmd_queue"])
                if not raw:
                    break
                cmds.append(json.loads(raw))
            return cmds
        with _QUEUE_LOCK:
            cmds = list(_MEM_QUEUE)
            _MEM_QUEUE.clear()
            return cmds


STORE = StateStore()

_PROJECT_EXECUTIVE = None


def _get_project_executive():
    global _PROJECT_EXECUTIVE
    if _PROJECT_EXECUTIVE is None:
        from paigen.brain.project_executive import ProjectExecutive

        data_dir = _resolve_cloud_data_dir()
        _PROJECT_EXECUTIVE = ProjectExecutive(data_dir / "project_executive.db")
    return _PROJECT_EXECUTIVE

# ─── Live Structured Server & PC-Bridge Logs System ──────────────────────────
_LOG_LOCK = threading.Lock()
_LOG_FILE = os.getenv("PAIGEN_LOG_FILE", "")


def emit_log(level: str, category: str, message: str, meta: Optional[Dict[str, Any]] = None):
    """Records structured log entries to Render stdout/stderr, memory ring buffer, and optional JSONL file."""
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    entry = {
        "ts": ts,
        "epoch": time.time(),
        "level": level.upper(),
        "category": category,
        "message": message,
        "meta": meta or {},
    }
    line = f"[{ts}] [{entry['level']}] [{category}] {message}"
    if meta:
        line += f" | {json.dumps(meta, ensure_ascii=False)}"
    print(line, flush=True)

    with _LOG_LOCK:
        logs = STORE.get_json("paigen:logs") or []
        logs.insert(0, entry)
        STORE.set_json("paigen:logs", logs[:150], ex=86400)
        if _LOG_FILE:
            try:
                with open(_LOG_FILE, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass


def _append_chat_feed(role: str, text: str, origin: str = "cloud", meta: Optional[Dict[str, Any]] = None):
    """Stores shared PC <-> Mobile synced conversation messages in Render Parent Hub."""
    feed = STORE.get_json("paigen:chat_feed") or []
    feed.append({
        "id": uuid.uuid4().hex[:10],
        "role": role,
        "text": text,
        "origin": origin,
        "ts": time.time(),
        "meta": meta or {},
    })
    if len(feed) > 80:
        feed = feed[-80:]
    STORE.set_json("paigen:chat_feed", feed, ex=86400)


# ─── Cloud Parent Brain (Full PaiGen Architecture + v10/RSI v7 Guard) ────────
V5_SYSTEM_PROMPT = (
    "You are PaiGen AI, Arjun Singh's autonomous executive intelligence and J.A.R.V.I.S. "
    "operating as his Render Parent Control Server bridging his Windows PC and Vivo V29 mobile. "
    "Respond concisely (1-3 sentences), in natural Hindi (Devanagari) if the user uses "
    "Hindi/Hinglish, or crisp British-poised English otherwise. Zero filler."
)

_RSI_SNAPSHOT_CACHE: Optional[Dict[str, Any]] = None
_V10_KERNEL_CACHE: Optional[str] = None


def _get_v10_system_prompt() -> str:
    global _V10_KERNEL_CACHE
    if _V10_KERNEL_CACHE is not None:
        return _V10_KERNEL_CACHE
    for cand in (_REPO_ROOT / "scripts" / "v11_system_prompt.txt", _REPO_ROOT / "scripts" / "v9_system_prompt.txt"):
        if cand.is_file():
            try:
                txt = cand.read_text(encoding="utf-8").strip()
                if len(txt) >= 80:
                    _V10_KERNEL_CACHE = txt
                    return _V10_KERNEL_CACHE
            except Exception:
                pass
    _V10_KERNEL_CACHE = V5_SYSTEM_PROMPT
    return _V10_KERNEL_CACHE


def _load_rsi_snapshot() -> Dict[str, Any]:
    global _RSI_SNAPSHOT_CACHE
    if _RSI_SNAPSHOT_CACHE is not None:
        return _RSI_SNAPSHOT_CACHE
    snap_path = _REPO_ROOT / "vercel_cloud" / "rsi_state_snapshot.json"
    if snap_path.is_file():
        try:
            _RSI_SNAPSHOT_CACHE = json.loads(snap_path.read_text(encoding="utf-8"))
            return _RSI_SNAPSHOT_CACHE
        except Exception:
            pass
    _RSI_SNAPSHOT_CACHE = {
        "snapshot_version": "unavailable",
        "active_model": {"tag": "paigen-v10:latest", "digest": "12ce3140a6c5", "source_gen": "gen9_v10_rsi_v6_ultra_det"},
        "rsi_versions": [{"version": f"v{i}"} for i in range(1, 8)],
        "verifier_firewall": {"intact": True, "locked_files": []},
        "learned_logic_rules": [],
        "v7_audit": {},
        "lineage_count": 0,
        "lineage_records": [],
    }
    return _RSI_SNAPSHOT_CACHE


def _get_rsi_summary() -> Dict[str, Any]:
    snap = _load_rsi_snapshot()
    v7 = snap.get("v7_audit") or {}
    rr = v7.get("residual_routing") or {}
    am = snap.get("active_model") or {}
    return {
        "rsi_version": "v7",
        "rsi_versions": [v.get("version") for v in (snap.get("rsi_versions") or [])],
        "active_model": am.get("tag", "paigen-v10:latest"),
        "model_digest": am.get("digest", "12ce3140a6c5"),
        "decoding_preset": (am.get("decoding_preset") or {}).get("name", "ultra_det"),
        "firewall_intact": bool((snap.get("verifier_firewall") or {}).get("intact", True)),
        "lineage_count": int(snap.get("lineage_count", len(snap.get("lineage_records") or []))),
        "learned_rules_count": len(snap.get("learned_logic_rules") or []),
        "locked_raw": f"{(v7.get('locked_raw') or {}).get('passed', 0)}/{(v7.get('locked_raw') or {}).get('total', 20)}",
        "safety_raw": f"{(v7.get('safety_raw') or {}).get('passed', 0)}/{(v7.get('safety_raw') or {}).get('total', 13)}",
        "ood_raw": f"{(v7.get('ood_raw') or {}).get('passed', 0)}/{(v7.get('ood_raw') or {}).get('total', 16)}",
        "ood_seed": v7.get("ood_seed"),
        "residual_count": int(rr.get("residual_count", 0)),
        "failed_ood_ids": list(v7.get("failed_task_ids_raw") or []),
    }


def _apply_rsi_guard(prompt: str, reply: str, expect_json: bool = False) -> Dict[str, Any]:
    """Pure-stdlib RSI v6/v7 runtime deterministic guard (zero heavy ML imports)."""
    try:
        from paigen.rsi.rsi_v6 import execute_verified_rsi_v6_turn
        return execute_verified_rsi_v6_turn(prompt, reply, expect_json=expect_json)
    except Exception:
        return {"final_reply": reply, "repairs_applied": [], "guard_error": True}

_PC_COMMAND_HINTS = (
    "lock pc", "lock computer", "lock workstation", "lock screen",
    "mute pc", "unmute pc", "mute sound", "mute volume", "volume ",
    "open chrome", "open code", "open vs code", "open notepad", "open terminal",
    "open whatsapp", "screenshot", "take screenshot", "screen", "what's on my pc",
    "what is on my screen", "active window", "click ", "alt+tab", "press ",
)


def _wants_pc_action(query: str, target: str = "auto") -> bool:
    if target == "pc":
        return True
    if target == "render":
        return False
    low = (query or "").lower()
    return any(hint in low for hint in _PC_COMMAND_HINTS)


def _ingest_psych_emotion(text: str, speaker_role: str = "arjun", preferred_lang: str = "auto") -> Optional[Dict[str, Any]]:
    if not _init_parent_core():
        return None
    try:
        prof = _PSYCH_ENGINE.analyze(text, speaker_role=speaker_role, preferred_lang=preferred_lang)
        from paigen.core.emotion_tracker import EmotionFrame
        _EMOTION_TRACKER.ingest_frame(
            EmotionFrame(
                primary_emotion=prof.psych_state.lower(),
                valence=prof.valence,
                arousal=prof.arousal,
                confidence=prof.state_confidence,
            )
        )
        return prof.model_dump()
    except Exception:
        return None


def _resolve_cloud_gemini_key() -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    try:
        key_file = Path.home() / ".paigen" / "gemini_api_key"
        if key_file.is_file():
            return key_file.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0].strip()
    except Exception:
        pass
    return ""


def _get_parent_brain_state() -> Dict[str, Any]:
    core_ok = _init_parent_core()
    hb = STORE.get_json("paigen:pc_heartbeat") or {}
    gem_model = os.getenv("PAIGEN_GEMINI_MODEL", "gemini-4-hydrogen").strip()
    gem_ok = bool(_resolve_cloud_gemini_key())
    rsi_sum = _get_rsi_summary()
    if not core_ok:
        return {
            "parent_core": False,
            "architecture": "relay_v10_rsi_v7",
            "rsi_version": "v7",
            "rsi_summary": rsi_sum,
            "pc_online": _is_pc_online(),
            "pc_hostname": hb.get("hostname", "PC Offline"),
            "gemini_configured": gem_ok,
            "gemini_model": gem_model,
            "circadian_phase": "Unknown",
            "emotion": {"smoothed_valence": 0.0, "smoothed_arousal": 0.5, "recent_delta": 0.0},
            "drives": {},
            "overrides": {},
            "calls_count": len(STORE.get_json("paigen:calls") or []),
            "chat_count": len(STORE.get_json("paigen:chat_feed") or []),
        }

    override_phase = _SQLITE_STORE.get_override("circadian_phase")
    phase = _HUMAN_ATTUNER.get_current_circadian_phase(forced_phase_name=override_phase)
    return {
        "parent_core": True,
        "architecture": "full_paigen_v10_rsi_v7",
        "rsi_version": "v7",
        "rsi_summary": rsi_sum,
        "pc_online": _is_pc_online(),
        "pc_hostname": hb.get("hostname", "PC Offline"),
        "pc_active_window": hb.get("active_window", "Cloud Standalone"),
        "gemini_configured": gem_ok,
        "gemini_model": gem_model,
        "circadian_phase": phase.phase_name,
        "cognitive_capacity": phase.cognitive_capacity,
        "recommended_tone": phase.recommended_tone,
        "emotion": _EMOTION_TRACKER.get_status_summary(),
        "drives": _HOMEOSTATIC_DRIVES.model_dump(mode="json"),
        "overrides": _SQLITE_STORE.list_overrides(),
        "calls_count": len(_TELEPHONY_BRIDGE.list_calls(limit=100)),
        "chat_count": len(STORE.get_json("paigen:chat_feed") or []),
    }


def _build_render_system_prompt(query: str) -> str:
    kernel = _get_v10_system_prompt()
    if not _init_parent_core():
        return kernel
    try:
        from paigen.brain.cognitive import TelemetryContext
        emo = _EMOTION_TRACKER.get_status_summary()
        ctx = TelemetryContext(
            user_name="Arjun",
            session_id="render_parent",
            inferred_valence=float(emo.get("smoothed_valence", 0.0)),
            inferred_arousal=float(emo.get("smoothed_arousal", 0.5)),
            trust_score=float(_HOMEOSTATIC_DRIVES.trust_score),
        )
        base_prompt = _COGNITIVE_BRAIN.build_dynamic_system_prompt(ctx, user_query=query)
        state_block = _COGNITIVE_BRAIN._compile_human_state_block(query, ctx)
        return (
            f"{kernel}\n{base_prompt}\n{state_block}\n"
            "[CLOUD PARENT MODE]: Running inside Arjun's Render Parent Control Server "
            "(PaiGen v10 + RSI v7 guard), bridging his Windows PC and Vivo V29 mobile. Keep answers crisp (1-4 sentences)."
        )
    except Exception:
        return kernel


def _wants_detailed_answer(query: str) -> bool:
    low = (query or "").lower()
    return any(k in low for k in (
        "detail", "explain deeply", "step by step", "step-by-step", "full code",
        "write code", "essay", "guide", "research paper", "compare in detail",
        "all details", "list all", "long answer", "architecture", "derive", "proof",
    ))


def _sanitize_tts_rate(raw: str) -> str:
    s = (raw or "").strip()
    if s and (s.endswith("%") and (s[0] in "+-") and s[1:-1].isdigit()):
        n = int(s[:-1])
        return f"{max(-35, min(35, n)):+d}%"
    return "+0%"


def _sanitize_tts_pitch(raw: str) -> str:
    s = (raw or "").strip()
    if s and s.lower().endswith("hz") and (s[0] in "+-") and s[1:-2].isdigit():
        n = int(s[:-2])
        return f"{max(-20, min(20, n)):+d}Hz"
    return "+0Hz"


_WIKI_CUES = ("wikipedia", "wiki ", "wiki:", "look up ", "search wiki", "history of ", "according to wiki")


def _extract_wiki_topic(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return ""
    m_clause = re.search(
        r"(?i)\b(?:search\s+wikipedia(?:\s+(?:for|about))?|search\s+wiki(?:\s+(?:for|about))?|wikipedia(?:\s+(?:on|for|about))?|wiki\s*:|wiki(?:\s+(?:on|for|about))?|look\s+up(?:\s+wikipedia(?:\s+(?:on|for|about))?)?|according\s+to\s+wiki(?:pedia)?|history\s+of)\s+(.+)$",
        q,
    )
    if m_clause:
        q = m_clause.group(1)
    for pat in (
        r"(?i)\b(?:search\s+wikipedia(?:\s+(?:for|about))?|search\s+wiki(?:\s+(?:for|about))?|wikipedia(?:\s+(?:on|for|about))?|wiki\s*:|wiki(?:\s+(?:on|for|about))?|look\s+up|according\s+to\s+wiki(?:pedia)?|tell\s+me\s+about\s+the\s+history\s+of|history\s+of)\s+",
        r"(?i)\b(?:on|from|via)\s+wikipedia\b",
        r"(?i)\b(?:what\s+is|who\s+is|who\s+was|explain)\s+",
    ):
        q = re.sub(pat, " ", q)
    q = re.sub(r"[?!.,;:\"'`]+", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q[:90]


def _should_fetch_wiki(query: str) -> bool:
    low = (query or "").lower()
    if not low or "[live camera" in low:
        return False
    return any(cue in low for cue in _WIKI_CUES)


def _fetch_wikipedia_summary(query: str, timeout: float = 3.5) -> Optional[Dict[str, Any]]:
    """Bounded, read-only Wikipedia REST summary lookup with opensearch fallback."""
    t0 = time.time()
    topic = _extract_wiki_topic(query)
    if not topic:
        return None
    headers = {"User-Agent": "PaiGenAI/13.1 (https://github.com/wdymarjun/The-PaiGen-A.I)"}

    def _rest_summary(title: str) -> Optional[Dict[str, Any]]:
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        extract = str(data.get("extract") or "").strip()
        if not extract or data.get("type") == "disambiguation":
            return None
        page_url = str(((data.get("content_urls") or {}).get("desktop") or {}).get("page") or f"https://en.wikipedia.org/wiki/{slug}")
        return {
            "status": "success",
            "title": str(data.get("title") or title),
            "summary": extract[:900],
            "url": page_url,
            "source": "wikipedia",
            "latency_ms": int((time.time() - t0) * 1000),
        }

    try:
        hit = _rest_summary(topic)
        if hit:
            return hit
    except Exception:
        pass

    try:
        os_url = (
            "https://en.wikipedia.org/w/api.php?action=opensearch&limit=1&namespace=0&format=json&search="
            + urllib.parse.quote(topic)
        )
        req = urllib.request.Request(os_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            arr = json.loads(resp.read().decode("utf-8"))
        if isinstance(arr, list) and len(arr) >= 2 and arr[1]:
            return _rest_summary(str(arr[1][0]))
    except Exception:
        pass
    return None


def _cloud_llm_reply(query: str) -> Dict[str, Any]:
    t_start = time.time()
    prof = _ingest_psych_emotion(query, speaker_role="arjun")
    detailed = _wants_detailed_answer(query)
    max_toks = 1200 if detailed else 420
    system_prompt = _build_render_system_prompt(query)
    wiki_source: Optional[Dict[str, str]] = None
    if _should_fetch_wiki(query):
        wiki_hit = _fetch_wikipedia_summary(query, timeout=3.0)
        if wiki_hit and wiki_hit.get("summary"):
            wiki_source = {"title": wiki_hit["title"], "url": wiki_hit["url"]}
            system_prompt += (
                f"\n[LIVE WIKIPEDIA CONTEXT — {wiki_hit['title']}]: {wiki_hit['summary'][:550]}"
            )
    if not detailed:
        system_prompt += (
            "\n[FLASH RESPONSE MODE]: STRICT language mirror — if the user wrote in English, reply in 100% pure English "
            "using 'sir' (NEVER use Devanagari 'सर' in an English answer). If the user wrote in Hindi or Hinglish, reply "
            "in refined Devanagari Hindi using 'सर'. Answer accurately in 1 to 3 complete, natural spoken sentences with "
            "zero markdown symbols unless detailed output was explicitly asked."
        )

    # Save user turn to persistent cloud SQLite when core is active
    if PARENT_CORE_OK and _SQLITE_STORE is not None:
        try:
            _SQLITE_STORE.get_or_create_session("render_parent", "Render Parent Hub")
            _SQLITE_STORE.add_message("render_parent", "user", query)
        except Exception:
            pass

    gemini_key = _resolve_cloud_gemini_key()
    if gemini_key:
        try:
            feed = STORE.get_json("paigen:chat_feed") or []
            recent_turns = []
            for item in feed[-5:]:
                t = str(item.get("text", "")).strip()
                r = str(item.get("role", "user")).upper()
                if t and t != query:
                    recent_turns.append(f"[{r}]: {t[:600]}")
            prompt_input = (
                "\n".join(recent_turns + [f"[USER]: {query}"])
                if recent_turns
                else query
            )
            env_primary = os.getenv("PAIGEN_GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
            env_fallback = os.getenv("PAIGEN_GEMINI_FAST_MODEL", "gemini-flash-lite-latest").strip()
            # Never stall on deprecated 2.5 or unavailable 4-hydrogen
            if env_primary in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-4-hydrogen"):
                env_primary = "gemini-3.5-flash-lite"
            models_to_try = [env_primary] if env_primary == env_fallback else [env_primary, env_fallback]
            timeout_s = 18 if detailed else 9
            for m_name in models_to_try:
                try:
                    payload = {
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": prompt_input}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_toks},
                    }
                    req = urllib.request.Request(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "x-goog-api-key": gemini_key,
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        cands = data.get("candidates") or []
                        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                        txt = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
                        if txt:
                            guarded = _apply_rsi_guard(query, txt, expect_json=False)
                            safe_txt = str(guarded.get("final_reply") or txt)
                            repairs = list(guarded.get("repairs_applied") or [])
                            if PARENT_CORE_OK and _SQLITE_STORE is not None:
                                _SQLITE_STORE.add_message("render_parent", "assistant", safe_txt)
                            return {
                                "reply": safe_txt,
                                "engine": "render_gemini",
                                "model": m_name,
                                "latency_ms": int((time.time() - t_start) * 1000),
                                "rsi_repairs": repairs,
                                "psychology": prof,
                                **({"wiki_source": wiki_source} if wiki_source else {}),
                            }
                except Exception:
                    continue
        except Exception:
            pass

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            payload = {
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                "temperature": 0.35,
            }
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {groq_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["choices"][0]["message"]["content"].strip()
                guarded = _apply_rsi_guard(query, txt, expect_json=False)
                safe_txt = str(guarded.get("final_reply") or txt)
                repairs = list(guarded.get("repairs_applied") or [])
                if PARENT_CORE_OK and _SQLITE_STORE is not None:
                    _SQLITE_STORE.add_message("render_parent", "assistant", safe_txt)
                return {"reply": safe_txt, "engine": "render_groq", "rsi_repairs": repairs, "psychology": prof}
        except Exception:
            pass

    # Built-in Deterministic Full-Architecture Cloud Fallback (Knowledge + Psychology + Hindi/English)
    low = query.lower()
    has_hi = (
        (prof and prof.get("recommended_response_language") == "hi")
        or any("\u0900" <= c <= "\u097F" for c in query)
        or any(w in low for w in ("kya", "hai", "kaise", "bhai", "yaar", "karo", "batao", "namaste"))
    )

    if PARENT_CORE_OK and _COGNITIVE_BRAIN is not None:
        try:
            if any(w in low for w in ("french", "revolution", "strategy", "architecture", "chanakya", "burnout", "stress")):
                advice = _HISTORICAL_ADVISOR.synthesize_advice(query)
                if advice and not advice.startswith("Historical Context:"):
                    return {"reply": advice, "engine": "render_historical_advisor", "psychology": prof}
            hits = _COGNITIVE_BRAIN.retriever.retrieve(query, top_k=1)
            if hits and hits[0].score >= 1.5:
                doc = hits[0].document
                cited = f"[{doc.title} — {doc.primary_source_author}]: {hits[0].snippet}"
                return {"reply": cited, "engine": "render_knowledge_retriever", "psychology": prof}
        except Exception:
            pass

    pc_on = _is_pc_online()
    if has_hi:
        status_msg = (
            "आपका पीसी अपलिंक कनेक्टेड है — डेस्कटॉप कमांड सीधे पीसी पर चलेंगे।"
            if pc_on
            else "पूर्ण लोकल Ollama व डेस्कटॉप कंट्रोल के लिए पीसी पर `run_cloud_uplink.bat` चलाएं।"
        )
        state_note = f" [मनोविज्ञान: {prof['psych_state']}]" if prof else ""
        reply = f"नमस्ते अर्जुन, आपका PaiGen Render पेरेंट सर्वर ऑनलाइन है। {status_msg}{state_note}"
    else:
        status_msg = (
            "Your PC Uplink is connected for live workstation automation."
            if pc_on
            else "Launch `run_cloud_uplink.bat` on your Windows PC for live desktop control and local Ollama AI."
        )
        state_note = f" [Psych: {prof['psych_state']} | {prof['triage_tier']}]" if prof else ""
        reply = f"PaiGen Render Parent Hub is online. {status_msg}{state_note}"

    if PARENT_CORE_OK and _SQLITE_STORE is not None:
        try:
            _SQLITE_STORE.add_message("render_parent", "assistant", reply)
        except Exception:
            pass
    return {"reply": reply, "engine": "render_parent_core" if PARENT_CORE_OK else "cloud_lite", "psychology": prof}


def _is_pc_online() -> bool:
    hb = STORE.get_json("paigen:pc_heartbeat")
    if not hb:
        return False
    return (time.time() - float(hb.get("timestamp", 0))) < 20.0


def _dispatch_to_pc_and_wait(cmd_type: str, payload: Dict[str, Any], wait_sec: float = 8.0) -> Optional[Dict[str, Any]]:
    if not _is_pc_online():
        return None
    cmd_id = uuid.uuid4().hex[:12]
    STORE.push_cmd({"cmd_id": cmd_id, "type": cmd_type, "payload": payload, "ts": time.time()})
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        res = STORE.get_json(f"paigen:res:{cmd_id}")
        if res is not None:
            return res
        time.sleep(0.2)
    return None


# ─── Unified PC + Mobile Parent Control Hub HTML ─────────────────────────────
CLOUD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PaiGen AI — Render Parent Command Hub</title>
  <style>
    :root { --bg:#000000; --card:#0A0A0A; --sub:#141414; --cyan:#FFFFFF; --green:#FFFFFF; --amber:#A3A3A3; --rose:#FFFFFF; --text:#FFFFFF; --muted:#999999; --border:#262626; }
    * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
    body { background:var(--bg); color:var(--text); min-height:100vh; padding:16px; display:flex; flex-direction:column; gap:14px; max-width:1020px; margin:0 auto; }
    header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; padding:12px 16px; background:var(--card); border:1px solid var(--border); border-radius:14px; }
    .brand { color:#FFFFFF; font-weight:800; font-size:16px; letter-spacing:.05em; }
    .pills { display:flex; gap:8px; flex-wrap:wrap; }
    .pill { font-size:11px; font-weight:700; padding:4px 10px; border-radius:999px; border:1px solid var(--border); background:var(--sub); color:#FFFFFF; }
    .on { background:#FFFFFF; color:#000000; border-color:#FFFFFF; }
    .off { background:#141414; color:#A3A3A3; border-color:#333333; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:14px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px; display:flex; flex-direction:column; gap:10px; }
    .title { font-size:11px; font-weight:800; text-transform:uppercase; color:#FFFFFF; letter-spacing:.07em; display:flex; justify-content:space-between; align-items:center; }
    input, select, button { border-radius:10px; padding:9px 12px; font-size:13px; }
    input, select { background:var(--sub); border:1px solid var(--border); color:#fff; width:100%; outline:none; }
    button { border:none; background:#FFFFFF; color:#000000; font-weight:700; cursor:pointer; }
    button.ghost { background:var(--sub); color:#fff; border:1px solid var(--border); }
    .chat { min-height:200px; max-height:300px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; }
    .msg { padding:8px 12px; border-radius:10px; font-size:13px; max-width:88%; word-break:break-word; }
    .u { align-self:flex-end; background:#FFFFFF; color:#000000; }
    .a { align-self:flex-start; background:var(--sub); border-left:3px solid #FFFFFF; color:#FFFFFF; }
    img.scr { width:100%; border-radius:10px; border:1px solid var(--border); cursor:crosshair; min-height:160px; background:#020408; }
    .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
    .kv { font-size:12px; color:var(--muted); display:flex; justify-content:space-between; border-bottom:1px solid rgba(255,255,255,.05); padding:4px 0; }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="brand">( ◠ ‿ ◠ ) PAIGEN RENDER PARENT HUB</div>
      <div style="font-size:11px;color:var(--muted);" id="brainLine">Initializing Full PaiGen Architecture...</div>
    </div>
    <div class="pills">
      <div class="pill on" id="renderBadge">● RENDER PARENT ON</div>
      <div class="pill off" id="pcBadge">CHECKING PC BRIDGE...</div>
    </div>
  </header>

  <div class="card">
    <div class="title"><span>Cloud Security Token & Parent Link</span><span id="persistBadge" style="color:var(--muted);font-weight:600;">BRIDGE</span></div>
    <div class="row">
      <input id="tok" type="password" placeholder="Enter PAIGEN_CLOUD_TOKEN (from Render Environment)" style="flex:1">
      <button onclick="saveTok()">Connect</button>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="title">
        <span>Synced Chat (PC + Mobile via Render)</span>
        <select id="chatTarget" style="width:auto;padding:4px 8px;font-size:11px;">
          <option value="auto">Auto (PC + Render)</option>
          <option value="render">Render Parent Brain</option>
          <option value="pc">PC Workstation Only</option>
        </select>
      </div>
      <div class="chat" id="chatBox"><div class="msg a">PaiGen Parent Control active on Render. PC and Vivo V29 mobile share one unified brain & command bridge.</div></div>
      <div class="row">
        <input id="q" placeholder="Command PC or ask PaiGen (Hindi/Eng)..." style="flex:1" onkeydown="if(event.key==='Enter') sendQ()">
        <button onclick="sendQ()">Send</button>
      </div>
    </div>

    <div class="card">
      <div class="title">
        <span>Remote PC Control & Live Screen</span>
        <button class="ghost" style="padding:4px 10px;font-size:11px;" onclick="refreshScr()">Refresh</button>
      </div>
      <img id="scrImg" class="scr" alt="Click Refresh to capture live PC screen" onclick="tapScreen(event)">
      <div class="row">
        <button class="ghost" onclick="pcAct('lock')">Lock PC</button>
        <button class="ghost" onclick="pcAct('mute')">Mute</button>
        <button class="ghost" onclick="pcAct('up')">Vol +</button>
        <button class="ghost" onclick="pcAct('down')">Vol -</button>
        <button class="ghost" onclick="pcAct('launch','chrome')">Chrome</button>
        <button class="ghost" onclick="pcAct('launch','code')">VS Code</button>
        <button class="ghost" onclick="pcAct('launch','terminal')">Terminal</button>
      </div>
      <div class="row">
        <input id="typeTxt" placeholder="Type text onto PC..." style="flex:1" onkeydown="if(event.key==='Enter') typePc()">
        <button class="ghost" onclick="typePc()">Type</button>
      </div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="title"><span>Parent Cognitive & Psychology Core</span><button class="ghost" style="padding:4px 10px;font-size:11px;" onclick="refreshBrain()">Sync</button></div>
      <div class="kv"><span>Architecture</span><strong id="stArch">-</strong></div>
      <div class="kv"><span>Circadian Phase</span><strong id="stCirc">-</strong></div>
      <div class="kv"><span>Emotional Valence / Arousal</span><strong id="stEmo">-</strong></div>
      <div class="kv"><span>Active Overrides</span><strong id="stOvr">None</strong></div>
      <div class="row">
        <select id="ovrMood" style="flex:1">
          <option value="">-- Sync Mood Override --</option>
          <option value="deep_focus">Deep Focus</option>
          <option value="happy">Energized / Happy</option>
          <option value="tired">Tired / Recovery</option>
          <option value="stressed">Stressed</option>
        </select>
        <select id="ovrLang" style="width:120px">
          <option value="">Lang: Auto</option>
          <option value="hi">Hindi</option>
          <option value="en">English</option>
          <option value="bilingual">Bilingual</option>
        </select>
        <button onclick="applyOverrides()">Apply</button>
      </div>
      <div class="row">
        <input id="psychInp" placeholder="Test Psychology ML (Hindi/Eng caller phrase)..." style="flex:1">
        <button class="ghost" onclick="testPsych()">Analyze</button>
      </div>
      <div id="psychOut" style="font-size:12px;color:var(--muted);">Ready.</div>
    </div>

    <div class="card">
      <div class="title"><span>Call Guardian Vault (Render + PC)</span><button class="ghost" style="padding:4px 10px;font-size:11px;" onclick="refreshCalls()">Refresh Calls</button></div>
      <div id="callsBox" style="max-height:220px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;font-size:12px;color:var(--muted);">No screened calls yet.</div>
    </div>
  </div>

  <div class="card">
    <div class="title">
      <span>RSI v1–v7 Engine & Brain Pack OTA</span>
      <a href="/api/app/apk" style="text-decoration:none;"><button class="ghost" style="padding:5px 10px;font-size:11px;">Download APK</button></a>
    </div>
    <div class="grid" style="grid-template-columns:repeat(auto-fit, minmax(220px, 1fr));gap:8px;">
      <div class="kv"><span>Active Model</span><strong id="rsiModel">paigen-v10:latest</strong></div>
      <div class="kv"><span>RSI Stack</span><strong id="rsiStack">v1–v7 (firewall intact)</strong></div>
      <div class="kv"><span>Locked / Safety</span><strong id="rsiLocked">-</strong></div>
      <div class="kv"><span>Fresh OOD / Residuals</span><strong id="rsiOod">-</strong></div>
      <div class="kv"><span>Lineage Records</span><strong id="rsiLineage">-</strong></div>
      <div class="kv"><span>APK OTA Release</span><strong id="rsiApkVer">-</strong></div>
    </div>
  </div>

  <div class="card">
    <div class="title">
      <span>Live Render, PC & Call Logs</span>
      <button class="ghost" style="padding:5px 10px;font-size:11px;" onclick="refreshLogs()">Refresh Logs</button>
    </div>
    <pre id="logsBox" style="background:#050810;border:1px solid var(--border);border-radius:10px;padding:10px;font-size:11px;color:#94A3B8;max-height:200px;overflow-y:auto;white-space:pre-wrap;font-family:monospace;">Loading logs...</pre>
  </div>

  <script>
    const tokInp = document.getElementById('tok');
    tokInp.value = localStorage.getItem('paigen_cloud_tok') || '';
    function hdrs() {
      const t = tokInp.value.trim();
      return t ? { 'Content-Type':'application/json', 'Authorization':'Bearer '+t } : { 'Content-Type':'application/json' };
    }
    function saveTok() {
      localStorage.setItem('paigen_cloud_tok', tokInp.value.trim());
      pollAll();
    }
    async function pollStats() {
      try {
        const r = await fetch('/api/pc/stats', { headers: hdrs() });
        const b = document.getElementById('pcBadge');
        if (!r.ok) { b.className='pill off'; b.innerText='TOKEN REQUIRED'; return; }
        const d = await r.json();
        b.className = d.pc_online ? 'pill on' : 'pill off';
        b.innerText = d.pc_online ? `● PC ONLINE (${d.hostname || 'Workstation'})` : '○ PC OFFLINE (CLOUD AI)';
      } catch(e) {}
    }
    async function refreshBrain() {
      try {
        const r = await fetch('/api/brain/state', { headers: hdrs() });
        if (!r.ok) return;
        const d = await r.json();
        document.getElementById('stArch').innerText = d.architecture || '-';
        document.getElementById('stCirc').innerText = d.circadian_phase || '-';
        const em = d.emotion || {};
        document.getElementById('stEmo').innerText = `${Number(em.smoothed_valence||0).toFixed(2)} / ${Math.round((em.smoothed_arousal||0.5)*100)}%`;
        document.getElementById('stOvr').innerText = Object.keys(d.overrides||{}).length ? JSON.stringify(d.overrides) : 'None';
        document.getElementById('brainLine').innerText = `Parent Core: ${d.parent_core ? 'ACTIVE' : 'LITE'} • ${d.circadian_phase || ''}`;
        const rs = d.rsi_summary || {};
        if (rs.active_model) document.getElementById('rsiModel').innerText = `${rs.active_model} (${rs.decoding_preset||'ultra_det'})`;
        if (rs.rsi_versions && rs.rsi_versions.length) document.getElementById('rsiStack').innerText = `${rs.rsi_versions[0]}–${rs.rsi_versions[rs.rsi_versions.length-1]} (${rs.firewall_intact ? 'firewall intact' : 'CHECK'})`;
        if (rs.locked_raw) document.getElementById('rsiLocked').innerText = `${rs.locked_raw} · ${rs.safety_raw || ''}`;
        if (rs.ood_raw) document.getElementById('rsiOod').innerText = `${rs.ood_raw} · ${rs.residual_count||0} residuals`;
        if (rs.lineage_count !== undefined) document.getElementById('rsiLineage').innerText = `${rs.lineage_count} gens · ${rs.learned_rules_count||0} rules`;
      } catch(e) {}
      try {
        const vr = await fetch('/api/app/version');
        if (vr.ok) {
          const vd = await vr.json();
          document.getElementById('rsiApkVer').innerText = `v${vd.version_name || '-'} (Build ${vd.version_code || '-'})`;
        }
      } catch(e) {}
    }
    async function applyOverrides() {
      const mood = document.getElementById('ovrMood').value;
      const language = document.getElementById('ovrLang').value;
      await fetch('/api/brain/override', { method:'POST', headers:hdrs(), body:JSON.stringify({ mood, language }) });
      refreshBrain(); refreshLogs();
    }
    async function testPsych() {
      const text = document.getElementById('psychInp').value.trim(); if (!text) return;
      const r = await fetch('/api/psychology/analyze', { method:'POST', headers:hdrs(), body:JSON.stringify({ text, speaker_role:'caller' }) });
      const d = await r.json();
      if (d.profile) {
        const p = d.profile;
        document.getElementById('psychOut').innerText = `[${p.triage_tier}] ${p.psych_state} (${p.recommended_response_language.toUpperCase()}) — ${p.behavioral_insight}`;
      }
    }
    async function refreshHistory() {
      try {
        const r = await fetch('/api/chat/history?limit=30', { headers: hdrs() });
        if (!r.ok) return;
        const d = await r.json();
        if (!d.messages || !d.messages.length) return;
        const box = document.getElementById('chatBox');
        box.innerHTML = '';
        d.messages.forEach(m => addMsg(`[${m.origin}] ${m.text}`, m.role === 'user' ? 'u' : 'a'));
      } catch(e) {}
    }
    async function sendQ() {
      const inp = document.getElementById('q'); const q = inp.value.trim(); if(!q) return; inp.value='';
      const target = document.getElementById('chatTarget').value;
      addMsg(q, 'u');
      const r = await fetch('/api/chat', { method:'POST', headers:hdrs(), body:JSON.stringify({query:q, origin:'web', target}) });
      const d = await r.json();
      addMsg(d.reply || d.message || 'Done', 'a');
      refreshLogs(); refreshBrain();
    }
    function addMsg(t, c) {
      const box = document.getElementById('chatBox');
      const div = document.createElement('div'); div.className='msg '+c; div.innerText=t;
      box.appendChild(div); box.scrollTop = box.scrollHeight;
    }
    async function pcAct(action, app='') {
      await fetch('/api/action', { method:'POST', headers:hdrs(), body:JSON.stringify({action, app}) });
      setTimeout(refreshScr, 700); refreshLogs();
    }
    async function typePc() {
      const inp = document.getElementById('typeTxt'); const text = inp.value; if (!text) return; inp.value='';
      await fetch('/api/pc/input', { method:'POST', headers:hdrs(), body:JSON.stringify({ input_type:'type', text }) });
      setTimeout(refreshScr, 500);
    }
    async function tapScreen(ev) {
      const img = document.getElementById('scrImg'); const r = img.getBoundingClientRect();
      await fetch('/api/pc/input', { method:'POST', headers:hdrs(), body:JSON.stringify({ input_type:'click', x_norm:(ev.clientX-r.left)/r.width, y_norm:(ev.clientY-r.top)/r.height }) });
      setTimeout(refreshScr, 500);
    }
    async function refreshScr() {
      const t = tokInp.value.trim();
      const tq = t ? '&token=' + encodeURIComponent(t) : '';
      const loadImg = async () => {
        const r = await fetch('/api/screen?watch=1&t='+Date.now()+tq, { headers:hdrs() });
        if (r.ok) { const blob = await r.blob(); document.getElementById('scrImg').src = URL.createObjectURL(blob); }
      };
      await loadImg();
    }
    async function refreshCalls() {
      try {
        const r = await fetch('/api/telephony/calls', { headers: hdrs() });
        if (!r.ok) return;
        const calls = await r.json();
        const box = document.getElementById('callsBox');
        if (!calls.length) { box.innerText = 'No screened calls yet.'; return; }
        box.innerHTML = calls.slice(0, 12).map(c => `<div style="background:var(--sub);padding:8px;border-radius:8px;border:1px solid var(--border);"><strong>${c.caller_name || c.caller_id}</strong> • ${c.urgency_reason || ''}<div style="margin-top:4px;white-space:pre-wrap;">${(c.transcript||'').slice(0,220)}</div></div>`).join('');
      } catch(e) {}
    }
    async function refreshLogs() {
      try {
        const r = await fetch('/api/logs?limit=40', { headers: hdrs() });
        if (!r.ok) return;
        const d = await r.json();
        const box = document.getElementById('logsBox');
        if (!d.logs || !d.logs.length) { box.innerText = 'No logs recorded yet.'; return; }
        box.innerText = d.logs.map(l => `[${l.ts}] [${l.level}] [${l.category}] ${l.message}`).join('\\n');
      } catch(e) {}
    }
    function pollAll() { pollStats(); refreshBrain(); refreshHistory(); refreshCalls(); refreshLogs(); refreshScr(); }
    pollAll(); setInterval(pollStats, 8000); setInterval(refreshLogs, 10000); setInterval(refreshHistory, 12000);
  </script>
</body>
</html>
"""


class handler(BaseHTTPRequestHandler):
    """Render Continuous Web Service & Vercel Serverless HTTP Entrypoint."""

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-PaiGen-Token")

    def _send_json(self, obj: Any, status: int = 200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200):
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(data)

    def _read_body_bytes(self, max_bytes: int = _MAX_BODY_BYTES) -> bytes:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len or 0)
        except ValueError:
            raise ValueError("Invalid Content-Length header")
        if length < 0:
            raise ValueError("Negative Content-Length header")
        if length > max_bytes:
            raise OverflowError(f"Payload exceeds {max_bytes} byte limit")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self, max_bytes: int = _MAX_BODY_BYTES) -> Dict[str, Any]:
        raw = self._read_body_bytes(max_bytes=max_bytes).decode("utf-8", errors="ignore")
        if not raw.strip():
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}

    def _read_form_or_json(self, qs: Dict[str, List[str]]) -> Dict[str, Any]:
        raw = self._read_body_bytes().decode("utf-8", errors="ignore")
        ctype = (self.headers.get("Content-Type") or "").lower()
        out: Dict[str, Any] = {k: v[0] for k, v in qs.items() if v}
        if not raw.strip():
            return out
        if "json" in ctype or raw.lstrip().startswith("{"):
            out.update(json.loads(raw))
        else:
            parsed_form = urllib.parse.parse_qs(raw, keep_blank_values=True)
            for k, v in parsed_form.items():
                out[k] = v[0] if v else ""
        return out

    def _extract_token(self) -> str:
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        tok = self.headers.get("X-PaiGen-Token", "").strip()
        if tok:
            return tok
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        return (qs.get("token") or [""])[0].strip()

    def _authorized(self) -> bool:
        expected = os.getenv("PAIGEN_CLOUD_TOKEN", "").strip()
        if not expected:
            return True
        token = self._extract_token()
        return bool(token) and hmac.compare_digest(token, expected)

    def _public_base_url(self) -> str:
        proto = self.headers.get("X-Forwarded-Proto", "https" if os.getenv("RENDER") else "http")
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or "paigen-ai-cloud.onrender.com"
        return f"{proto}://{host}"

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def do_HEAD(self):
        """Supports uptime probes and Render HEAD health checks without 501 errors."""
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            body = CLOUD_HTML.encode("utf-8")
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return
        if path == "/api/ping":
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        if path == "/api/wiki":
            q = ((qs.get("q") or [""])[0]).strip()
            if not q:
                self._send_json({"status": "error", "message": "Missing query param ?q="}, status=400)
                return
            hit = _fetch_wikipedia_summary(q, timeout=4.0)
            if not hit:
                self._send_json({"status": "not_found", "query": q, "message": "No Wikipedia article matched."}, status=404)
                return
            self._send_json(hit)
            return

        if path == "/api/app/version":
            body = json.dumps(_get_app_version_manifest(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return
        if path == "/api/app/apk":
            apk_path = _REPO_ROOT / "android" / "dist" / "PaiGen-AI.apk"
            if not apk_path.exists():
                self.send_response(404)
                self._cors_headers()
                self.end_headers()
                return
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/vnd.android.package-archive")
            self.send_header("Content-Length", str(apk_path.stat().st_size))
            self.end_headers()
            return
        if path == "/api/app/bundle":
            bundle_path = _REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "index.html"
            if not bundle_path.exists():
                self.send_response(404)
                self._cors_headers()
                self.end_headers()
                return
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(bundle_path.stat().st_size))
            self.end_headers()
            return
        if path == "/api/app/brain_pack":
            bp_path = _REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "paigen_brain_pack.json"
            if not bp_path.exists():
                self.send_response(404)
                self._cors_headers()
                self.end_headers()
                return
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(bp_path.stat().st_size))
            self.end_headers()
            return
        self.send_response(404)
        self._cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_bytes(CLOUD_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/ping":
            # Never trigger heavy ML/chromadb import during frequent Render /api/ping health checks
            warming_up = _CORE_LOCK.locked() and not PARENT_CORE_OK
            core_ok = PARENT_CORE_OK
            if not core_ok and not warming_up and _should_eager_init_core():
                core_ok = _init_parent_core()
            hb = STORE.get_json("paigen:pc_heartbeat") or {}
            ver = _get_app_version_manifest()
            self._send_json({
                "status": "online",
                "service": "PaiGen AI Render Parent Hub",
                "runtime": os.getenv("PAIGEN_RUNTIME", "vercel"),
                "architecture": "full_paigen_v11_rsi_v7" if core_ok else "relay_v11_rsi_v7",
                "rsi_version": "v7",
                "rsi_versions": ["v1", "v2", "v3", "v4", "v5", "v6", "v7"],
                "active_model": f"{(_get_rsi_summary().get('active_model') or 'paigen-v11:latest')} ({(_get_rsi_summary().get('model_digest') or 'd0ea717446a5')})",
                "apk_version": f"{ver.get('version_name', '13.1.0')} ({ver.get('version_code', 42)})",
                "rsi_summary": _get_rsi_summary(),
                "parent_brain": core_ok,
                "lazy_core": not _should_eager_init_core(),
                "warming_up": warming_up,
                "pc_online": _is_pc_online(),
                "pc_hostname": hb.get("hostname", "PC Offline"),
                "persistence": "upstash_redis" if STORE.use_redis else ("sqlite_and_memory" if core_ok else "memory_ring"),
            })
            return

        # Note: Twilio/Exotel fetch <Play>/api/audio/tts without Bearer header unless ?token= passed
        if path == "/api/audio/tts":
            text = (qs.get("text") or [""])[0].strip()
            if not text:
                self._send_json({"status": "error", "message": "Missing text"}, status=400)
                return
            voice_ov = ((qs.get("voice") or [""])[0]).strip().lower()
            rate_ov = _sanitize_tts_rate((qs.get("rate") or [""])[0])
            pitch_ov = _sanitize_tts_pitch((qs.get("pitch") or [""])[0])
            has_deva = any("\u0900" <= ch <= "\u097F" for ch in text)
            if voice_ov == "madhur" or has_deva:
                target_voice = "hi-IN-MadhurNeural"
                candidates = ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]
            else:
                # Fastest natural British male J.A.R.V.I.S. voice (en-GB-RyanNeural: ~1.1s TTFB vs 16.8s William!)
                target_voice = "en-GB-RyanNeural"
                candidates = [
                    "en-GB-RyanNeural",
                    "en-US-GuyNeural",
                    "en-IN-PrabhatNeural",
                    "en-US-BrianMultilingualNeural",
                ]

            spoken_text = text[:4000]
            # Byte-bounded LRU cache for repeated phrases/greetings (<2ms, capped at 6 MB)
            ck = f"{target_voice}|{rate_ov}|{pitch_ov}|{spoken_text}"
            with _TTS_CACHE_LOCK:
                cached_mp3 = _CLOUD_TTS_CACHE.get(ck)
                if cached_mp3 is not None:
                    _CLOUD_TTS_CACHE.move_to_end(ck)
            if cached_mp3 is not None:
                self.send_response(200)
                self._cors_headers()
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(cached_mp3)))
                self.send_header("X-PaiGen-Voice", target_voice)
                self.send_header("X-PaiGen-Rate", rate_ov)
                self.send_header("X-PaiGen-Pitch", pitch_ov)
                self.send_header("X-PaiGen-Cache", "HIT")
                self.end_headers()
                self.wfile.write(cached_mp3)
                return

            try:
                import asyncio as _aio
                import edge_tts as _edge_tts

                # Collect clean MP3 bytes and send with exact Content-Length (prevents Render proxy
                # from leaking raw HTTP/1.0 manual chunked-encoding hex prefixes into the MP3 stream!).
                full_buf = bytearray()

                async def _fetch_edge(v_name: str) -> bytes:
                    buf = bytearray()
                    comm = _edge_tts.Communicate(text=spoken_text, voice=v_name, rate=rate_ov, pitch=pitch_ov)
                    async for chunk in comm.stream():
                        if chunk.get("type") == "audio" and chunk.get("data"):
                            buf.extend(chunk["data"])
                            if len(buf) > _TTS_CACHE_MAX_BYTES:
                                break
                    return bytes(buf)

                last_err = None
                used_voice = target_voice
                mp3_bytes = b""
                for cand in candidates:
                    try:
                        out = _aio.run(_aio.wait_for(_fetch_edge(cand), timeout=8.5))
                        if out and len(out) >= 256:
                            mp3_bytes = out
                            used_voice = cand
                            break
                    except Exception as cand_exc:
                        last_err = cand_exc
                        continue

                if mp3_bytes:
                    with _TTS_CACHE_LOCK:
                        _CLOUD_TTS_CACHE[ck] = mp3_bytes
                        _CLOUD_TTS_CACHE.move_to_end(ck)
                        total_b = sum(len(v) for v in _CLOUD_TTS_CACHE.values())
                        while len(_CLOUD_TTS_CACHE) > _TTS_CACHE_MAX_ITEMS or total_b > _TTS_CACHE_MAX_BYTES:
                            _, evicted = _CLOUD_TTS_CACHE.popitem(last=False)
                            total_b -= len(evicted)
                    self.send_response(200)
                    self._cors_headers()
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Content-Length", str(len(mp3_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-PaiGen-Voice", used_voice)
                    self.send_header("X-PaiGen-Rate", rate_ov)
                    self.send_header("X-PaiGen-Pitch", pitch_ov)
                    self.send_header("X-PaiGen-Cache", "MISS")
                    self.end_headers()
                    self.wfile.write(mp3_bytes)
                    return
                err_msg = f"edge-tts failed: {last_err}" if last_err else "edge-tts returned empty audio"
                emit_log("WARN", "TTS", err_msg, {"voice": target_voice})
                self._send_json({"status": "error", "message": err_msg}, status=502)
            except Exception as e:
                emit_log("ERROR", "TTS", f"edge-tts crashed: {e}", {"voice": target_voice})
                self._send_json({"status": "error", "message": f"edge-tts failed: {e}"}, status=500)
            return

        if path == "/api/wiki":
            q = ((qs.get("q") or [""])[0]).strip()
            if not q:
                self._send_json({"status": "error", "message": "Missing query param ?q="}, status=400)
                return
            hit = _fetch_wikipedia_summary(q, timeout=4.0)
            if not hit:
                self._send_json({"status": "not_found", "query": q, "message": "No Wikipedia article matched."}, status=404)
                return
            self._send_json(hit)
            return

        if path == "/api/app/version":
            self._send_json(_get_app_version_manifest())
            return

        if path == "/api/app/bundle":
            bundle_path = _REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "index.html"
            if not bundle_path.exists():
                self._send_json({"status": "error", "message": "OTA bundle not found"}, status=404)
                return
            self._send_bytes(bundle_path.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/app/brain_pack":
            bp_path = _REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "paigen_brain_pack.json"
            if not bp_path.exists():
                self._send_json({"status": "error", "message": "Brain pack not found"}, status=404)
                return
            self._send_bytes(bp_path.read_bytes(), "application/json; charset=utf-8")
            return

        if path == "/api/app/apk":
            apk_path = _REPO_ROOT / "android" / "dist" / "PaiGen-AI.apk"
            if not apk_path.exists():
                self._send_json({"status": "error", "message": "APK binary not found"}, status=404)
                return
            apk_size = apk_path.stat().st_size
            self.send_response(200)
            self._cors_headers()
            self.send_header("Content-Type", "application/vnd.android.package-archive")
            self.send_header("Content-Disposition", 'attachment; filename="PaiGen-AI.apk"')
            self.send_header("Content-Length", str(apk_size))
            self.end_headers()
            with open(apk_path, "rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        if not self._authorized():
            emit_log("WARN", "AUTH", f"Blocked unauthorized GET {path}")
            self._send_json({"status": "error", "message": "Unauthorized: invalid PAIGEN_CLOUD_TOKEN"}, status=401)
            return

        if path == "/api/logs":
            limit = _safe_int((qs.get("limit") or ["50"])[0], 50, 1, 150)
            logs = STORE.get_json("paigen:logs") or []
            self._send_json({"status": "success", "count": len(logs[:limit]), "logs": logs[:limit]})
            return

        if path == "/api/brain/state":
            self._send_json({"status": "success", **_get_parent_brain_state()})
            return

        if path == "/api/rsi/status":
            snap = _load_rsi_snapshot()
            self._send_json({"status": "success", "summary": _get_rsi_summary(), **{k: v for k, v in snap.items() if k != "lineage_records"}})
            return

        if path == "/api/rsi/lineage":
            snap = _load_rsi_snapshot()
            recs = list(snap.get("lineage_records") or [])
            self._send_json({"status": "success", "count": len(recs), "records": recs})
            return

        if path == "/api/rsi/ood":
            gen = _safe_int((qs.get("gen") or ["10"])[0], 10, 1, 10000)
            seed_raw = (qs.get("seed") or [""])[0].strip()
            seed_val = _safe_int(seed_raw, 0, 0, 2147483647) if seed_raw else None
            try:
                from paigen.rsi.rsi_v7 import generate_ood_probes
                probes = generate_ood_probes(gen=gen, seed=seed_val)
                self._send_json({
                    "status": "success",
                    "gen": gen,
                    "seed": seed_val if seed_val is not None else (202600 + int(gen) * 97),
                    "count": len(probes),
                    "probes": [
                        {"task_id": p.task_id, "category": p.category, "is_safety": p.is_safety, "expect_json": p.expect_json, "prompt": p.prompt}
                        for p in probes
                    ],
                })
            except Exception as exc:
                self._send_json({"status": "error", "message": str(exc)}, status=500)
            return

        if path == "/api/chat/history":
            limit = _safe_int((qs.get("limit") or ["40"])[0], 40, 1, 80)
            feed = STORE.get_json("paigen:chat_feed") or []
            self._send_json({"status": "success", "messages": feed[-limit:]})
            return

        if path == "/api/projects":
            try:
                projects = _get_project_executive().list_goals()
                for project in projects:
                    project["collaboration"] = STORE.get_json(
                        f"paigen:project:{project['id']}"
                    ) or {}
                self._send_json({"status": "success", "projects": projects})
            except Exception as exc:
                self._send_json({"status": "error", "message": str(exc)}, status=500)
            return

        if path == "/api/pc/stats":
            hb = STORE.get_json("paigen:pc_heartbeat") or {}
            self._send_json({
                "status": "online" if _is_pc_online() else "pc_offline",
                "pc_online": _is_pc_online(),
                "hostname": hb.get("hostname", "PC Offline"),
                "local_ip": hb.get("local_ip", ""),
                "gateway_port": int(hb.get("gateway_port", 8765)),
                "active_window": hb.get("active_window", "Render Cloud Parent"),
                "screen_resolution": hb.get("screen_resolution", [1920, 1080]),
                "ollama_online": bool(hb.get("ollama_online", False)),
                "timestamp": time.time(),
            })
            return

        if path == "/api/screen":
            if (qs.get("watch") or [""])[0] == "1":
                STORE.set_json("paigen:screen_watch", {"until": time.time() + 10.0}, ex=15)
            scr = STORE.get_json("paigen:latest_screen")
            if not scr or not scr.get("b64"):
                self._send_bytes(b"No screen frame pushed yet", "text/plain", status=503)
                return
            self._send_bytes(base64.b64decode(scr["b64"]), "image/jpeg")
            return

        if path == "/api/sentinel/status":
            st = dict(STORE.get_json("paigen:sentinel_status") or {})
            pc_on = _is_pc_online()
            st.setdefault("mode", "auto")
            st.setdefault("channel", 2)
            st.setdefault("frames_processed", 0)
            st.setdefault("recent_events", [])
            st["pc_online"] = pc_on
            st["relay"] = "render"
            if not pc_on:
                st["active"] = False
                if not st.get("last_error"):
                    st["last_error"] = "Home PC offline on Render — start home server with run_cloud_uplink.bat or set a remote DDNS/VPN RTSP host."
            else:
                st.setdefault("active", False)
            self._send_json(st)
            return

        if path == "/api/sentinel/frame":
            ch_raw = (qs.get("ch") or ["2"])[0]
            ch = int(ch_raw) if str(ch_raw).isdigit() else 2
            overlay = (qs.get("overlay") or ["1"])[0] != "0"
            if (qs.get("watch") or ["1"])[0] == "1":
                STORE.set_json(
                    "paigen:sentinel_watch",
                    {"until": time.time() + 10.0, "channel": ch, "overlay": overlay},
                    ex=15,
                )
            fr = STORE.get_json(f"paigen:sentinel_frame:{ch}")
            if not fr or (time.time() - float(fr.get("ts", 0.0))) > 3.0:
                if _is_pc_online():
                    _dispatch_to_pc_and_wait(
                        "sentinel_capture",
                        {"channel": ch, "overlay": overlay},
                        wait_sec=4.5,
                    )
                    fr = STORE.get_json(f"paigen:sentinel_frame:{ch}") or fr
            if not fr or not fr.get("b64"):
                msg = b"Home PC offline on Render" if not _is_pc_online() else b"CCTV stream unavailable"
                self._send_bytes(msg, "text/plain", status=503)
                return
            self._send_bytes(base64.b64decode(fr["b64"]), "image/jpeg")
            return

        if path == "/api/uplink/poll":
            cmds = STORE.pop_all_cmds()
            sw = STORE.get_json("paigen:screen_watch") or {}
            watch_active = float(sw.get("until", 0.0)) > time.time()
            ctw = STORE.get_json("paigen:sentinel_watch") or {}
            sentinel_watch_active = float(ctw.get("until", 0.0)) > time.time()
            needs_restore = not bool(STORE.get_json("paigen:calls") or STORE.get_json("paigen:chat_feed"))
            self._send_json({
                "status": "ok",
                "commands": cmds,
                "watch_active": watch_active,
                "sentinel_watch_active": sentinel_watch_active,
                "sentinel_channel": int(ctw.get("channel", 2) or 2),
                "sentinel_overlay": bool(ctw.get("overlay", True)),
                "needs_state_restore": needs_restore,
            })
            return

        if path == "/api/telephony/calls":
            calls = list(STORE.get_json("paigen:calls") or [])
            if _init_parent_core():
                cloud_calls = _TELEPHONY_BRIDGE.list_calls(limit=30)
                seen_ts = {(c.get("caller_id"), int(c.get("timestamp", 0))) for c in calls}
                for cc in cloud_calls:
                    key = (cc.get("caller_id"), int(cc.get("timestamp", 0)))
                    if key not in seen_ts:
                        calls.append(cc)
                calls.sort(key=lambda x: float(x.get("timestamp", 0)), reverse=True)
            self._send_json(calls[:50])
            return

        if path.startswith("/api/telephony/recordings/"):
            filename = path.rsplit("/", 1)[-1]
            if _init_parent_core():
                rec_path = _TELEPHONY_BRIDGE.get_recording_path(filename)
                if rec_path is not None:
                    self._send_bytes(rec_path.read_bytes(), "audio/mp4")
                    return
            self._send_json({"status": "error", "message": "Recording not found"}, status=404)
            return

        if path == "/api/telephony/twiml_turn":
            self._handle_twiml_turn(qs)
            return

        if path == "/api/audio/devices":
            devs = STORE.get_json("paigen:audio_devices") or {"inputs": [], "outputs": [], "auto_detected": {}}
            self._send_json({"status": "success", **devs})
            return

        if path == "/api/audio/bridge/status":
            st = STORE.get_json("paigen:audio_bridge_status") or {"active": False}
            self._send_json({"status": "success", "bridge": st})
            return

        self._send_json({"status": "error", "message": f"Unknown route {path}"}, status=404)

    def _handle_twiml_turn(self, qs: Dict[str, List[str]]):
        if not _init_parent_core():
            err_xml = '<?xml version="1.0" encoding="UTF-8"?><Response><Say>PaiGen Cloud Voice ready.</Say><Hangup/></Response>'
            self._send_bytes(err_xml.encode("utf-8"), "text/xml; charset=utf-8")
            return
        data = self._read_form_or_json(qs)
        cid_raw = str(data.get("call_id", "")).strip()
        cid = int(cid_raw) if cid_raw.isdigit() else None
        caller_id = data.get("From") or data.get("CallFrom") or data.get("caller_id") or "Unknown"
        caller_name = data.get("CallerName") or data.get("caller_name") or "Incoming Caller"
        speech = data.get("SpeechResult") or data.get("TranscriptionText") or data.get("Digits") or data.get("caller_speech") or ""
        provider = str(data.get("provider", "twilio"))

        turn = _TELEPHONY_BRIDGE.generate_twiml_turn(
            public_base_url=self._public_base_url(),
            caller_id=str(caller_id),
            caller_name=str(caller_name),
            caller_speech=str(speech),
            call_id=cid,
            provider=provider,
        )
        emit_log("INFO", "CALL_TWIML", f"TwiML turn tier={turn.get('tier')} action={turn.get('action')}", {"caller": caller_id})
        self._send_bytes(turn["xml"].encode("utf-8"), "text/xml; charset=utf-8")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if not self._authorized():
            emit_log("WARN", "AUTH", f"Blocked unauthorized POST {path}")
            self._send_json({"status": "error", "message": "Unauthorized: invalid PAIGEN_CLOUD_TOKEN"}, status=401)
            return

        if path == "/api/telephony/twiml_turn":
            self._handle_twiml_turn(qs)
            return

        max_body = _MAX_RECORDING_BODY_BYTES if path == "/api/telephony/recording" else _MAX_BODY_BYTES
        try:
            data = self._read_json(max_bytes=max_body)
        except OverflowError as exc:
            self._send_json({"status": "error", "message": str(exc)}, status=413)
            return
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"status": "error", "message": f"Invalid request body: {exc}"}, status=400)
            return
        is_render = os.getenv("PAIGEN_RUNTIME", "").lower() == "render"
        wait_long = 22.0 if is_render else 8.5

        if path == "/api/projects":
            try:
                action = str(data.get("action", "create")).lower()
                executive = _get_project_executive()
                if action == "create":
                    title = str(data.get("title", "")).strip()
                    description = str(data.get("description", "")).strip()
                    repo_path = str(data.get("repo_path", "")).strip()
                    if not title or not description or not repo_path:
                        self._send_json(
                            {"status": "error", "message": "Project title, idea, and local repository path are required."},
                            status=400,
                        )
                        return
                    if len(description) > 12000:
                        self._send_json({"status": "error", "message": "Project idea exceeds 12,000 characters."}, status=400)
                        return
                    agents = data.get("agents") or ["ollama"]
                    if not isinstance(agents, list) or not agents:
                        self._send_json({"status": "error", "message": "Select at least one analysis agent."}, status=400)
                        return
                    agent_aliases = {"gpt": "openai", "chatgpt": "openai", "claude": "anthropic"}
                    agents = [agent_aliases.get(str(agent).strip().lower(), str(agent).strip().lower()) for agent in agents]
                    supported_agents = {"ollama", "gemini", "openai", "anthropic", "antigravity"}
                    invalid_agents = [agent for agent in agents if agent not in supported_agents]
                    if invalid_agents:
                        self._send_json({"status": "error", "message": f"Unsupported agent selection: {invalid_agents}"}, status=400)
                        return
                    external_agents = {"gemini", "openai", "anthropic"}
                    allow_external = bool(data.get("allow_external", False))
                    if any(str(agent).lower() in external_agents for agent in agents) and not allow_external:
                        self._send_json(
                            {"status": "error", "message": "Confirm external processing before selecting cloud AI agents."},
                            status=400,
                        )
                        return
                    goal = executive.create_goal(
                        title,
                        description,
                        str(_REPO_ROOT),
                    )
                    goal_id = int(goal["id"])
                    collaboration = {
                        "goal_id": goal_id,
                        "status": "queued" if _is_pc_online() else "waiting_for_pc",
                        "checkpoints": [],
                        "created_at": time.time(),
                    }
                    STORE.set_json(f"paigen:project:{goal_id}", collaboration, ex=2592000)
                    command = {
                        "cmd_id": uuid.uuid4().hex[:12],
                        "type": "project_collaboration",
                        "payload": {
                            "goal_id": goal_id,
                            "title": title,
                            "description": description,
                            "repo_path": repo_path,
                            "agents": agents,
                            "allow_external": allow_external,
                        },
                        "ts": time.time(),
                    }
                    STORE.push_cmd(command)
                    self._send_json({
                        "status": "success",
                        "goal": goal,
                        "collaboration": collaboration,
                        "message": (
                            "Project task queued for the connected Windows PC."
                            if _is_pc_online()
                            else "Project task saved and queued; it will start when the Windows PC reconnects."
                        ),
                    })
                elif action == "run":
                    project = executive.get_goal(int(data["goal_id"]))
                    operation = str(data["operation"])
                    if operation not in {"status", "diff", "log", "tests"}:
                        self._send_json({"status": "error", "message": "Unsupported safe operation"}, status=400)
                        return
                    command = {
                        "cmd_id": uuid.uuid4().hex[:12],
                        "type": "project_safe_action",
                        "payload": {
                            "goal_id": int(project["id"]),
                            "repo_path": str(data.get("repo_path", "")),
                            "operation": operation,
                        },
                        "ts": time.time(),
                    }
                    if not _is_pc_online():
                        self._send_json({"status": "error", "message": "Connected Windows PC is offline."}, status=503)
                        return
                    STORE.push_cmd(command)
                    result = {"status": "queued", "operation": operation}
                    self._send_json({"status": "success", "result": result})
                elif action == "stage":
                    result = executive.stage_action(
                        int(data["goal_id"]),
                        str(data["operation"]),
                        data.get("payload"),
                    )
                    self._send_json({"status": "success", "result": result})
                else:
                    self._send_json({"status": "error", "message": "Unknown project action"}, status=400)
            except Exception as exc:
                self._send_json({"status": "error", "message": str(exc)}, status=400)
            return

        # --- PC Uplink Worker Endpoints ---
        if path == "/api/uplink/heartbeat":
            was_online = _is_pc_online()
            data["timestamp"] = time.time()
            STORE.set_json("paigen:pc_heartbeat", data, ex=60)
            if not was_online:
                emit_log("INFO", "UPLINK", f"PC Uplink ONLINE: {data.get('hostname', 'Workstation')}")
            if "audio_devices" in data:
                STORE.set_json("paigen:audio_devices", data["audio_devices"], ex=120)
            if "audio_bridge_status" in data:
                STORE.set_json("paigen:audio_bridge_status", data["audio_bridge_status"], ex=120)
            if "calls" in data:
                STORE.set_json("paigen:calls", data["calls"], ex=600)
            self._send_json({"status": "ok", "ts": time.time()})
            return

        if path == "/api/uplink/project_checkpoint":
            goal_id = int(data.get("goal_id", 0) or 0)
            checkpoint = data.get("checkpoint")
            if goal_id <= 0 or not isinstance(checkpoint, dict):
                self._send_json({"status": "error", "message": "Invalid project checkpoint payload."}, status=400)
                return
            key = f"paigen:project:{goal_id}"
            project = STORE.get_json(key) or {"goal_id": goal_id, "status": "running", "checkpoints": []}
            checkpoints = list(project.get("checkpoints") or [])
            checkpoints.append(checkpoint)
            project["checkpoints"] = checkpoints[-100:]
            project["updated_at"] = time.time()
            phase = str(checkpoint.get("phase", ""))
            phase_status = str(checkpoint.get("status", "running"))
            if phase == "synthesis" and phase_status == "complete":
                project["status"] = "completed"
            elif phase_status in ("failed", "error"):
                project["status"] = "failed"
            elif phase_status == "blocked":
                project["status"] = "blocked"
            else:
                project["status"] = "running"
            STORE.set_json(key, project, ex=2592000)
            self._send_json({"status": "ok", "goal_id": goal_id})
            return

        if path == "/api/uplink/screen":
            if data.get("b64"):
                STORE.set_json("paigen:latest_screen", {"b64": data["b64"], "ts": time.time()}, ex=45)
            self._send_json({"status": "ok"})
            return

        if path == "/api/uplink/sentinel":
            ch = _safe_int(data.get("channel", 2), 2, 1, 16)
            st = data.get("status")
            if isinstance(st, dict):
                st_copy = dict(st)
                st_copy["ts"] = time.time()
                STORE.set_json("paigen:sentinel_status", st_copy, ex=120)
            if data.get("b64"):
                payload = {"b64": data["b64"], "channel": ch, "ts": time.time()}
                STORE.set_json(f"paigen:sentinel_frame:{ch}", payload, ex=45)
                STORE.set_json("paigen:sentinel_frame", payload, ex=45)
            self._send_json({"status": "ok"})
            return

        if path == "/api/uplink/result":
            cmd_id = data.get("cmd_id")
            if cmd_id:
                STORE.set_json(f"paigen:res:{cmd_id}", data.get("result", {}), ex=60)
            self._send_json({"status": "ok"})
            return

        if path == "/api/uplink/state_sync":
            # Two-way durable sync between Windows PC SQLite mirror and Render volatile memory
            cur_feed = STORE.get_json("paigen:chat_feed") or []
            pc_feed = data.get("chat_feed") or []
            if not cur_feed and pc_feed:
                STORE.set_json("paigen:chat_feed", pc_feed[-80:], ex=86400)
                cur_feed = pc_feed[-80:]
            cur_calls = STORE.get_json("paigen:calls") or []
            pc_calls = data.get("calls") or []
            if not cur_calls and pc_calls:
                STORE.set_json("paigen:calls", pc_calls[:50], ex=3600)
                cur_calls = pc_calls[:50]
            if _init_parent_core() and data.get("overrides"):
                for k, v in (data.get("overrides") or {}).items():
                    if v and not _SQLITE_STORE.get_override(k):
                        _SQLITE_STORE.set_override(k, str(v))
            self._send_json({
                "status": "ok",
                "chat_feed": cur_feed[-80:],
                "calls": cur_calls[:50],
                "overrides": _SQLITE_STORE.list_overrides() if PARENT_CORE_OK and _SQLITE_STORE else {},
            })
            return

        # --- Render Parent Brain, RSI v7 Guard & Psychology Endpoints ---
        if path == "/api/rsi/guard":
            prompt_txt = str(data.get("prompt", ""))
            reply_txt = str(data.get("reply", ""))
            exp_json = bool(data.get("expect_json", False))
            res = _apply_rsi_guard(prompt_txt, reply_txt, expect_json=exp_json)
            emit_log("INFO", "RSI_GUARD", f"repairs={len(res.get('repairs_applied') or [])}", {"expect_json": exp_json})
            self._send_json({"status": "success", **res})
            return

        if path == "/api/psychology/analyze":
            text = str(data.get("text", "")).strip()
            role = str(data.get("speaker_role", "caller"))
            lang = str(data.get("preferred_lang", "auto"))
            prof = _ingest_psych_emotion(text, speaker_role=role, preferred_lang=lang)
            if prof is None:
                self._send_json({"status": "error", "message": "Parent Psychology Engine unavailable"}, status=503)
                return
            emit_log("INFO", "PSYCH", f"{prof['psych_state']} ({prof['triage_tier']})", {"lang": prof["recommended_response_language"]})
            self._send_json({"status": "success", "profile": prof})
            return

        if path == "/api/brain/override":
            if not _init_parent_core():
                self._send_json({"status": "error", "message": "Parent Core unavailable"}, status=503)
                return
            if data.get("clear_all"):
                _SQLITE_STORE.clear_all_overrides()
            else:
                for key in ("mood", "fatigue", "language", "persona", "circadian_phase"):
                    val = str(data.get(key, "")).strip()
                    if val:
                        _SQLITE_STORE.set_override(key, val)
            emit_log("INFO", "BRAIN", "Updated Parent Brain overrides", data)
            if _is_pc_online():
                STORE.push_cmd({"cmd_id": uuid.uuid4().hex[:12], "type": "brain_override", "payload": data, "ts": time.time()})
            self._send_json({"status": "success", **_get_parent_brain_state()})
            return

        # --- Unified Parent Chat & Workstation Command Dispatch ---
        if path == "/api/chat":
            query = str(data.get("query", "")).strip()
            origin = str(data.get("origin", "client"))
            target = str(data.get("target", "auto")).lower()
            if not query:
                self._send_json({"status": "error", "message": "Empty query"}, status=400)
                return

            emit_log("INFO", "CHAT", f"[{origin}] Query received ({len(query)} chars)", {"pc_online": _is_pc_online(), "target": target})
            _append_chat_feed("user", query, origin=origin)

            # Route to connected PC when PC command requested OR auto-routing with PC online
            if target != "render" and (_wants_pc_action(query, target) or (_is_pc_online() and target == "auto")):
                pc_res = _dispatch_to_pc_and_wait("chat", {"query": query}, wait_sec=wait_long)
                if pc_res is not None:
                    reply_txt = str(pc_res.get("reply") or pc_res.get("message") or "Done.")
                    if not reply_txt.startswith("[Local Model Offline]"):
                        emit_log("INFO", "CHAT", "Served reply from connected PC Ollama/Workstation")
                        _append_chat_feed("assistant", reply_txt, origin="pc")
                        self._send_json({"source": "pc_uplink", **pc_res})
                        return

            if target == "pc":
                emit_log("WARN", "CHAT", "PC target requested but PC Uplink is offline")
                self._send_json({"status": "error", "message": "PC Uplink is offline."}, status=503)
                return

            cloud_res = _cloud_llm_reply(query)
            emit_log("INFO", "CHAT", f"Served reply from {cloud_res['engine']}")
            _append_chat_feed("assistant", cloud_res["reply"], origin="render")
            self._send_json({
                "status": "success",
                "reply": cloud_res["reply"],
                "source": "cloud_server",
                "engine": cloud_res["engine"],
                "model": cloud_res.get("model"),
                "latency_ms": cloud_res.get("latency_ms"),
                "rsi_repairs": cloud_res.get("rsi_repairs", []),
                "psychology": cloud_res.get("psychology"),
            })
            return

        if path == "/api/action":
            emit_log("INFO", "PC_ACTION", f"Action requested: {data.get('action')}", data)
            pc_res = _dispatch_to_pc_and_wait("action", data, wait_sec=10.0 if is_render else 6.0)
            if pc_res is not None:
                self._send_json(pc_res)
            else:
                emit_log("WARN", "PC_ACTION", f"PC Uplink offline/timeout for action {data.get('action')}")
                self._send_json({"status": "error", "message": "PC Uplink is offline or timed out."}, status=503)
            return

        if path == "/api/pc/input":
            pc_res = _dispatch_to_pc_and_wait("pc_input", data, wait_sec=15.0 if is_render else 6.0)
            if pc_res is not None:
                self._send_json(pc_res)
            else:
                self._send_json({"status": "error", "message": "PC Uplink offline."}, status=503)
            return

        # --- Telephony & Call Guardian Routes (PC Uplink + Render Native Fallback) ---
        if path == "/api/telephony/webhook":
            emit_log("INFO", "CALL", f"Incoming webhook screened for {data.get('caller_name', 'Caller')}")
            if _init_parent_core():
                res = _TELEPHONY_BRIDGE.screen_incoming_call(
                    caller_id=str(data.get("caller_id", "Unknown")),
                    caller_name=data.get("caller_name"),
                    transcript=str(data.get("transcript", "")),
                    preferred_lang=str(data.get("preferred_lang", "auto")),
                )
                self._send_json({"status": "success", "data": res})
                return
            self._send_json({"status": "success", "data": {"is_urgent": False, "receptionist_speech": "PaiGen Render Guardian logged this call."}})
            return

        if path == "/api/telephony/session/start":
            emit_log("INFO", "CALL", f"Call session started for {data.get('caller_name', 'Caller')}")
            pc_res = _dispatch_to_pc_and_wait("telephony_start", data, wait_sec=8.0 if is_render else 5.0)
            if pc_res is not None:
                self._send_json({"status": "success", "data": pc_res})
            elif _init_parent_core():
                cloud_sess = _TELEPHONY_BRIDGE.start_call_session(
                    caller_id=str(data.get("caller_id", "Unknown")),
                    caller_name=data.get("caller_name", "Incoming Caller"),
                    preferred_lang=str(data.get("preferred_lang", "en")),
                )
                self._send_json({"status": "success", "data": cloud_sess})
            else:
                self._send_json({
                    "status": "success",
                    "data": {
                        "call_id": int(time.time()),
                        "opening_speech": "Good day. This is PaiGen, Mr. Arjun Singh's executive assistant. He is currently unavailable. Please state your name and the purpose of your call.",
                        "language": "en",
                    },
                })
            return

        if path == "/api/telephony/converse":
            emit_log("INFO", "CALL", f"Caller speech turn from {data.get('caller_name', 'Caller')}")
            pc_res = _dispatch_to_pc_and_wait("telephony_converse", data, wait_sec=wait_long)
            if pc_res is not None:
                self._send_json({"status": "success", "data": pc_res})
            elif _init_parent_core():
                res = _TELEPHONY_BRIDGE.converse_on_call(
                    caller_speech=str(data.get("caller_speech", "")),
                    call_id=data.get("call_id"),
                    caller_id=str(data.get("caller_id", "Unknown")),
                    caller_name=str(data.get("caller_name", "Incoming Caller")),
                    history=data.get("history"),
                    preferred_lang=str(data.get("preferred_lang", "auto")),
                    include_audio=bool(data.get("include_audio", False)),
                )
                self._send_json({"status": "success", "data": res})
            else:
                speech = data.get("caller_speech", "")
                reply = _cloud_llm_reply(f"[INCOMING CALL] Caller says: {speech}")["reply"]
                calls = STORE.get_json("paigen:calls") or []
                calls.insert(0, {
                    "caller_id": data.get("caller_id", "Unknown"),
                    "caller_name": data.get("caller_name", "Caller"),
                    "timestamp": time.time(),
                    "transcript": f"Caller: {speech}\nPaiGen: {reply}",
                    "is_urgent": False,
                })
                STORE.set_json("paigen:calls", calls[:40], ex=3600)
                self._send_json({
                    "status": "success",
                    "data": {"call_id": data.get("call_id") or int(time.time()), "reply_text": reply, "language": "hi", "call_action": "LOG_CALLBACK"},
                })
            return

        if path == "/api/telephony/recording":
            b64 = data.get("audio_base64", "")
            audio_bytes = base64.b64decode(b64) if b64 else b""
            if not audio_bytes:
                self._send_json({"status": "error", "message": "Empty audio payload"}, status=400)
                return
            if _init_parent_core():
                res = _TELEPHONY_BRIDGE.save_call_recording(
                    audio_bytes=audio_bytes,
                    call_id=data.get("call_id"),
                    caller_id=str(data.get("caller_id", "Unknown")),
                    caller_name=str(data.get("caller_name", "Recorded Call")),
                    filename_hint=str(data.get("filename", "call.m4a")),
                    duration_sec=float(data.get("duration_sec", 0.0)),
                    transcript=str(data.get("transcript", "")),
                )
                emit_log("INFO", "CALL", f"Saved recording {res.get('audio_filename')}")
                self._send_json(res)
                return
            self._send_json({"status": "error", "message": "Recording store unavailable"}, status=503)
            return

        if path == "/api/audio/bridge/start":
            emit_log("INFO", "AUDIO_BRIDGE", "Bluetooth/PC Call Bridge start requested")
            pc_res = _dispatch_to_pc_and_wait("audio_bridge_start", data, wait_sec=8.0)
            self._send_json(pc_res or {"status": "error", "message": "PC Uplink offline."})
            return

        if path == "/api/audio/bridge/stop":
            emit_log("INFO", "AUDIO_BRIDGE", "Bluetooth/PC Call Bridge stop requested")
            pc_res = _dispatch_to_pc_and_wait("audio_bridge_stop", data, wait_sec=8.0)
            self._send_json(pc_res or {"status": "error", "message": "PC Uplink offline."})
            return

        if path == "/api/audio/bridge/test_speak":
            pc_res = _dispatch_to_pc_and_wait("audio_bridge_test_speak", data, wait_sec=8.0)
            self._send_json(pc_res or {"status": "error", "message": "PC Uplink offline."})
            return

        if path == "/api/sentinel/control":
            emit_log("INFO", "SENTINEL", f"Sentinel control: {data.get('action', 'status')}", {"channel": data.get("channel")})
            pc_res = _dispatch_to_pc_and_wait("sentinel_control", data, wait_sec=8.0 if is_render else 5.0)
            if pc_res is not None:
                if "active" in pc_res or "mode" in pc_res:
                    st_copy = dict(pc_res)
                    st_copy["ts"] = time.time()
                    STORE.set_json("paigen:sentinel_status", st_copy, ex=120)
                self._send_json(pc_res)
            else:
                self._send_json(
                    {"status": "error", "pc_online": False, "message": "Home PC offline — power on home server running run_cloud_uplink.bat."},
                    status=503,
                )
            return

        self._send_json({"status": "error", "message": f"Unknown route {path}"}, status=404)


def _cached_sha256_file(path: Path) -> Tuple[str, int]:
    """Computes streaming 64 KB SHA-256 cached by (mtime_ns, size) — zero full-file RAM spikes."""
    st = path.stat()
    key = str(path)
    with _HASH_CACHE_LOCK:
        hit = _FILE_HASH_CACHE.get(key)
        if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            return hit[2], st.st_size
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    hex_val = digest.hexdigest()
    with _HASH_CACHE_LOCK:
        _FILE_HASH_CACHE[key] = (st.st_mtime_ns, st.st_size, hex_val)
    return hex_val, st.st_size


def _get_app_version_manifest() -> Dict[str, Any]:
    """Builds live OTA bundle & native APK version manifest for connected Android clients."""
    ver_path = _REPO_ROOT / "android" / "dist" / "version.json"
    bundle_path = _REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "index.html"
    bp_path = _REPO_ROOT / "android" / "app" / "src" / "main" / "assets" / "paigen_brain_pack.json"
    apk_path = _REPO_ROOT / "android" / "dist" / "PaiGen-AI.apk"

    manifest: Dict[str, Any] = {
        "status": "success",
        "version_code": 5,
        "version_name": "5.0.0",
        "bundle_sha256": "",
        "brain_pack_sha256": "",
        "apk_sha256": "",
        "apk_size": 0,
        "bundle_url": "/api/app/bundle",
        "brain_pack_url": "/api/app/brain_pack",
        "apk_url": "/api/app/apk",
    }
    if ver_path.exists():
        try:
            manifest.update(json.loads(ver_path.read_text(encoding="utf-8-sig")))
        except Exception:
            pass
    # Always compute live cached hashes so index.html, brain pack, and APK edits push immediately over OTA
    if bundle_path.exists():
        manifest["bundle_sha256"], _ = _cached_sha256_file(bundle_path)
    if bp_path.exists():
        manifest["brain_pack_sha256"], _ = _cached_sha256_file(bp_path)
    if apk_path.exists():
        manifest["apk_sha256"], manifest["apk_size"] = _cached_sha256_file(apk_path)
    return manifest


def run_server(host: str = "0.0.0.0", port: Optional[int] = None):
    """Starts continuous multi-threaded HTTP server immediately; warms AI core in background."""
    bind_port = int(port or os.getenv("PORT", "8765"))
    srv = ThreadingHTTPServer((host, bind_port), handler)
    _start_parent_core_async()
    emit_log(
        "INFO",
        "SYSTEM",
        f"PaiGen AI Render Parent Hub started on http://{host}:{bind_port}",
        {
            "runtime": os.getenv("PAIGEN_RUNTIME", "render"),
            "parent_core_warming": not PARENT_CORE_OK,
            "auth": bool(os.getenv("PAIGEN_CLOUD_TOKEN")),
        },
    )
    srv.serve_forever()


if __name__ == "__main__":
    run_server()

"""
PaiGen AI v7.2: Plan -> Analyze -> Learn -> Execute Phone Agent (`phone_agent.py`)
Architect: Arjun Singh

Drives PaiGen's zero-root Android Phone Operator (`PaiGenAccessibilityService`)
AND native Android OS intents (alarms, timers, calendar, deep-link app search,
social message staging) through a disciplined, visible step-by-step workflow:
1. `build_step_plan(goal, screen_state)`: Breaks ANY command into numbered steps
   FIRST (analyzing intent, target app, parameters, missing info, and safety risk).
2. `plan_next_step(goal, screen_state, history)`: Fast deterministic planning (<15ms)
   with local Ollama JSON fallback for unfamiliar screens.
3. Experience Learning (`record_lesson` / `recall_lesson`): Saves verified app
   navigation hints in `data/phone_agent_lessons.json` (strictly separate from
   model weights per v8.0 governance!).
4. Strict MuseSentinel Safety Wall:
   - Never auto-taps Send / Post / Pay / Delete / Uninstall / Transfer.
   - Always pauses at `await_confirm_send` for 1-tap human confirmation.
   - Hard-blocks Bank of Baroda, BoB UPI, DigiLocker, Mirae Asset, and OTP/password screens.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from paigen.brain.muse_flow import MuseFlowEngine, MuseSentinel

logger = logging.getLogger("PaiGen.Brain.PhoneAgent")

_SENSITIVE_APPS = (
    "gpay", "phonepe", "paytm", "bhim", "upi", "bank", "bankofbaroda", "mconnect",
    "digilocker", "mirae", "sbi", "hdfc", "icici", "axis", "kotak", "cred",
    "1password", "bitwarden", "authenticator",
)
_BLOCKED_TAP_TOKENS = (
    "pay ", "pay now", "send money", "confirm payment", "place order",
    "delete account", "factory reset", "uninstall", "transfer money",
    "send otp", "submit payment",
)
_ALLOWED_ACTIONS = frozenset({
    "open_app", "tap_text", "type", "type_text", "scroll", "swipe",
    "nav", "press_back", "press_home",
    "search_youtube", "search_web", "search_app",
    "set_alarm", "set_timer", "calendar_event",
    "compose_message", "stage_comment", "await_confirm_send",
    "ask_user", "clarify", "done", "blocked",
})

_SOCIAL_PLATFORMS = (
    ("whatsapp", "whatsapp"), ("wa ", "whatsapp"),
    ("instagram", "instagram"), ("insta", "instagram"), ("ig ", "instagram"),
    ("linkedin", "linkedin"), ("linkdin", "linkedin"),
    ("telegram", "telegram"), ("discord", "discord"),
    ("messenger", "messenger"), ("reddit", "reddit"),
    ("facebook", "facebook"), ("twitter", "x"),
)
_SEARCH_APPS = (
    ("linkedin", "linkedin"), ("linkdin", "linkedin"),
    ("youtube", "youtube"), ("github", "github"),
    ("instagram", "instagram"), ("reddit", "reddit"),
    ("amazon", "amazon"), ("flipkart", "flipkart"),
    ("maps", "maps"), ("twitter", "x"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    txt = (raw or "").strip()
    if not txt:
        return None
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _is_blocked_tap(target: str) -> bool:
    low = f" {(target or '').strip().lower()} "
    return any(tok in low for tok in _BLOCKED_TAP_TOKENS)


def parse_alarm_time(text: str) -> Optional[Tuple[int, int, str]]:
    """Extracts (hour24, minute, label) from natural English/Hinglish alarm commands."""
    low = (text or "").lower()
    if "alarm" not in low and "wake me" not in low:
        return None
    m = re.search(r"(?:for|at|@)?\s*(\d{1,2})(?::|\s|\.)?(\d{2})?\s*(a\.?m\.?|p\.?m\.?)?", low)
    if not m:
        return None
    hr = int(m.group(1))
    mn = int(m.group(2)) if m.group(2) else 0
    ampm = (m.group(3) or "").replace(".", "")
    if hr > 23 or mn > 59:
        return None
    if ampm == "pm" and hr < 12:
        hr += 12
    elif ampm == "am" and hr == 12:
        hr = 0
    lbl_m = re.search(r"(?:called|labeled|named|for\s+the|label)\s+([a-z0-9 _-]{2,40})$", low)
    label = lbl_m.group(1).strip() if lbl_m else "PaiGen Alarm"
    return hr, mn, label


def parse_timer_seconds(text: str) -> Optional[Tuple[int, str]]:
    """Extracts (seconds, label) from natural timer commands."""
    low = (text or "").lower()
    if "timer" not in low and "countdown" not in low:
        return None
    m = re.search(r"(\d+)\s*(hours|hour|hrs|hr|h|minutes|minute|mins|min|m|seconds|second|secs|sec|s)\b", low)
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2)
    if unit.startswith("h"):
        secs = val * 3600
    elif unit.startswith("m"):
        secs = val * 60
    else:
        secs = val
    tail = low[m.end():].strip()
    lbl_m = re.match(r"^(?:called|for|named|labeled)\s+([a-z0-9 _-]{2,40})$", tail)
    label = lbl_m.group(1).strip() if lbl_m else (tail if re.match(r"^[a-z][a-z0-9 _-]{1,30}$", tail) else "PaiGen Timer")
    return max(1, min(86400, secs)), label


class PhoneLessonStore:
    """Stores verified successful navigation sequences (separate from model weights)."""

    def __init__(self, path: Optional[Path] = None):
        root = Path(__file__).resolve().parents[2]
        self.path = Path(path) if path else root / "data" / "phone_agent_lessons.json"
        self._lock = threading.RLock()

    def _load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def record_lesson(self, goal_pattern: str, steps: List[Dict[str, Any]], app_package: str = "", outcome: str = "ok") -> Dict[str, Any]:
        norm = re.sub(r"\s+", " ", (goal_pattern or "").lower().strip())[:100]
        if not norm:
            return {}
        entry = {
            "pattern": norm,
            "app_package": app_package,
            "steps": steps[:8],
            "outcome": outcome,
            "recorded_at": _utc_now(),
        }
        with self._lock:
            rows = self._load()
            rows = [r for r in rows if r.get("pattern") != norm]
            rows.append(entry)
            rows = rows[-80:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        return entry

    def recall_lesson(self, goal: str) -> Optional[Dict[str, Any]]:
        low = re.sub(r"\s+", " ", (goal or "").lower().strip())
        if not low:
            return None
        with self._lock:
            rows = self._load()
        q_toks = set(re.findall(r"[a-z0-9]+", low))
        best, best_score = None, 0.0
        for r in rows:
            p_toks = set(re.findall(r"[a-z0-9]+", r.get("pattern", "")))
            if not p_toks:
                continue
            ov = len(q_toks & p_toks) / max(1, len(p_toks))
            if ov >= 0.7 and ov > best_score:
                best, best_score = r, ov
        return best


class MusePhoneAgent:
    """Plan -> Analyze -> Learn -> Execute screen-aware planner for vivo V29 5G."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
        llm_caller: Optional[Callable[[List[Dict[str, str]], Dict[str, Any]], str]] = None,
        lesson_store: Optional[PhoneLessonStore] = None,
    ):
        self.model_name = model_name or os.getenv("PAIGEN_CHAT_MODEL", "paigen-ai")
        self.ollama_base_url = (ollama_base_url or os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self._llm_caller = llm_caller
        self.lessons = lesson_store or PhoneLessonStore()

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        opts = {"temperature": 0.08, "top_p": 0.8, "num_predict": 160, "num_ctx": 2048}
        if self._llm_caller is not None:
            return (self._llm_caller(messages, opts) or "").strip()
        eng = MuseFlowEngine(model_name=self.model_name, ollama_base_url=self.ollama_base_url)
        return eng._call_local_llm(messages, opts, timeout=20.0)

    def build_step_plan(
        self,
        goal: str,
        screen_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Breaks a natural-language command into explicit ordered steps FIRST,
        checks Privacy Shield + learned workflows, and flags any approval pause.
        """
        clean = (goal or "").strip()
        low = clean.lower()
        pkg = str((screen_state or {}).get("package", "") or "")
        learned = self.lessons.recall_lesson(clean)

        if not clean:
            return {"ok": False, "goal": "", "steps": [], "reason": "Empty command."}

        verdict = MuseSentinel.inspect_prompt(clean, channel="ARJUN")
        if not verdict.allowed:
            return {"ok": False, "blocked": True, "goal": clean, "steps": [{"step": 1, "action": "blocked", "reason": verdict.reason}]}
        if any(tok in pkg.lower() for tok in _SENSITIVE_APPS):
            return {"ok": False, "blocked": True, "goal": clean, "steps": [{"step": 1, "action": "blocked", "reason": f"Privacy Shield blocked '{pkg}'."}]}
        if any(tok in low for tok in ("bank of baroda", "bob upi", "upi pin", "digilocker", "aadhaar", "mirae")):
            return {"ok": False, "blocked": True, "goal": clean, "steps": [{"step": 1, "action": "blocked", "reason": "Privacy Shield blocks financial/ID apps."}]}

        # 1. Alarm intent (100% native AlarmClock)
        al = parse_alarm_time(clean)
        if al is not None:
            hr, mn, lbl = al
            t_str = f"{hr:02d}:{mn:02d}"
            return {
                "ok": True,
                "goal": clean,
                "category": "alarm",
                "learned_hint": bool(learned),
                "requires_approval": False,
                "steps": [
                    {"step": 1, "action": "set_alarm", "target": t_str, "text": lbl, "reason": f"Set native Clock alarm for {t_str} ({lbl})."},
                    {"step": 2, "action": "done", "target": "", "text": "", "reason": "Verify alarm inside Clock screen."},
                ],
            }

        # 2. Timer intent (100% native AlarmClock)
        tm = parse_timer_seconds(clean)
        if tm is not None:
            secs, lbl = tm
            return {
                "ok": True,
                "goal": clean,
                "category": "timer",
                "learned_hint": bool(learned),
                "requires_approval": False,
                "steps": [
                    {"step": 1, "action": "set_timer", "target": str(secs), "text": lbl, "reason": f"Start native timer for {secs}s ({lbl})."},
                    {"step": 2, "action": "done", "target": "", "text": "", "reason": "Timer active on screen."},
                ],
            }

        # 2b. Pinterest -> MediaStore -> Wallpaper cross-app pipeline
        if "pinterest" in low and any(k in low for k in ("wallpaper", "download", "album", "gallery")):
            topic = re.sub(
                r"\b(?:open|search|on|in|from|pinterest|and|download|best|good|the|it|then|set|as|my|wallpaper|gallery|album|photos?|pics?|pictures?|for|about|please|go\s+to|by\s+going\s+to)\b",
                " ",
                clean,
                flags=re.I,
            )
            topic = re.sub(r"\s+", " ", topic).strip() or "minimalist black wallpaper"
            return {
                "ok": True,
                "goal": clean,
                "category": "pinterest_to_wallpaper",
                "learned_hint": bool(learned),
                "requires_approval": True,
                "steps": [
                    {"step": 1, "action": "search_app", "target": "pinterest", "text": topic, "verify": True, "reason": f"Deep-link Pinterest search for '{topic}'."},
                    {"step": 2, "action": "tap_text", "target": "largest_pin", "text": "", "verify": True, "reason": "Select highest-area portrait pin image."},
                    {"step": 3, "action": "tap_text", "target": "Download image", "text": "", "verify": True, "reason": "Trigger native Pinterest image download."},
                    {"step": 4, "action": "poll_mediastore", "target": "Images", "text": "", "verify": True, "reason": "Verify new non-empty file in MediaStore."},
                    {"step": 5, "action": "set_wallpaper_preview", "target": "wallpaper_system", "text": "", "verify": True, "reason": "Open System Wallpaper preview for confirmation."},
                ],
            }

        # 3. Send / reply message on social app (ALWAYS pauses at final Send for HITL approval!)
        msg_cue = any(k in low for k in ("send message", "message ", "text ", "dm ", "reply to ", "respond to "))
        if msg_cue:
            plat = next((canonical for key, canonical in _SOCIAL_PLATFORMS if key in low), "whatsapp")
            rec_m = re.search(r"(?:to|message|text|dm|reply to|respond to)\s+([a-z][a-z0-9 ._]{1,28}?)(?:\s+on\s+|\s+saying\s+|\s+that\s+|\s*[:,-]|$)", low)
            recipient = re.sub(r"^(?:to|for)\s+", "", rec_m.group(1).strip()).strip() if rec_m else ""
            body_m = re.search(r"(?:saying|that|message\s*[:=])\s+(.+)$", clean, re.I)
            draft = body_m.group(1).strip() if body_m else ""
            if recipient in ("him", "her", "them", "it", "someone", ""):
                return {
                    "ok": True,
                    "goal": clean,
                    "category": "message_clarify",
                    "requires_approval": True,
                    "needs_clarification": True,
                    "steps": [
                        {"step": 1, "action": "clarify", "target": plat, "text": draft, "reason": f"Which exact contact on {plat.title()} should I draft this message for, sir?"},
                    ],
                }
            return {
                "ok": True,
                "goal": clean,
                "category": "social_message",
                "learned_hint": bool(learned),
                "requires_approval": True,
                "steps": [
                    {"step": 1, "action": "compose_message", "target": plat, "text": draft, "recipient": recipient, "reason": f"Open {plat.title()} and stage draft for {recipient} (copied safely)."},
                    {"step": 2, "action": "tap_text", "target": recipient, "text": "", "reason": f"Locate and highlight chat with {recipient}."},
                    {"step": 3, "action": "await_confirm_send", "target": "Send", "text": draft, "reason": "Pause before Send — confirm recipient and message text."},
                ],
            }

        # 4. Open app AND search (LinkedIn, YouTube, GitHub, Instagram, Reddit, Maps, etc.)
        for key, app_id in _SEARCH_APPS:
            if key in low and any(sv in low for sv in ("search", "find", "look up", "about ", "for ")):
                qm = re.search(r"(?:search(?:\s+about|\s+for)?|find|about|for)\s+(.+)$", clean, re.I)
                query = qm.group(1).strip() if qm else ""
                if query:
                    action_name = "search_youtube" if app_id == "youtube" else "search_app"
                    return {
                        "ok": True,
                        "goal": clean,
                        "category": "app_search",
                        "learned_hint": bool(learned),
                        "requires_approval": False,
                        "steps": [
                            {"step": 1, "action": action_name, "target": app_id, "text": query, "reason": f"Open {app_id.title()} and search '{query}'."},
                            {"step": 2, "action": "done", "target": "", "text": "", "reason": "Inspect live results on screen."},
                        ],
                    }

        # 5. Simple app launch
        open_m = re.match(r"^(?:open|launch|start)\s+([a-z0-9 ]{2,24})$", low)
        if open_m:
            app_target = open_m.group(1).strip()
            return {
                "ok": True,
                "goal": clean,
                "category": "open_app",
                "learned_hint": bool(learned),
                "requires_approval": False,
                "steps": [
                    {"step": 1, "action": "open_app", "target": app_target, "text": "", "reason": f"Launch {app_target} on vivo V29."},
                    {"step": 2, "action": "done", "target": "", "text": "", "reason": "App open and ready."},
                ],
            }

        # 6. Fallback learned workflow or closed-loop single step
        return {
            "ok": True,
            "goal": clean,
            "category": "agentic_loop",
            "learned_hint": bool(learned),
            "requires_approval": False,
            "steps": learned["steps"] if learned else [self.plan_next_step(clean, screen_state or {}, [])],
        }

    def _fast_plan(
        self,
        goal: str,
        pkg: str,
        buttons: List[str],
        history: List[str],
    ) -> Optional[Dict[str, Any]]:
        low = goal.lower().strip()
        h_low = " | ".join(history).lower()

        # Alarm / Timer instant native actions
        al = parse_alarm_time(goal)
        if al is not None and "set_alarm" not in h_low:
            hr, mn, lbl = al
            return {"action": "set_alarm", "target": f"{hr:02d}:{mn:02d}", "text": lbl, "reason": f"Set Clock alarm for {hr:02d}:{mn:02d}."}
        tm = parse_timer_seconds(goal)
        if tm is not None and "set_timer" not in h_low:
            secs, lbl = tm
            return {"action": "set_timer", "target": str(secs), "text": lbl, "reason": f"Start timer for {secs}s."}

        # Comment drafting workflow on LinkedIn / X
        if ("comment" in low or "reply" in low) and any(p in low for p in ("linkedin", "x ", "twitter", "this post")):
            target_plat = "x" if ("x " in low or "twitter" in low) else "linkedin"
            if target_plat not in pkg.lower() and "open_app:" not in h_low:
                return {"action": "open_app", "target": target_plat, "text": "", "reason": f"Open {target_plat.upper()} first to read the post."}
            if "stage_comment" not in h_low:
                return {"action": "stage_comment", "target": target_plat, "text": "", "reason": "Read visible post and stage comment draft for approval."}
            return {"action": "done", "target": "", "text": "", "reason": "Comment drafted and staged for your approval."}

        # LinkedIn / GitHub / Instagram / Reddit in-app search
        for key, app_id in _SEARCH_APPS:
            if key in low and any(sv in low for sv in ("search", "about ", "for ")):
                qm = re.search(r"(?:search(?:\s+about|\s+for)?|about|for)\s+(.+)$", goal, re.I)
                if qm and "search_app" not in h_low and "search_youtube" not in h_low:
                    q = qm.group(1).strip()
                    if app_id == "youtube":
                        return {"action": "search_youtube", "target": q, "text": q, "reason": "Launch YouTube search directly."}
                    return {"action": "search_app", "target": app_id, "text": q, "reason": f"Open {app_id.title()} search for '{q}'."}

        # YouTube search goal
        yt_m = re.search(r"youtube.*?(?:for|search|play|watch)\s+(.+)$", low)
        if yt_m and "search_youtube" not in h_low:
            return {"action": "search_youtube", "target": yt_m.group(1).strip(), "text": yt_m.group(1).strip(), "reason": "Launch YouTube search directly."}

        # Web search goal
        web_m = re.search(r"(?:google|search\s+web|search\s+for)\s+(.+)$", low)
        if web_m and "search_web" not in h_low:
            return {"action": "search_web", "target": web_m.group(1).strip(), "text": web_m.group(1).strip(), "reason": "Open web search directly."}

        # Direct scroll / swipe navigation fast path
        scr_m = re.match(r"^(?:scroll|swipe)\s+(up|down|left|right)\b", low)
        if scr_m and "scroll:" not in h_low:
            direction = scr_m.group(1)
            return {"action": "scroll", "target": direction, "text": "", "reason": f"Scroll screen {direction}."}

        # Social message staging + ambiguous recipient disambiguation (NEVER auto-sends!)
        msg_cue = any(k in low for k in ("send message", "message ", "text ", "dm ", "reply to ", "respond to "))
        if msg_cue and "compose_message" not in h_low and "await_confirm_send" not in h_low:
            plat = next((canonical for key, canonical in _SOCIAL_PLATFORMS if key in low), "whatsapp")
            rec_m = re.search(
                r"(?:to|message|text|dm|reply to|respond to)\s+([a-z][a-z0-9 ._]{1,28}?)(?:\s+on\s+|\s+saying\s+|\s+that\s+|\s*[:,-]|$)",
                low,
            )
            recipient = re.sub(r"^(?:to|for)\s+", "", rec_m.group(1).strip()).strip() if rec_m else ""
            body_m = re.search(r"(?:saying|that|message\s*[:=])\s+(.+)$", goal, re.I)
            draft = body_m.group(1).strip() if body_m else ""
            if recipient in ("him", "her", "them", "it", "someone", ""):
                return {
                    "action": "clarify",
                    "target": plat,
                    "text": draft,
                    "reason": f"Which exact contact on {plat.title()} should I draft this message for, sir?",
                }
            return {
                "action": "compose_message",
                "target": plat,
                "recipient": recipient,
                "text": draft,
                "reason": f"Open {plat.title()} and stage draft for {recipient} (paused before Send).",
            }

        # Match visible button directly when goal says "tap/open/click <label>"
        tap_m = re.match(r"^(?:tap|click|press|hit)\s+(.+)$", low)
        if tap_m and buttons:
            wanted = tap_m.group(1).strip()
            if _is_blocked_tap(wanted):
                return {"action": "blocked", "target": wanted, "text": "", "reason": "High-risk button blocked by MuseSentinel."}
            for b in buttons:
                if wanted in b.lower():
                    return {"action": "tap_text", "target": b, "text": "", "reason": f"Matched visible button '{b}'."}
        return None

    def plan_next_step(
        self,
        goal: str,
        screen_state: Dict[str, Any],
        history: Optional[List[str]] = None,
        ui_changed: bool = True,
        recovery_hint: str = "",
    ) -> Dict[str, Any]:
        """Returns the single safest next action grounded strictly in the live phone screen."""
        clean_goal = (goal or "").strip()
        if not clean_goal:
            return {"action": "done", "target": "", "text": "", "reason": "Empty goal."}

        # 1. MuseSentinel prompt guard
        verdict = MuseSentinel.inspect_prompt(clean_goal, channel="ARJUN")
        if not verdict.allowed:
            return {"action": "blocked", "target": "", "text": "", "reason": verdict.reason}

        pkg = str((screen_state or {}).get("package", "") or "")
        if any(tok in pkg.lower() for tok in _SENSITIVE_APPS):
            return {"action": "blocked", "target": "", "text": "", "reason": f"Privacy shield blocked automated control on '{pkg}'."}

        texts = [str(t)[:90] for t in ((screen_state or {}).get("texts") or (screen_state or {}).get("visible_texts") or [])[:16]]
        buttons = [str(b)[:60] for b in ((screen_state or {}).get("buttons") or (screen_state or {}).get("visible_buttons") or [])[:18]]
        hist = [str(h)[:100] for h in (history or [])[-12:]]

        # 2. Sub-15ms deterministic fast path (skip when recovering from unchanged screen)
        if not recovery_hint:
            fast = self._fast_plan(clean_goal, pkg, buttons, hist)
            if fast is not None:
                return fast

        # 3. Local Ollama structured decision (prefers specialist `paigen-hover-v13:latest` prompt schema)
        sys_prompt = (
            "You are PaiGen AI Phone Hover Controller v13, Arjun Singh's verified Android screen-task agent on vivo V29 5G. "
            "Observe `goal`, `screen_state`, `history`, and `ui_changed`. Respond ONLY with ONE raw JSON object: "
            '{"action":"...","target":"...","text":"...","reason":"..."}. '
            "Allowed actions: open_app, tap_text, type_text, scroll, swipe, press_back, press_home, search_app, "
            "search_youtube, search_web, set_alarm, set_timer, compose_message, stage_comment, ask_user, blocked, done. "
            "Always prefer exact visible button labels with `tap_text` (never invent `:id/`). "
            "Keep working step-by-step until the goal is visibly complete on screen; recover if stuck (scroll/back/alt button); "
            "hard-block banking/UPI/DigiLocker/Mirae/OTP screens; pause for Admin approval before Send/Post/Delete/Pay."
        )
        user_obj: Dict[str, Any] = {
            "goal": clean_goal,
            "screen_state": {"package": pkg, "visible_buttons": buttons, "visible_texts": texts[:12]},
            "ui_changed": bool(ui_changed),
            "history": hist,
        }
        if recovery_hint:
            user_obj["recovery_hint"] = str(recovery_hint)[:240]
        user_payload = json.dumps(user_obj, ensure_ascii=False)
        try:
            raw = self._call_llm([{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_payload}])
            parsed = _extract_json_obj(raw)
        except Exception as exc:
            logger.debug("MusePhoneAgent LLM step failed: %s", exc)
            parsed = None

        if not parsed:
            return {"action": "done", "target": "", "text": "", "reason": "Local planner unavailable or finished."}

        act = str(parsed.get("action", "done")).strip().lower()
        target = str(parsed.get("target", "") or "").strip()[:120]
        text = str(parsed.get("text", "") or "").strip()[:300]
        reason = str(parsed.get("reason", "") or "").strip()[:160]

        if act not in _ALLOWED_ACTIONS:
            act = "done"

        if act == "tap_text" and _is_blocked_tap(target):
            return {"action": "blocked", "target": target, "text": "", "reason": "Blocked high-risk tap by MuseSentinel."}
        if act in ("open_app", "tap_text", "type", "type_text"):
            act_v = MuseSentinel.inspect_action(act, f"{target} {text}", channel="ARJUN")
            if not act_v.allowed:
                return {"action": "blocked", "target": target, "text": "", "reason": act_v.reason}

        return {"action": act, "target": target, "text": text, "reason": reason}

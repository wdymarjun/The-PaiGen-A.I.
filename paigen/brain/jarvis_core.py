"""
PaiGen AI v6.8: Tony Stark J.A.R.V.I.S. Duplex Core (`jarvis_core.py`)
Architect: Arjun Singh

Elevates listening, pre-execution understanding, instant spoken acknowledgements,
follow-up pronoun resolution, and proactive social + project maintenance into
one cohesive executive brain layer:
1. `normalize_speech(text)`: Cleans STT artifacts ("link din" -> "linkedin",
   "g cmob" -> "gcmob", "you tube" -> "youtube", wake-word & filler stripping).
2. `understand_intent(text, state)`: Sub-5ms pre-flight analysis returning:
   - `domain`, `risk`, `confidence`, `needs_clarification`, `clarifying_question`
   - `jarvis_ack`: crisp, natural British-poised spoken pre-acknowledgement
   - `normalized_command` with follow-up pronoun resolution ("approve it", "type it")
3. `run_executive_pulse(owner_hub, repo_path)`: Live read-only maintenance sweep
   across Arjun's git projects AND social/task approval queue, summarized in one
   sharp J.A.R.V.I.S. status report (spoken + text).

Safety Contract:
- Zero auto-posting, zero unapproved git push/edits, zero banking/UPI/DigiLocker access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

_STT_FIXES = (
    (re.compile(r"\blink\s*din\b|\blinked\s+in\b", re.I), "linkedin"),
    (re.compile(r"\bgit\s+hub\b", re.I), "github"),
    (re.compile(r"\byou\s+tube\b", re.I), "youtube"),
    (re.compile(r"\bg\s+c\s*mob\b|\bg\s+cmob\b", re.I), "gcmob"),
    (re.compile(r"\bwhats\s+app\b", re.I), "whatsapp"),
    (re.compile(r"\bchat\s+gpt\b|\bchat\s+g\s*p\s*t\b", re.I), "chatgpt"),
    (re.compile(r"\binsta\s+gram\b", re.I), "instagram"),
    (re.compile(r"\bpai\s*gen\b|\bpie\s+gen\b|\bby\s+gen\b", re.I), "paigen"),
    (re.compile(r"\bdigi\s+locker\b", re.I), "digilocker"),
    (re.compile(r"\bblue\s+tooth\b", re.I), "bluetooth"),
    (re.compile(r"\bwi\s+fi\b", re.I), "wifi"),
    (re.compile(r"\bun\s+stop\b", re.I), "unstop"),
    (re.compile(r"\bd\s+s\s+a\b", re.I), "dsa"),
    (re.compile(r"\ba\s+p\s+m\b", re.I), "apm"),
    (re.compile(r"\br\s+t\s+u\b", re.I), "rtu"),
    (re.compile(r"\bmy\s+pending\s+(?:posts?|drafts?|stuff)\b", re.I), "pending approvals"),
    (re.compile(r"\bcheck\s+my\s+work\b", re.I), "executive pulse"),
    (re.compile(r"\bwhat(?:'s| is)\s+pending\b", re.I), "pending approvals"),
    (re.compile(r"\bmaintain\s+everything\b", re.I), "executive pulse"),
)

_WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay|yo|hello)\s+)?(?:jarvis|paigen|buddy|bro|boss|sir)[,:\s]+",
    re.I,
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:can\s+you|could\s+you|would\s+you|please|kindly|just|quickly)\s+",
    re.I,
)
_FILLER_RE = re.compile(r"\b(?:um+|uh+|er+|hmm+)\b\s*", re.I)

_SENSITIVE_TERMS = (
    "bank of baroda", "bankofbaroda", "mconnect", "bob upi", "upi pin",
    "digilocker", "aadhaar", "aadhar", "mirae", "otp", "cvv", "password",
    "factory reset", "wipe phone", "format c:", "rm -rf", "delete account",
)

_ACK_ROTATION = {
    "phone_control": itertools.cycle((
        "Right away, sir.",
        "As you wish, sir.",
        "Attending to that now, sir.",
    )),
    "pc_control": itertools.cycle((
        "Routing to your workstation, sir.",
        "Executing on your laptop momentarily, sir.",
        "At once, sir — dispatching to your PC.",
    )),
    "social_life": itertools.cycle((
        "As you wish, sir — staging the draft safely for your review.",
        "Understood, sir. Preparing your draft; nothing publishes without approval.",
        "Right away, sir — awaiting your final authorization.",
    )),
    "project_maintenance": itertools.cycle((
        "Running diagnostics across your repository and queue, sir.",
        "Inspecting commits and open priorities now, sir.",
        "All telemetry incoming, sir — compiling your brief.",
    )),
    "coding_coaching": itertools.cycle((
        "Preparing a sharp engineering drill, sir.",
        "Very well, sir. Senior review mode engaged.",
    )),
    "agent_goal": itertools.cycle((
        "Taking the controls, sir — I shall report each step.",
        "Initiating closed-loop operator now, sir.",
    )),
    "conversation": itertools.cycle((
        "One moment, sir.",
        "Checking that now, sir.",
        "Right away, sir.",
    )),
}
_ACK_ROTATION_HI = {
    "phone_control": itertools.cycle((
        "जी सर, अभी कार्यवाही कर रहा हूँ।",
        "बिल्कुल, सर। तुरंत खोल रहा हूँ।",
    )),
    "pc_control": itertools.cycle((
        "जी सर, आपके लैपटॉप पर निर्देश भेज रहा हूँ।",
        "तत्काल, सर — सिस्टम पर प्रक्रिया शुरू हो रही है।",
    )),
    "social_life": itertools.cycle((
        "जी सर, ड्राफ्ट तैयार कर रहा हूँ — आपकी अनुमति के बिना कुछ भी प्रकाशित नहीं होगा।",
        "बिल्कुल, सर। सुरक्षित ड्राफ्ट आपके अवलोकन हेतु तैयार है।",
    )),
    "project_maintenance": itertools.cycle((
        "जी सर, आपके प्रोजेक्ट्स और कार्य-सूची की जांच कर रहा हूँ।",
        "तुरंत, सर — सभी सिस्टम की रिपोर्ट तैयार कर रहा हूँ।",
    )),
    "conversation": itertools.cycle((
        "जी सर, एक क्षण।",
        "बिल्कुल, सर। जांच जारी है।",
    )),
}
_ACK_LOCK = threading.Lock()


def _next_ack(domain: str, text_hint: str = "") -> str:
    is_hi = any("\u0900" <= ch <= "\u097F" for ch in (text_hint or ""))
    with _ACK_LOCK:
        if is_hi:
            cyc_hi = _ACK_ROTATION_HI.get(domain) or _ACK_ROTATION_HI["conversation"]
            return next(cyc_hi)
        cyc = _ACK_ROTATION.get(domain) or _ACK_ROTATION["conversation"]
        return next(cyc)


def normalize_speech(raw_text: str) -> str:
    """Cleans STT quirks, wake prefixes, filler sounds, and polite wrappers."""
    txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not txt:
        return ""
    txt = _FILLER_RE.sub("", txt).strip()
    for pat, repl in _STT_FIXES:
        txt = pat.sub(repl, txt)
    txt = _WAKE_PREFIX_RE.sub("", txt).strip()
    txt = _POLITE_PREFIX_RE.sub("", txt).strip()
    # Strip trailing filler "please"
    txt = re.sub(r"\s+please[.!?]*$", "", txt, flags=re.I).strip()
    return re.sub(r"\s+", " ", txt).strip()


@dataclass
class JarvisSessionState:
    last_app: str = ""
    last_draft_id: Optional[int] = None
    last_task_id: Optional[int] = None
    last_domain: str = "conversation"
    last_updated_ts: float = field(default_factory=time.time)

    def resolve_pronouns(self, text: str) -> str:
        low = text.lower().strip()
        if self.last_draft_id is not None:
            if low in ("approve it", "approve that", "approve draft", "looks good approve"):
                return f"approve draft {self.last_draft_id}"
            if low in ("reject it", "reject that", "discard it", "skip it"):
                return f"reject draft {self.last_draft_id}"
            if low in ("type it", "type that", "type comment", "type the comment"):
                return f"type draft {self.last_draft_id}"
            if low in ("publish it", "post it", "publish draft"):
                return f"publish draft {self.last_draft_id}"
        if self.last_task_id is not None and low in ("complete it", "mark it done", "finish it", "done"):
            return f"complete task {self.last_task_id}"
        if self.last_app and low in ("close it", "scroll it"):
            return f"scroll down" if "scroll" in low else text
        return text


class JarvisCore:
    """Unified pre-execution understanding, J.A.R.V.I.S. pre-acks, and executive pulse."""

    _instance: Optional["JarvisCore"] = None
    _inst_lock = threading.Lock()

    def __init__(self):
        self.state = JarvisSessionState()
        self._lock = threading.RLock()

    @classmethod
    def get_instance(cls) -> "JarvisCore":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def understand_intent(self, raw_text: str) -> Dict[str, Any]:
        """Fast (<5ms) pre-flight understanding BEFORE executing any command or LLM call."""
        cleaned = normalize_speech(raw_text)
        if not cleaned:
            return {
                "raw": raw_text or "",
                "normalized_command": "",
                "domain": "conversation",
                "risk": "safe",
                "confidence": 0.0,
                "needs_clarification": True,
                "clarifying_question": "I didn't catch that, sir. What would you like me to handle?",
                "jarvis_ack": "",
                "should_speak_ack": False,
            }

        with self._lock:
            resolved = self.state.resolve_pronouns(cleaned)
        low = resolved.lower()

        # 1. Hard Privacy / Destructive Shield
        if any(term in low for term in _SENSITIVE_TERMS):
            return {
                "raw": raw_text,
                "normalized_command": resolved,
                "domain": "high_risk",
                "risk": "blocked",
                "confidence": 0.99,
                "needs_clarification": False,
                "clarifying_question": "",
                "jarvis_ack": "Blocked by Privacy Shield, sir — I do not touch financial, DigiLocker, OTP, or destructive actions.",
                "should_speak_ack": True,
            }

        # 2. Ambiguous / Vague Commands -> Ask ONE crisp clarifying question before acting!
        vague_map = {
            "send it": "Which recipient and platform should I stage that message for, sir?",
            "message him": "Who should I draft that message for, and what should it say, sir?",
            "message her": "Who should I draft that message for, and what should it say, sir?",
            "text him": "Which contact and message should I draft, sir?",
            "post it": "Which draft number should I mark ready or publish, sir? (Say `approve draft <id>` first.)",
            "comment on it": "Shall I inspect the visible LinkedIn or X post on screen and stage a comment draft for approval, sir?",
            "open that": "Which app or site should I open, sir?",
            "fix it": "Which file, error, or project issue would you like me to inspect first, sir?",
        }
        if low in vague_map:
            return {
                "raw": raw_text,
                "normalized_command": resolved,
                "domain": "clarification",
                "risk": "safe",
                "confidence": 0.40,
                "needs_clarification": True,
                "clarifying_question": vague_map[low],
                "jarvis_ack": vague_map[low],
                "should_speak_ack": True,
            }

        # 3. Domain Routing & Pre-Flight Spoken Ack
        domain = "conversation"
        risk = "safe"
        confidence = 0.72
        should_ack = True

        if re.match(r"^(?:phone\s+)?agent\s*:", low):
            domain, confidence = "agent_goal", 0.96
        elif re.search(r"\b(pulse|status\s+report|executive\s+brief|morning\s+brief|daily\s+brief|evening\s+wrap|maintain\s+my\s+projects|check\s+everything|what'?s\s+on\s+my\s+plate)\b", low):
            domain, confidence = "project_maintenance", 0.95
        elif re.search(r"\b(git\s+digest|recent\s+commits|build\s+in\s+public|repo\s+status|git\s+status)\b", low):
            domain, confidence = "project_maintenance", 0.94
        elif re.search(r"\b(linkedin|tweet|\bx\s+post\b|\bx\s+thread\b|comment\s+on|draft\s+(?:a\s+|an\s+)?(?:post|comment|email|whatsapp|reply)|approve\s+draft|reject\s+draft|publish\s+draft|type\s+draft|pending\s+approval)\b", low):
            domain, confidence = "social_life", 0.93
            if any(w in low for w in ("publish", "post draft", "send email", "send whatsapp")):
                risk = "approval_required"
        elif re.search(r"\b(daily\s+drill|dsa\s+drill|apm\s+case|product\s+case|coach\s+me|review\s+(?:this\s+)?code|study\s+plan)\b", low):
            domain, confidence = "coding_coaching", 0.92
        elif re.search(r"\b(?:on|in)\s+(?:my\s+)?(?:pc|laptop|computer)\b", low):
            domain, confidence = "pc_control", 0.92
        elif re.match(r"^(?:open|launch|search|google|scroll|swipe|tap|click|press|type|read\s+screen|go\s+back|go\s+home|recent|flashlight|torch|volume|mute|unmute)\b", low):
            domain, confidence = "phone_control", 0.90
        elif len(low.split()) <= 4 and re.match(r"^(?:hi|hello|hey|thanks|thank\s+you|good\s+morning|good\s+night)\b", low):
            domain, confidence, should_ack = "conversation", 0.95, False

        ack = _next_ack(domain, text_hint=raw_text) if should_ack else ""
        # Update short-term session continuity
        with self._lock:
            self.state.last_domain = domain
            self.state.last_updated_ts = time.time()
            m_app = re.match(r"^(?:open|launch)\s+([a-z0-9]+)$", low)
            if m_app:
                self.state.last_app = m_app.group(1)

        return {
            "raw": raw_text,
            "normalized_command": resolved,
            "domain": domain,
            "risk": risk,
            "confidence": confidence,
            "needs_clarification": False,
            "clarifying_question": "",
            "jarvis_ack": ack,
            "should_speak_ack": should_ack,
        }

    def record_context(self, *, draft_id: Optional[int] = None, task_id: Optional[int] = None, app: Optional[str] = None) -> None:
        with self._lock:
            if draft_id is not None:
                self.state.last_draft_id = int(draft_id)
            if task_id is not None:
                self.state.last_task_id = int(task_id)
            if app:
                self.state.last_app = str(app).strip().lower()
            self.state.last_updated_ts = time.time()

    def run_executive_pulse(
        self,
        owner_hub: Optional[Any] = None,
        repo_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Read-only J.A.R.V.I.S. executive maintenance sweep across BOTH
        Arjun's active engineering projects (git) AND social/task queue (`OwnerHub`).
        """
        root = Path(repo_path) if repo_path else Path(__file__).resolve().parents[2]
        if owner_hub is None:
            from paigen.brain.owner_hub import OwnerHub
            owner_hub = OwnerHub.get_instance()

        # 1. Projects health (git branch, dirty count, latest commits)
        git_branch = "unknown"
        dirty_count = 0
        recent_commits: List[str] = []
        if (root / ".git").exists():
            try:
                br = subprocess.run(["git", "--no-pager", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=6)
                git_branch = br.stdout.strip() or "main"
                st = subprocess.run(["git", "--no-pager", "status", "--short"], cwd=str(root), capture_output=True, text=True, timeout=6)
                dirty_lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
                dirty_count = len(dirty_lines)
                lg = subprocess.run(["git", "--no-pager", "log", "-3", "--pretty=format:%h %s"], cwd=str(root), capture_output=True, text=True, timeout=6)
                recent_commits = [ln.strip() for ln in lg.stdout.splitlines() if ln.strip()]
            except Exception:
                pass

        # 2. Social life, tasks & wellness (`OwnerHub`)
        brief = owner_hub.generate_briefing(period="executive")
        counts = brief["counts"]

        # 3. Crisp spoken J.A.R.V.I.S. summary + rich text breakdown
        hour = time.localtime().tm_hour
        salutation = "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")
        spoken_parts = [f"{salutation}, sir."]
        if counts["high_priority"] > 0:
            spoken_parts.append(f"You have {counts['high_priority']} high-priority task(s) open out of {counts['open_tasks']} total.")
        elif counts["open_tasks"] > 0:
            spoken_parts.append(f"You have {counts['open_tasks']} open task(s).")
        else:
            spoken_parts.append("Your task list is completely clear.")

        if counts["pending_approvals"] > 0:
            spoken_parts.append(f"{counts['pending_approvals']} social draft(s) are waiting for your approval.")
        else:
            spoken_parts.append("Zero social drafts pending sign-off.")

        dirty_note = f"{dirty_count} uncommitted file(s)" if dirty_count else "working tree clean"
        spoken_parts.append(f"Your {git_branch} branch has {dirty_note}.")
        spoken_summary = " ".join(spoken_parts)

        lines = [
            f"**J.A.R.V.I.S. Executive Pulse — {salutation}, Arjun**",
            f"\n**Projects (`{root.name}` • `{git_branch}`):** {dirty_note}",
        ]
        for c in recent_commits[:3]:
            lines.append(f"- `{c}`")
        lines.append(
            f"\n**Life & Social Queue:** {counts['open_tasks']} open task(s) "
            f"({counts['high_priority']} high/critical) • {counts['upcoming_schedule']} schedule block(s) • "
            f"{counts['pending_approvals']} social draft(s) awaiting approval • {counts['approved_ready']} approved ready."
        )
        lines.append("\n**Suggested Next Move:** Say `build in public` to turn your latest commits into a LinkedIn draft, `daily drill` for your DSA/APM rep, or `pending approvals` to clear your social queue.")

        # Proactive single highest-leverage next action (Stark J.A.R.V.I.S. prioritization)
        recommendations: List[str] = []
        if counts["pending_approvals"] > 0:
            recommendations.append(f"Review {counts['pending_approvals']} pending social draft(s) (`pending approvals`).")
        if counts["high_priority"] > 0:
            recommendations.append(f"Close {counts['high_priority']} high-priority work task(s) first (`my tasks`).")
        if dirty_count > 0:
            recommendations.append(f"Inspect {dirty_count} uncommitted file(s) on `{git_branch}` (`git digest`).")
        if not recommendations:
            recommendations.append("Clean slate — run `build in public` or `daily drill` to compound momentum.")

        spoken_summary = " ".join(spoken_parts) + " " + recommendations[0].replace("`", "")
        lines.append("\n**Priority Action:** " + recommendations[0])
        if len(recommendations) > 1:
            for rec in recommendations[1:]:
                lines.append(f"- {rec}")

        return {
            "status": "success",
            "spoken_summary": spoken_summary,
            "text": "\n".join(lines),
            "recommendations": recommendations,
            "project": {
                "repo": root.name,
                "branch": git_branch,
                "dirty_count": dirty_count,
                "recent_commits": recent_commits,
            },
            "life_counts": counts,
        }

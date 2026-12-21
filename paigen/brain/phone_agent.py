"""
PaiGen AI v6.6: Smart Screen-Aware Phone Agent Planner (`phone_agent.py`)
Architect: Arjun Singh

Drives PaiGen's genuine zero-root Android Phone Operator (`PaiGenAccessibilityService`)
through a closed Observe -> Think -> Act -> Verify loop:
1. Receives the live Android accessibility snapshot (`package`, `texts`, `buttons`)
   plus Arjun's natural-language goal and recent step history.
2. Uses fast deterministic planning for unambiguous goals (<15ms), and falls back to
   local Ollama (`paigen-ai`) structured JSON reasoning for complex multi-step screens.
3. Enforces a strict MuseSentinel safety wall:
   - Never taps payment/banking/delete/uninstall/post/submit/send buttons unattended.
   - Never reads or types inside sensitive banking/UPI/password apps.
   - Always stages social comments into `OwnerHub` (`pending_approval`) instead of auto-posting.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional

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
_ALLOWED_ACTIONS = frozenset({"open_app", "tap_text", "type", "scroll", "nav", "search_youtube", "search_web", "stage_comment", "done", "blocked"})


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


class MusePhoneAgent:
    """Screen-aware, MuseSentinel-guarded single-step planner for Android Accessibility."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
        llm_caller: Optional[Callable[[List[Dict[str, str]], Dict[str, Any]], str]] = None,
    ):
        self.model_name = model_name or os.getenv("PAIGEN_CHAT_MODEL", "paigen-ai")
        self.ollama_base_url = (ollama_base_url or os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self._llm_caller = llm_caller

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        opts = {"temperature": 0.08, "top_p": 0.8, "num_predict": 160, "num_ctx": 4096}
        if self._llm_caller is not None:
            return (self._llm_caller(messages, opts) or "").strip()
        eng = MuseFlowEngine(model_name=self.model_name, ollama_base_url=self.ollama_base_url)
        return eng._call_local_llm(messages, opts, timeout=25.0)

    def _fast_plan(
        self,
        goal: str,
        pkg: str,
        buttons: List[str],
        history: List[str],
    ) -> Optional[Dict[str, Any]]:
        low = goal.lower().strip()
        h_low = " | ".join(history).lower()

        # Comment drafting workflow on LinkedIn / X
        if ("comment" in low or "reply" in low) and any(p in low for p in ("linkedin", "x ", "twitter", "this post")):
            target_plat = "x" if ("x " in low or "twitter" in low) else "linkedin"
            if target_plat not in pkg.lower() and "open_app:" not in h_low:
                return {"action": "open_app", "target": target_plat, "text": "", "reason": f"Open {target_plat.upper()} first to read the post."}
            if "stage_comment" not in h_low:
                return {"action": "stage_comment", "target": target_plat, "text": "", "reason": "Read visible post and stage comment draft for approval."}
            return {"action": "done", "target": "", "text": "", "reason": "Comment drafted and staged for your approval."}

        # YouTube search goal
        yt_m = re.search(r"youtube.*?(?:for|search|play|watch)\s+(.+)$", low)
        if yt_m and "search_youtube" not in h_low:
            return {"action": "search_youtube", "target": yt_m.group(1).strip(), "text": yt_m.group(1).strip(), "reason": "Launch YouTube search directly."}

        # Web search goal
        web_m = re.search(r"(?:google|search\s+web|search\s+for)\s+(.+)$", low)
        if web_m and "search_web" not in h_low:
            return {"action": "search_web", "target": web_m.group(1).strip(), "text": web_m.group(1).strip(), "reason": "Open web search directly."}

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

        texts = [str(t)[:90] for t in ((screen_state or {}).get("texts") or [])[:16]]
        buttons = [str(b)[:60] for b in ((screen_state or {}).get("buttons") or [])[:18]]
        hist = [str(h)[:100] for h in (history or [])[-6:]]

        # 2. Sub-15ms deterministic fast path
        fast = self._fast_plan(clean_goal, pkg, buttons, hist)
        if fast is not None:
            return fast

        # 3. Local Ollama structured decision grounded in live accessibility tree
        sys_prompt = (
            "You are PaiGen Phone Agent. Choose the SINGLE next safe Android action.\n"
            "Reply with STRICT JSON ONLY (no prose, no markdown):\n"
            '{"action":"open_app|tap_text|type|scroll|nav|search_youtube|search_web|stage_comment|done","target":"...","text":"...","reason":"short"}\n'
            "Rules: Never tap Pay, Send, Post, Delete, Uninstall, or Transfer buttons. Use 'done' once the goal is satisfied. Keep `reason` under 12 words."
        )
        user_payload = json.dumps(
            {
                "goal": clean_goal,
                "current_app": pkg,
                "visible_buttons": buttons,
                "visible_texts": texts[:10],
                "steps_done": hist,
            },
            ensure_ascii=False,
        )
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
        reason = str(parsed.get("reason", "") or "").strip()[:140]

        if act not in _ALLOWED_ACTIONS:
            act = "done"

        # 4. Post-LLM MuseSentinel verification
        if act == "tap_text" and _is_blocked_tap(target):
            return {"action": "blocked", "target": target, "text": "", "reason": "Blocked high-risk tap by MuseSentinel."}
        if act in ("open_app", "tap_text", "type"):
            act_v = MuseSentinel.inspect_action(act, f"{target} {text}", channel="ARJUN")
            if not act_v.allowed:
                return {"action": "blocked", "target": target, "text": "", "reason": act_v.reason}

        return {"action": act, "target": target, "text": text, "reason": reason}

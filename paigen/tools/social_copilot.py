"""
PaiGen AI Tool: Muse Social Screen Copilot (`social_copilot.py`)
Safe, human-in-the-loop autonomous screen navigation, post inspection, comment drafting,
and approved typing for LinkedIn, X/Twitter, and web feeds.

Safety Contract (MuseSentinel HITL — non-negotiable):
- CAN: Switch/focus browser windows cleanly (`LinkedIn`, `X`, `Chrome`, `Edge`),
       hover smoothly to inspect visible posts on screen, read visible post content,
       and draft sharp comments in Arjun's Senior SWE / Google Staff PM voice.
- CAN (after explicit owner approval ONLY): Type an **approved** draft into the currently
       focused comment box using Win32 Unicode `SendInput` (zero clipboard wipe).
- NEVER: Auto-click Post/Submit/Comment/Send or run unattended spam-comment bots
         (protects Arjun's accounts from bans and prevents accidental public posts).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("PaiGen.Tools.SocialCopilot")

_PLATFORM_WINDOW_HINTS = {
    "linkedin": ("linkedin", "chrome", "edge", "brave"),
    "x": ("x.com", "twitter", "chrome", "edge", "brave"),
    "instagram": ("instagram", "chrome", "edge", "brave"),
}


class MuseSocialCopilot:
    """Coordinates safe hover, screen switch, post read, comment staging, and approved typing."""

    @staticmethod
    def focus_social_window(platform: str = "linkedin", hover_center: bool = True) -> Dict[str, Any]:
        """Switches focus cleanly to the browser window showing the target social platform."""
        plat = (platform or "linkedin").lower().strip()
        if plat == "twitter":
            plat = "x"
        hints = _PLATFORM_WINDOW_HINTS.get(plat, ("chrome", "edge"))
        try:
            from paigen.senses.desktop_controller import DesktopController
            for hint in hints:
                hwnd = DesktopController.find_window_by_title(hint)
                if hwnd:
                    ok = DesktopController.focus_window_safely(hwnd, center_mouse=hover_center)
                    if ok:
                        return {"ok": True, "platform": plat, "window_hint": hint, "hwnd": int(hwnd)}
            return {"ok": False, "platform": plat, "error": f"No open {plat.upper()} or browser window found."}
        except Exception as exc:
            return {"ok": False, "platform": plat, "error": str(exc)}

    @classmethod
    def inspect_and_draft_comment(
        cls,
        platform: str,
        owner_hub: Any,
        llm_caller: Optional[Callable[[Any, Dict[str, Any]], str]] = None,
        switch_screen: bool = True,
        post_context_override: str = "",
    ) -> Dict[str, Any]:
        """
        1. Optionally switches focus to the LinkedIn/X window (`hover_center=True`).
        2. Reads the visible post on screen (via `DesktopController.analyze_live_screen`).
        3. Drafts a sharp, authentic comment in Arjun's voice & stages it in `OwnerHub`
           as `pending_approval` — NEVER auto-submits!
        """
        plat = "x" if (platform or "").lower().strip() in ("twitter", "tweet", "x") else "linkedin"
        win_info: Dict[str, Any] = {"ok": False, "skipped": not switch_screen}
        if switch_screen:
            win_info = cls.focus_social_window(plat, hover_center=True)

        post_text = (post_context_override or "").strip()
        if not post_text:
            try:
                from paigen.senses.desktop_controller import DesktopController
                post_text = DesktopController.analyze_live_screen(
                    f"Extract the main visible {plat.upper()} post text and author topic briefly (2-4 sentences). Do not invent unseen text."
                )
            except Exception as exc:
                return {"ok": False, "error": f"Could not inspect screen: {exc}", "window": win_info}

        comment_platform = "x_reply" if plat == "x" else "linkedin_comment"
        brief = (
            f"Write a sharp, thoughtful, 1-2 sentence human comment replying to this {plat.upper()} post "
            f"(no generic praise like 'Great post!', add real engineering or product insight): {post_text[:700]}"
        )
        draft = owner_hub.draft_social_post(
            platform=comment_platform,
            topic=brief,
            llm_caller=llm_caller,
        )
        return {
            "ok": True,
            "platform": comment_platform,
            "window": win_info,
            "screen_excerpt": post_text[:400],
            "draft": draft,
            "auto_submitted": False,
        }

    @staticmethod
    def type_approved_draft(
        draft: Dict[str, Any],
        *,
        auto_submit: bool = False,
        typer_fn: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, Any]:
        """
        Types an EXPLICITLY APPROVED comment/post into the focused input box WITHOUT pressing Enter/Post.
        Hard-blocks unapproved drafts AND hard-blocks `auto_submit=True` for account safety.
        """
        if auto_submit:
            return {
                "ok": False,
                "status": "blocked_auto_submit",
                "error": "MuseSentinel hard-blocks unattended auto-submit/posting. Review the typed text and hit Post yourself.",
            }
        status = str((draft or {}).get("status", ""))
        if status != "approved_ready":
            return {
                "ok": False,
                "status": "approval_required",
                "error": f"Draft #{(draft or {}).get('id')} has status '{status}'. Run `approve draft <id>` first.",
            }
        body = str((draft or {}).get("body", "")).strip()
        if not body:
            return {"ok": False, "status": "empty", "error": "Approved draft body is empty."}

        if typer_fn is not None:
            ok = bool(typer_fn(body))
            return {
                "ok": ok,
                "status": "typed_awaiting_manual_submit" if ok else "type_failed",
                "draft_id": draft.get("id"),
                "auto_submitted": False,
                "chars_typed": len(body) if ok else 0,
            }

        try:
            from paigen.mobile.remote_control import Win32InputEngine
            res = Win32InputEngine.type_unicode(body)
            ok = res.get("status") == "success" if isinstance(res, dict) else bool(res)
            return {
                "ok": ok,
                "status": "typed_awaiting_manual_submit" if ok else "type_failed",
                "draft_id": draft.get("id"),
                "auto_submitted": False,
                "chars_typed": len(body) if ok else 0,
                "details": res,
            }
        except Exception as exc:
            return {"ok": False, "status": "type_error", "error": str(exc)}

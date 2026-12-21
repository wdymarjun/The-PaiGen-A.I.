"""
PaiGen AI Tool: Official LinkedIn Posts API Publisher (`linkedin_publisher.py`)
Publishes ONLY via LinkedIn's official OAuth 2.0 REST API (`POST /rest/posts`).
Zero scraping, zero password storage, ZERO auto-posting without explicit HITL approval.

Required optional env vars (set in `.env` when you want live publishing):
- `LINKEDIN_ACCESS_TOKEN`: OAuth 2.0 token with `w_member_social` scope
- `LINKEDIN_PERSON_URN`: e.g., `urn:li:person:XXXXXXXX`
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
import urllib.error
import urllib.parse
import urllib.request

LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = os.getenv("LINKEDIN_API_VERSION", "202501")


class LinkedInPublisher:
    """Strict HITL-gated official LinkedIn Posts API connector."""

    def __init__(
        self,
        access_token: Optional[str] = None,
        person_urn: Optional[str] = None,
    ):
        self.access_token = (access_token if access_token is not None else os.getenv("LINKEDIN_ACCESS_TOKEN", "")).strip()
        self.person_urn = (person_urn if person_urn is not None else os.getenv("LINKEDIN_PERSON_URN", "")).strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.access_token and self.person_urn.startswith("urn:li:person:"))

    @staticmethod
    def build_compose_url(text: str) -> str:
        return f"https://www.linkedin.com/feed/?shareActive=true&text={urllib.parse.quote((text or '')[:2800], safe='')}"

    def publish_post(
        self,
        text: str,
        *,
        hitl_approved: bool = False,
        visibility: str = "PUBLIC",
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Publishes a post via LinkedIn's official Posts API.
        - Hard-refuses unless `hitl_approved=True` (MuseSentinel HITL gate).
        - Falls back cleanly to a one-click compose URL if OAuth env vars are missing.
        """
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "status": "empty_text", "error": "Post text cannot be empty."}
        if len(clean) > 3000:
            return {"ok": False, "status": "too_long", "error": "LinkedIn posts must be <= 3000 characters."}
        if not hitl_approved:
            return {
                "ok": False,
                "status": "approval_required",
                "error": "Blocked by MuseSentinel HITL gate: explicit owner approval (`approve draft <id>`) is required before publishing.",
                "compose_url": self.build_compose_url(clean),
            }

        payload = {
            "author": self.person_urn or "urn:li:person:UNCONFIGURED",
            "commentary": clean,
            "visibility": visibility if visibility in ("PUBLIC", "CONNECTIONS") else "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }

        if dry_run or not self.is_configured:
            return {
                "ok": True,
                "status": "dry_run_ready" if dry_run else "oauth_not_configured",
                "message": (
                    "Dry-run validated payload."
                    if dry_run
                    else "Official LinkedIn OAuth token (`LINKEDIN_ACCESS_TOKEN` / `LINKEDIN_PERSON_URN`) not configured. Use the one-click compose URL or add credentials to `.env`."
                ),
                "compose_url": self.build_compose_url(clean),
                "payload": payload,
            }

        req = urllib.request.Request(
            LINKEDIN_POSTS_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json",
                "LinkedIn-Version": LINKEDIN_API_VERSION,
                "X-Restli-Protocol-Version": "2.0.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                post_urn = resp.headers.get("x-restli-id", "")
                return {
                    "ok": True,
                    "status": "published",
                    "post_urn": post_urn,
                    "http_status": resp.status,
                }
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:300]
            return {"ok": False, "status": "http_error", "http_status": exc.code, "error": body}
        except Exception as exc:
            return {"ok": False, "status": "network_error", "error": str(exc)}

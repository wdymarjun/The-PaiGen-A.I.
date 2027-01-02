"""
PaiGen AI v13.1: Fast On-Demand Wikipedia Grounding
Architect: Arjun Singh

Shared, timeout-bounded REST + OpenSearch Wikipedia lookup used by
Windows Companion (`cognitive.py`, `paigen_companion.py`, `paigen_face.py`).
Only hardcoded `https://en.wikipedia.org` hosts are queried (zero SSRF).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Optional
import urllib.parse
import urllib.request

WIKI_CUES = (
    "wikipedia",
    "wiki ",
    "wiki:",
    "look up ",
    "search wiki",
    "history of ",
    "according to wiki",
)

_USER_AGENT = "PaiGenAI/13.1 (https://github.com/wdymarjun/The-PaiGen-A.I)"


def extract_wiki_topic(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return ""
    # Isolate the encyclopedic clause in compound questions (e.g. "Where is my lab and look up Wikipedia empathy?")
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


def should_fetch_wiki(query: str) -> bool:
    low = (query or "").lower()
    if not low or "[live camera" in low or "[channel: call]" in low:
        return False
    return any(cue in low for cue in WIKI_CUES)


def fetch_wikipedia_summary(query: str, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
    """Returns `{status, title, summary, url, source, latency_ms}` or `None`."""
    t0 = time.time()
    topic = extract_wiki_topic(query)
    if not topic:
        return None
    headers = {"User-Agent": _USER_AGENT}

    def _rest_summary(title: str) -> Optional[Dict[str, Any]]:
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        extract = str(data.get("extract") or "").strip()
        if not extract or data.get("type") == "disambiguation":
            return None
        page_url = str(
            ((data.get("content_urls") or {}).get("desktop") or {}).get("page")
            or f"https://en.wikipedia.org/wiki/{slug}"
        )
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

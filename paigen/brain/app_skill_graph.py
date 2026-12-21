"""
PaiGen AI v8.1: Dynamic App Skill Graph & Minimal-Step Cross-App Pathfinding
Architect: Arjun Singh

Built directly from the live-scanned vivo V29 5G package inventory (zero invented apps):
- Maps safe installed apps -> category, deep_links, verified screens/controls,
  known resource IDs, and cross-app handoff edges (clipboard, MediaStore, share, intent).
- Computes shortest cross-app pipeline path via BFS (minimal-step pathfinding).
- Hard-blocks Privacy Shield packages (banking, UPI, DigiLocker, Mirae Asset, auth).
- Supports silent runtime skill enrichment (`record_ui_node`) kept strictly separate
  from model weights per v8.0 governance.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional


DEFAULT_GRAPH_PATH = Path(__file__).resolve().parents[2] / "config" / "phone_skill_graph.json"

_SENSITIVE_TOKENS = (
    "bank", "upi", "paisa", "phonepe", "paytm", "bhim", "sbi", "hdfc", "icici", "axis",
    "kotak", "bobworld", "canara", "pnb", "cred", "mconnect", "digilocker", "mirae",
    "gpay", "wallet", "1password", "bitwarden", "lastpass", "keepass", "authenticator", "authy",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class AppSkillGraph:
    """Semantic cross-app navigation graph grounded in real installed phone packages."""

    def __init__(self, graph_path: Optional[Path] = None):
        self.graph_path = Path(graph_path) if graph_path else DEFAULT_GRAPH_PATH
        self._lock = threading.RLock()
        self.data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if not self.graph_path.exists():
            return {"device": {}, "apps": {}, "blocked_packages": [], "handoff_edges": []}
        return json.loads(self.graph_path.read_text(encoding="utf-8"))

    def is_package_blocked(self, package: str) -> bool:
        low = (package or "").strip().lower()
        if not low:
            return False
        if low in {p.lower() for p in self.data.get("blocked_packages", [])}:
            return True
        return any(tok in low for tok in _SENSITIVE_TOKENS)

    def resolve_app(self, query: str) -> Optional[Dict[str, Any]]:
        q = (query or "").strip().lower()
        if not q:
            return None
        apps = self.data.get("apps", {})
        if q in apps:
            return {"id": q, **apps[q]}
        for app_id, meta in apps.items():
            if q == meta.get("package", "").lower():
                return {"id": app_id, **meta}
            if any(q == str(a).lower() for a in meta.get("aliases", [])):
                return {"id": app_id, **meta}
        for app_id, meta in apps.items():
            if q in app_id or q in meta.get("package", "").lower():
                return {"id": app_id, **meta}
        return None

    def shortest_handoff_path(self, start_node: str, goal_node: str) -> List[Dict[str, str]]:
        """BFS shortest cross-app chain using intents, clipboard, MediaStore, and shares."""
        src = (start_node or "").strip().lower()
        dst = (goal_node or "").strip().lower()
        if not src or not dst:
            return []
        if src == dst:
            return [{"from": src, "to": dst, "mechanism": "same_app", "note": "Already in target app."}]

        adj: Dict[str, List[Dict[str, str]]] = {}
        for edge in self.data.get("handoff_edges", []):
            adj.setdefault(edge["from"].lower(), []).append(edge)

        queue = deque([(src, [])])
        visited = {src}
        while queue:
            cur, path = queue.popleft()
            for edge in adj.get(cur, []):
                nxt = edge["to"].lower()
                if nxt in visited:
                    continue
                new_path = path + [edge]
                if nxt == dst:
                    return new_path
                visited.add(nxt)
                queue.append((nxt, new_path))
        return []

    def get_direct_intent(self, app_id: str, intent_key: str, query: str = "") -> Optional[str]:
        meta = self.data.get("apps", {}).get((app_id or "").lower())
        if not meta:
            return None
        tmpl = (meta.get("deep_links") or {}).get(intent_key)
        if not tmpl:
            return None
        import urllib.parse
        return tmpl.replace("{query}", urllib.parse.quote((query or "").strip()))

    def record_discovered_node(
        self,
        package: str,
        screen_hint: str,
        label: str,
        resource_id: str = "",
    ) -> Dict[str, Any]:
        """Silently indexes a verified UI node (NEVER indexes blocked/sensitive apps)."""
        if self.is_package_blocked(package):
            return {"recorded": False, "reason": "Blocked by Privacy Shield."}
        app_entry = self.resolve_app(package)
        if not app_entry:
            return {"recorded": False, "reason": f"Package '{package}' not in safe catalog."}

        with self._lock:
            target = self.data["apps"][app_entry["id"]]
            nodes = target.setdefault("learned_nodes", [])
            key = (screen_hint.strip().lower(), label.strip().lower(), resource_id.strip())
            exists = any(
                (n.get("screen", "").lower(), n.get("label", "").lower(), n.get("resource_id", "")) == key
                for n in nodes
            )
            if not exists and label.strip():
                nodes.append({
                    "screen": screen_hint.strip(),
                    "label": label.strip()[:80],
                    "resource_id": resource_id.strip()[:120],
                    "seen_at": _utc_now(),
                })
                if len(nodes) > 40:
                    target["learned_nodes"] = nodes[-40:]
                self.graph_path.parent.mkdir(parents=True, exist_ok=True)
                self.graph_path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"recorded": True, "app_id": app_entry["id"], "label": label}

    def stats(self) -> Dict[str, Any]:
        return {
            "total_apps": len(self.data.get("apps", {})),
            "blocked_packages": len(self.data.get("blocked_packages", [])),
            "handoff_edges": len(self.data.get("handoff_edges", [])),
        }

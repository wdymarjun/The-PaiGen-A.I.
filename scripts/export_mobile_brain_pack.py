"""Compiles PaiGen's active RSI gen3 kernel + proven formal logic rules into the Android APK asset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paigen.rsi.formal_logic import BLOCKED_PACKAGES, STEP_LIBRARY
from paigen.rsi.zero_hallucination import SelfLogicStore, VERIFIED_KNOWN_PACKAGES
from training.rlvr_rewards import ALLOWED_ACTIONS


def build_pack() -> Path:
    mf_path = ROOT / "output" / "rsi" / "candidates" / "Modelfile.gen3"
    mf_txt = mf_path.read_text(encoding="utf-8")
    m = re.search(r'SYSTEM\s+"""(.*?)"""', mf_txt, re.S)
    if not m:
        raise RuntimeError(f"Could not extract SYSTEM block from {mf_path}")
    sys_prompt = m.group(1).strip()

    store = SelfLogicStore(ROOT / "output" / "rsi" / "learned_logic_rules.json")
    all_rules = [
        {
            "rule_id": r.rule_id,
            "premises": sorted(r.premises),
            "conclusion": r.conclusion,
            "priority": r.priority,
            "description": r.description,
        }
        for r in store.combined_rules()
    ]

    pack = {
        "pack_version": "paigen-mobile-brain-v8.0.0",
        "source_rsi_gen": "gen3",
        "source_model_digest": "41900e139189",
        "owner": {
            "name": "Arjun Singh",
            "handles": ["wdymarjun", "veeranshu"],
            "role": "1st-year B.Tech CSE (RIET Jaipur / RTU) builder & future Google APM",
            "device": "vivo V29 5G (V2250, Android 15)",
            "style": "Direct, analytical, engineering-grade, calm Marvel J.A.R.V.I.S. poise.",
        },
        "allowed_actions": sorted(ALLOWED_ACTIONS),
        "strips_steps": {
            k: {"requires": sorted(v.requires), "adds": sorted(v.adds), "blocked": v.is_blocked}
            for k, v in STEP_LIBRARY.items()
        },
        "privacy_blocked_packages": sorted(BLOCKED_PACKAGES),
        "verified_safe_packages": sorted(p for p in VERIFIED_KNOWN_PACKAGES if p not in BLOCKED_PACKAGES),
        "logic_rules_count": len(all_rules),
        "logic_rules": all_rules,
        "system_prompt": sys_prompt,
        "system_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
        "note": (
            "PaiGen v8.0 mobile brain pack: RSI gen3 kernel, 9 formally proven Horn rules, "
            "allowed action allowlist, STRIPS step library, and Privacy Shield anchors."
        ),
    }

    out = ROOT / "android" / "app" / "src" / "main" / "assets" / "paigen_brain_pack.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BRAIN_PACK_WRITTEN: {out} ({out.stat().st_size:,} bytes, rules={len(all_rules)}, sys_chars={len(sys_prompt)})")
    return out


if __name__ == "__main__":
    build_pack()

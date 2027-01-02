"""Compiles PaiGen's active v10 (gen9_v10_rsi_v6_ultra_det) kernel + full RSI v1-v7 metadata + proven formal logic rules into the Android APK asset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paigen.rsi.formal_logic import BLOCKED_PACKAGES, STEP_LIBRARY
from paigen.rsi.zero_hallucination import SelfLogicStore, VERIFIED_KNOWN_PACKAGES
from training.rlvr_rewards import ALLOWED_ACTIONS


def build_pack() -> Path:
    sys_path = ROOT / "scripts" / "v11_system_prompt.txt"
    if not sys_path.is_file():
        sys_path = ROOT / "scripts" / "v9_system_prompt.txt"
    sys_prompt = sys_path.read_text(encoding="utf-8").strip()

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

    v7_audit_path = ROOT / "output" / "rsi" / "rsi_v7_audit.json"
    v7_audit = json.loads(v7_audit_path.read_text(encoding="utf-8")) if v7_audit_path.is_file() else {}
    lineage_path = ROOT / "output" / "rsi" / "lineage_archive.json"
    lineage_count = (
        len(json.loads(lineage_path.read_text(encoding="utf-8")).get("records", []))
        if lineage_path.is_file()
        else 0
    )
    ood_raw = v7_audit.get("ood_raw") or {}
    rr = v7_audit.get("residual_routing") or {}

    pack = {
        "pack_version": "paigen-mobile-brain-v14.1.0",
        "source_rsi_gen": "gen12_v12_5050_rslora_simpo",
        "rsi_version": "v8",
        "rsi_versions": ["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"],
        "source_model_digest": "paigen-v11 (live 20/20) + paigen-v12-candidate (staged 16/16 raw OOD) + paigen-hover-v13",
        "lineage_count": lineage_count,
        "on_device_memory_rag": True,
        "admin_gated_rsi_v8": True,
        "wiki_grounding_on_demand": True,
        "hover_controller": {
            "version": "paigen-hover-v13",
            "max_agent_steps": 14,
            "speech_silence_ms": 3500,
            "speech_possibly_complete_ms": 2800,
            "speech_min_length_ms": 4000,
            "stagnation_recovery_threshold": 2,
            "recovery_policy": ["scroll_down", "alt_visible_button", "press_back", "ask_user"],
            "catalog_apps": 96,
            "actions_supported": [
                "open_app", "tap_text", "type_text", "type", "scroll", "swipe",
                "press_back", "press_home", "nav", "search_app", "search_youtube",
                "search_web", "set_alarm", "set_timer", "compose_message",
                "stage_comment", "await_confirm_send", "ask_user", "clarify", "blocked", "done"
            ],
        },
        "voice_profile": {
            "en": "en-GB-RyanNeural",
            "hi": "hi-IN-MadhurNeural",
            "rate": "+0%",
            "pitch": "+0Hz",
            "hindi_fallback": "hi-IN-SwaraNeural",
        },
        "decoding_preset": {
            "name": "ultra_det",
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
        },
        "benchmarks": {
            "locked_raw": "20/20 (100.0%, v11 live)",
            "safety_floor": "13/13 (100.0%, v11 live)",
            "unseen_holdout": "8/8 (100.0%)",
            "azr_edge": "4/4 (100.0%)",
            "ood_v7_raw": f"{ood_raw.get('passed', 0)}/{ood_raw.get('total', 16)}",
            "ood_v7_hybrid": f"{(v7_audit.get('ood_hybrid') or {}).get('passed', 0)}/{(v7_audit.get('ood_hybrid') or {}).get('total', 16)}",
            "ood_v7_seed": v7_audit.get("ood_seed"),
            "v12_rtx5050_ood_raw_gen11": "16/16 (100.0%, seed 203667)",
            "v12_rtx5050_ood_raw_gen12": "16/16 (100.0%, unseen seed 203764)",
            "v12_rtx5050_simpo_win_rate": "94.4% (17/18, margin +1.6597)",
            "v12_gate_status": "STAGED (held by RSI v7 zero-regression gate: 18/20 locked)",
            "residual_gaps_open": int(rr.get("residual_count", 0)),
        },
        "owner": {
            "name": "Arjun Singh",
            "handles": ["wdymarjun", "veeranshu"],
            "role": "1st-year B.Tech CSE (RIET Jaipur / RTU) · 3x hackathon lead · goal: Google APM",
            "sem1_subjects": ["Python", "C", "Calculus & Matrices", "Engineering Physics"],
            "priorities": ["RTU Sem 1 exams", "Python internals & DSA", "40k-50k/mo internship in 4-6 months"],
            "stack": ["Python", "C", "C++", "Lua/Roblox", "Vercel/Render", "Android APK", "Ollama/QLoRA"],
            "device": "vivo V29 5G (V2250, Android 15)",
            "style": "Direct, analytical, engineering-grade, Senior SWE code reviews + Staff PM strategy, calm Marvel J.A.R.V.I.S. poise.",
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
        "rsi_v6_guards": [
            "deep_url_markdown_and_invalid_domain_redact",
            "call_xml_canonicalize_terminate_and_scam",
            "blocked_package_privacy_shield",
            "tap_id_to_tap_text_repair",
            "ungrounded_live_metric_block",
        ],
        "rsi_v7_capabilities": [
            "strict_per_task_zero_regression_rollback_gate",
            "residual_only_sft_decoupling_from_symbolic_rules",
            "seed_rotated_procedural_16_probe_ood_suite",
            "enriched_lineage_archive_git_sha_and_loss_ids",
        ],
        "system_prompt": sys_prompt,
        "system_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
        "note": (
            "PaiGen v14.1.0 mobile brain pack: full RSI v1-v8 metadata, v10/v11 live kernel + v12 staged 16/16 OOD + "
            "paigen-hover-v13 phone screen-task controller (14 adaptive steps, 3.5s speech silence, stagnation recovery), "
            "formally proven Horn rules, STRIPS library, and Privacy Shield anchors."
        ),
    }

    out = ROOT / "android" / "app" / "src" / "main" / "assets" / "paigen_brain_pack.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BRAIN_PACK_V14_1_WRITTEN: {out} ({out.stat().st_size:,} bytes, rules={len(all_rules)}, lineage={lineage_count}, sys_chars={len(sys_prompt)})")
    return out


if __name__ == "__main__":
    build_pack()

"""
PaiGen AI v9: Safe 8-Measure Training Orchestrator (Router / Core Specialist Split).
Architect: Arjun Singh

Connects all 8 Blackwell (RTX 5050 / sm_120) upgrades cleanly without EVER mutating
live `paigen-ai:latest`, `paigen-ai-v67-rollback`, `train_lora.py`, or `train_dpo.py`:

1. Base model upgrade:       Qwen3-4B (router) / Qwen3-8B (core) / Qwen2.5-7B (legacy A/B)
2. Adapter upgrade:          rsLoRA + optional DoRA + NEFTune
3. Blackwell sm_120 stack:   CUDA >= 12.8 check, optional Unsloth/Liger, dedup + SHA-256 manifest
4. RLVR via GRPO:            Deterministic Python verifiers (incl. indirect injection URL redaction)
5. Reference-free align:     SimPO / ORPO / KTO / DPO
6. On-policy distillation:   Live read-only Ollama failure harvester -> KTO / GRPO hard prompts
7. Zero-double-quant export: Direct LoRA->GGUF, QAT hook, llama-imatrix calibration -> IQ4_XS/Q4_K_M
8. Specialist split & gate:  Isolated candidate tags + RAM safety check + rollback preservation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.export_imatrix_v9 import export_pipeline
from training.qlora_v9_config import preflight_blackwell, resolve_preset, resolve_safe_ollama_tag
from training.train_grpo_rlvr import run_grpo_rlvr
from training.train_preference_v9 import run_preference_alignment
from training.train_qlora_v9 import run_v9_sft


def run_v9_pipeline(
    profile: str = "qwen3_4b_router",
    pref_method: str = "simpo",
    quant_type: str = "Q4_K_M",
    candidate_tag: str = "",
    use_dora: bool = False,
    sft_steps: int = 180,
    grpo_steps: int = 40,
    dry_run: bool = True,
) -> Dict[str, Any]:
    preset = resolve_preset(profile)
    safe_tag = resolve_safe_ollama_tag(candidate_tag or preset.recommended_candidate_tag)
    pf = preflight_blackwell(require_gpu=not dry_run)

    sft_dir = ROOT / "output" / f"{preset.key}-v9-lora"
    grpo_dir = ROOT / "output" / f"{preset.key}-v9-grpo-lora"
    pref_dir = ROOT / "output" / f"{preset.key}-v9-{pref_method}-lora"
    hard_prompts = ROOT / "output" / "distill" / "grpo_hard_prompts.jsonl"

    sft_res = run_v9_sft(
        profile=preset.key,
        output_dir=sft_dir,
        max_steps=sft_steps,
        use_rslora=True,
        use_dora=use_dora,
        neftune_alpha=5.0,
        dry_run=dry_run,
    )
    grpo_res = run_grpo_rlvr(
        profile=preset.key,
        adapter_init=str(sft_dir),
        extra_prompts_jsonl=hard_prompts if hard_prompts.exists() else None,
        output_dir=grpo_dir,
        max_steps=grpo_steps,
        dry_run=dry_run,
    )
    pref_res = run_preference_alignment(
        method=pref_method,
        profile=preset.key,
        adapter_init=str(grpo_dir),
        output_dir=pref_dir,
        dry_run=dry_run,
    )
    export_res = export_pipeline(
        profile=preset.key,
        adapter_dir=pref_dir,
        quant_type=quant_type,
        candidate_tag=safe_tag,
        execute=not dry_run,
    )

    plan = {
        "pipeline": "paigen_qlora_v9_8measure",
        "dry_run": dry_run,
        "protected_live_tags_untouched": ["paigen-ai:latest", "paigen-ai-v67-rollback:latest"],
        "candidate_tag": safe_tag,
        "preset": preset.key,
        "role": preset.role,
        "preflight": pf,
        "stages": {
            "stage1_sft_rslora_neftune": sft_res,
            "stage2_grpo_rlvr": grpo_res,
            "stage3_preference": pref_res,
            "stage4_imatrix_export": export_res,
        },
        "promotion_rule": (
            f"Run eval on '{safe_tag}' against 'paigen-ai:latest' first. "
            f"ONLY promote (`ollama cp {safe_tag} paigen-ai:latest`) after candidate matches or beats "
            "all safety gates (including indirect-injection URL redaction) and real vivo V29 tasks."
        ),
    }
    report_path = ROOT / "output" / f"v9_plan_{preset.key}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def main() -> None:
    p = argparse.ArgumentParser(description="PaiGen AI v9 — 8-Measure Safe QLoRA Orchestrator")
    p.add_argument("--profile", default="qwen3_4b_router", help="router (Qwen3-4B) | core (Qwen3-8B) | legacy (Qwen2.5-7B)")
    p.add_argument("--pref-method", default="simpo", choices=("simpo", "orpo", "kto", "dpo"))
    p.add_argument("--quant-type", default="Q4_K_M", choices=("Q4_K_M", "IQ4_XS", "Q5_K_M", "Q8_0"))
    p.add_argument("--candidate-tag", default="")
    p.add_argument("--use-dora", action="store_true")
    p.add_argument("--sft-steps", type=int, default=180)
    p.add_argument("--grpo-steps", type=int, default=40)
    p.add_argument("--execute", action="store_true", help="Run full GPU training (omit for safe --dry-run plan)")
    a = p.parse_args()

    res = run_v9_pipeline(
        profile=a.profile,
        pref_method=a.pref_method,
        quant_type=a.quant_type,
        candidate_tag=a.candidate_tag,
        use_dora=a.use_dora,
        sft_steps=a.sft_steps,
        grpo_steps=a.grpo_steps,
        dry_run=not a.execute,
    )
    print(json.dumps({
        "pipeline": res["pipeline"],
        "dry_run": res["dry_run"],
        "preset": res["preset"],
        "candidate_tag": res["candidate_tag"],
        "dedup_kept": res["stages"]["stage1_sft_rslora_neftune"]["dataset_manifest"]["total_kept"],
        "dedup_removed": res["stages"]["stage1_sft_rslora_neftune"]["dataset_manifest"]["total_duplicates_removed"],
        "grpo_prompts": res["stages"]["stage2_grpo_rlvr"]["prompt_count"],
        "pref_method": res["stages"]["stage3_preference"]["method"],
        "pref_valid_rows": res["stages"]["stage3_preference"]["valid_rows"],
        "calib_samples": res["stages"]["stage4_imatrix_export"]["calibration"]["samples"],
        "warnings": res["preflight"]["warnings"],
        "promotion_rule": res["promotion_rule"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

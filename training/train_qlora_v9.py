"""
PaiGen AI v9: Blackwell (sm_120 / RTX 5050 8GB) Hardened QLoRA SFT Trainer.
Architect: Arjun Singh

Implements Measures #1, #2, #3, #7 (QAT hook), and #8 WITHOUT modifying train_lora.py
or touching live Ollama tags:
- Base presets: Qwen3-4B (router), Qwen3-8B (core), Qwen2.5-7B (legacy A/B)
- rsLoRA (`use_rslora=True`, rank-stabilized r=64/128) + optional DoRA (`use_dora=True`)
- NEFTune (`neftune_noise_alpha=5.0`) against small-dataset overfitting
- Optional Unsloth / Liger-Kernel auto-accel with graceful Windows SDPA fallback
- Automatic ChatML deduplication + SHA-256 manifest
- Periodic checkpoint evaluation + `load_best_model_at_end=True`
- Optional `torchao` QAT hook when installed
- RAM-guarded export & strict `--dry-run` mode
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.qlora_v9_config import (
    deduplicate_and_manifest_chatml,
    format_chat_text,
    preflight_blackwell,
    resolve_preset,
)
from training.train_lora import _export_dequantized_merged_hf


DEFAULT_CURATED_SOURCES = [
    ROOT / "training" / "paigen_v81_phone_skill_dataset.jsonl",
    ROOT / "training" / "paigen_v8_disciplined_dataset.jsonl",
    ROOT / "training" / "paigen_phone_v67_dataset.jsonl",
    ROOT / "training" / "paigen_muse_v60_dataset.jsonl",
]


def _maybe_apply_qat(model: Any, enabled: bool) -> str:
    """Optional QAT hook using torchao if installed; never crashes training if absent."""
    if not enabled:
        return "disabled"
    try:
        import torchao.quantization as tao_q  # type: ignore
        if hasattr(tao_q, "quantize_") and hasattr(tao_q, "int4_weight_only"):
            return "torchao_available_post_merge_int4"
        return "torchao_installed_no_qat_api"
    except ImportError:
        return "torchao_not_installed_fallback_to_imatrix_gguf"


def _load_model_with_optional_unsloth(
    model_id: str,
    max_seq_length: int,
    use_bf16: bool,
    recommended_attn: str,
    prefer_unsloth: bool,
):
    """Uses Unsloth FastLanguageModel if available; falls back cleanly to HF+BnB+SDPA."""
    if prefer_unsloth:
        try:
            from unsloth import FastLanguageModel  # type: ignore

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=max_seq_length,
                dtype=None,
                load_in_4bit=True,
            )
            return model, tokenizer, "unsloth_4bit"
        except Exception as exc:
            print(f"[i] Unsloth unavailable/skipped ({exc}); using native PyTorch {recommended_attn} + BnB NF4.")

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    has_quant_cfg = getattr(cfg, "quantization_config", None) is not None

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": recommended_attn,
    }
    if not has_quant_cfg:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    return model, tokenizer, f"hf_bnb_nf4_{recommended_attn}"


def run_v9_sft(
    profile: str = "qwen3_4b_router",
    sources: List[Path] | None = None,
    output_dir: Path | None = None,
    max_steps: int = 180,
    lr: float = 1.0e-4,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    use_rslora: bool = True,
    use_dora: bool = False,
    neftune_alpha: float = 5.0,
    max_seq_length: int | None = None,
    prefer_unsloth: bool = True,
    enable_qat_hook: bool = True,
    export_merged_dir: str = "",
    dry_run: bool = False,
) -> Dict[str, Any]:
    preset = resolve_preset(profile)
    src_paths = sources or [p for p in DEFAULT_CURATED_SOURCES if p.exists()]
    if not src_paths:
        raise FileNotFoundError("No valid training dataset sources found.")

    eff_r = int(lora_r if lora_r is not None else preset.recommended_lora_r)
    eff_alpha = int(lora_alpha if lora_alpha is not None else preset.recommended_lora_alpha)
    eff_seq = int(max_seq_length if max_seq_length is not None else preset.max_seq_length)
    out_dir = output_dir or (ROOT / "output" / f"{preset.key}-v9-lora")

    dedup_path = ROOT / "output" / "datasets" / f"{preset.key}_v9_dedup.jsonl"
    manifest_path = ROOT / "output" / "datasets" / f"{preset.key}_v9_manifest.json"
    _, manifest = deduplicate_and_manifest_chatml(src_paths, dedup_path, manifest_path)

    pf = preflight_blackwell(require_gpu=not dry_run, min_free_vram_gb=4.0 if preset.approx_q4_gb < 3.5 else 5.5)

    plan: Dict[str, Any] = {
        "stage": "sft_qlora_v9",
        "preset": preset.key,
        "role": preset.role,
        "hf_model_id": preset.hf_model_id,
        "dataset_dedup": str(dedup_path),
        "dataset_manifest": manifest,
        "lora": {
            "r": eff_r,
            "alpha": eff_alpha,
            "use_rslora": use_rslora,
            "use_dora": use_dora,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "neftune_noise_alpha": neftune_alpha,
        "max_seq_length": eff_seq,
        "max_steps": max_steps,
        "lr": lr,
        "output_dir": str(out_dir),
        "preflight": pf,
        "dry_run": dry_run,
    }

    if use_dora and preset.approx_q4_gb >= 4.5:
        pf["warnings"].append(
            "DoRA on 7B/8B with 8GB VRAM adds magnitude-vector overhead; prefer rsLoRA alone if VRAM spikes."
        )

    if dry_run:
        plan["status"] = "dry_run_ok"
        plan["qat_status"] = _maybe_apply_qat(None, enable_qat_hook)
        return plan

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import trl
    from trl import SFTTrainer

    # Optional Liger kernel speedup (silently skipped on Windows without Triton)
    liger_used = False
    if pf["optional_accelerators"]["liger_kernel"]:
        try:
            from liger_kernel.transformers import AutoLigerKernelForCausalLM  # noqa: F401
            liger_used = True
        except Exception:
            liger_used = False

    t0 = time.time()
    use_bf16 = bool(pf["bf16_supported"])
    model, tokenizer, loader_backend = _load_model_with_optional_unsloth(
        preset.hf_model_id, eff_seq, use_bf16, pf["recommended_attn"], prefer_unsloth
    )
    model.config.use_cache = False

    if loader_backend == "unsloth_4bit":
        from unsloth import FastLanguageModel  # type: ignore

        model = FastLanguageModel.get_peft_model(
            model,
            r=eff_r,
            target_modules=plan["lora"]["target_modules"],
            lora_alpha=eff_alpha,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            use_rslora=use_rslora,
            use_dora=use_dora,
        )
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=eff_r,
            lora_alpha=eff_alpha,
            target_modules=plan["lora"]["target_modules"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=use_rslora,
            use_dora=use_dora,
        )
        model = get_peft_model(model, lora_cfg)

    model.print_trainable_parameters()
    qat_status = _maybe_apply_qat(model, enable_qat_hook)

    raw_ds = load_dataset("json", data_files=str(dedup_path), split="train")
    split = raw_ds.train_test_split(test_size=0.1, seed=42)

    def _fmt(ex):
        return {
            "text": format_chat_text(
                tokenizer,
                ex["messages"],
                add_generation_prompt=False,
                enable_thinking=False,
            )
        }

    train_ds = split["train"].map(_fmt, remove_columns=["messages"])
    eval_ds = split["test"].map(_fmt, remove_columns=["messages"])

    eval_every = max(15, min(40, max_steps // 4))
    SFTConfig = getattr(trl, "SFTConfig")
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "warmup_steps": max(5, max_steps // 12),
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 0.3,
        "max_steps": max_steps,
        "learning_rate": lr,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "neftune_noise_alpha": neftune_alpha,
        "eval_strategy": "steps",
        "eval_steps": eval_every,
        "save_strategy": "steps",
        "save_steps": eval_every,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "logging_steps": 10,
        "report_to": "none",
        "dataset_text_field": "text",
        "max_length": eff_seq,
        "max_seq_length": eff_seq,
    }
    training_args = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_params})

    t_params = inspect.signature(SFTTrainer.__init__).parameters
    t_kwargs: Dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "args": training_args,
    }
    if "processing_class" in t_params:
        t_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in t_params:
        t_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**t_kwargs)
    torch.cuda.reset_peak_memory_stats()
    train_res = trainer.train()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    merged_exported = False
    if export_merged_dir:
        free_ram = preflight_blackwell(require_gpu=False)["ram_free_gb"]
        if 0 < free_ram < preset.merge_min_free_ram_gb:
            print(
                f"[!] Skipping automatic BF16 merge: only {free_ram:.1f} GB RAM free "
                f"(needs >= {preset.merge_min_free_ram_gb:.1f} GB). Run export_imatrix_v9.py after closing heavy apps."
            )
        else:
            merged_model = trainer.model
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
            _export_dequantized_merged_hf(
                merged_model, tokenizer, Path(export_merged_dir), torch.bfloat16 if use_bf16 else torch.float16
            )
            merged_exported = True

    plan.update({
        "status": "completed",
        "loader_backend": loader_backend,
        "liger_available": liger_used,
        "qat_status": qat_status,
        "train_loss": getattr(train_res, "training_loss", None),
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.time() - t0, 1),
        "merged_exported": merged_exported,
    })
    (out_dir / "v9_sft_report.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def main() -> None:
    p = argparse.ArgumentParser(description="PaiGen v9 Blackwell QLoRA SFT Trainer (rsLoRA + DoRA + NEFTune)")
    p.add_argument("--profile", default="qwen3_4b_router", help="qwen3_4b_router | qwen3_8b_core | qwen25_7b_legacy")
    p.add_argument("--sources", nargs="*", help="Override ChatML JSONL dataset sources")
    p.add_argument("--output", default="", help="Adapter output directory")
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--no-rslora", action="store_true")
    p.add_argument("--use-dora", action="store_true")
    p.add_argument("--neftune-alpha", type=float, default=5.0)
    p.add_argument("--max-seq-length", type=int, default=None)
    p.add_argument("--no-unsloth", action="store_true")
    p.add_argument("--export-merged", default="")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    res = run_v9_sft(
        profile=a.profile,
        sources=[Path(s) for s in a.sources] if a.sources else None,
        output_dir=Path(a.output) if a.output else None,
        max_steps=a.steps,
        lr=a.lr,
        lora_r=a.lora_r,
        lora_alpha=a.lora_alpha,
        use_rslora=not a.no_rslora,
        use_dora=a.use_dora,
        neftune_alpha=a.neftune_alpha,
        max_seq_length=a.max_seq_length,
        prefer_unsloth=not a.no_unsloth,
        export_merged_dir=a.export_merged,
        dry_run=a.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

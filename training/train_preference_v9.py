"""
PaiGen AI v9: Reference-Free Preference Alignment (`simpo` | `orpo` | `kto` | `dpo`).
Architect: Arjun Singh

Tailored for TRL 1.19.0 & RTX 5050 (8GB VRAM):
- `simpo`: True reference-free SimPO loss (length-normalized average log-prob + target margin gamma).
           Zero reference model in VRAM, prevents length gaming/rambling!
- `orpo`:  True single-pass ORPO loss (SFT NLL + lambda * odds-ratio penalty).
           Zero reference model in VRAM!
- `kto`:   Native `trl.KTOTrainer` for unpaired binary (`label: true/false`) phone/PC task logs.
- `dpo`:   Native `trl.DPOTrainer` backward-compatible option.

Every loader strictly rejects broken half-pairs (missing chosen or rejected).
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.qlora_v9_config import format_chat_text, preflight_blackwell, resolve_preset


def load_paired_preferences(path: Path) -> Tuple[List[Dict[str, str]], int]:
    """Loads strictly valid {prompt, chosen, rejected} rows; skips broken half-rows."""
    if not path.exists():
        return [], 0
    kept: List[Dict[str, str]] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        p = str(row.get("prompt") or "").strip()
        c = str(row.get("chosen") or "").strip()
        r = str(row.get("rejected") or "").strip()
        if p and c and r and c != r:
            kept.append({"prompt": p, "chosen": c, "rejected": r})
        else:
            skipped += 1
    return kept, skipped


def load_kto_unpaired(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Loads strictly valid unpaired {prompt, completion, label: bool} rows for KTOTrainer."""
    if not path.exists():
        return [], 0
    kept: List[Dict[str, Any]] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        p = str(row.get("prompt") or "").strip()
        comp = str(row.get("completion") or "").strip()
        lbl = row.get("label")
        if p and comp and isinstance(lbl, bool):
            kept.append({"prompt": p, "completion": comp, "label": lbl})
        else:
            skipped += 1
    return kept, skipped


def compute_simpo_loss(avg_logp_chosen, avg_logp_rejected, beta: float = 2.0, gamma: float = 0.8):
    """
    Pure PyTorch SimPO loss: -log(sigmoid(beta * (avg_logp_w - avg_logp_l) - gamma)).
    Works on both 1D tensors and scalar test tensors.
    """
    import torch.nn.functional as F

    logits = beta * (avg_logp_chosen - avg_logp_rejected) - gamma
    return -F.logsigmoid(logits).mean()


def compute_orpo_loss(
    nll_chosen,
    avg_logp_chosen,
    avg_logp_rejected,
    lambda_or: float = 0.1,
):
    """
    Pure PyTorch ORPO loss: NLL(chosen) - lambda * log(sigmoid(log_odds_w - log_odds_l)),
    where log_odds(y|x) = avg_logp(y|x) - log(1 - exp(avg_logp(y|x))).
    """
    import torch
    import torch.nn.functional as F

    def _log_odds(avg_lp):
        # Clamp strictly below 0 for numerical stability in fp16/bf16
        lp = avg_lp.clamp(max=-1e-5)
        return lp - torch.log1p(-torch.exp(lp).clamp(max=1.0 - 1e-6))

    log_odds_diff = _log_odds(avg_logp_chosen) - _log_odds(avg_logp_rejected)
    or_loss = -F.logsigmoid(log_odds_diff).mean()
    return nll_chosen.mean() + lambda_or * or_loss


def _seq_avg_logp_and_nll(model, tokenizer, prompt_txt: str, completion_txt: str, max_length: int, device):
    import torch
    import torch.nn.functional as F

    p_ids = tokenizer(prompt_txt, return_tensors="pt", add_special_tokens=False).input_ids
    c_ids = tokenizer(completion_txt, return_tensors="pt", add_special_tokens=False).input_ids
    if p_ids.shape[1] + c_ids.shape[1] > max_length:
        keep_p = max(32, max_length - c_ids.shape[1])
        p_ids = p_ids[:, -keep_p:]
        if p_ids.shape[1] + c_ids.shape[1] > max_length:
            c_ids = c_ids[:, : max_length - p_ids.shape[1]]
    input_ids = torch.cat([p_ids, c_ids], dim=1).to(device)
    prompt_len = p_ids.shape[1]

    out = model(input_ids=input_ids)
    logits = out.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    comp_start = max(0, prompt_len - 1)
    comp_lp = token_lp[:, comp_start:]
    if comp_lp.shape[1] == 0:
        zero = (logits.sum() * 0.0)
        return zero, zero
    avg_lp = comp_lp.mean(dim=-1)
    nll = -avg_lp
    return avg_lp, nll


def run_preference_alignment(
    method: str = "simpo",
    profile: str = "qwen3_4b_router",
    adapter_init: str = "",
    data_path: Path | None = None,
    output_dir: Path | None = None,
    epochs: int = 2,
    lr: float = 5e-6,
    beta: float = 2.0,
    gamma: float = 0.8,
    lambda_or: float = 0.1,
    max_length: int = 768,
    system_prompt: str = "",
    dry_run: bool = False,
) -> Dict[str, Any]:
    mode = (method or "simpo").strip().lower()
    if mode not in ("simpo", "orpo", "kto", "dpo"):
        raise ValueError(f"Unsupported method '{method}'. Choose from: simpo, orpo, kto, dpo.")

    preset = resolve_preset(profile)
    default_file = ROOT / "output" / "distill" / "kto_onpolicy.jsonl" if mode == "kto" else ROOT / "data" / "dpo_pairs.jsonl"
    src = data_path or default_file
    out_dir = output_dir or (ROOT / "output" / f"{preset.key}-v9-{mode}-lora")

    if mode == "kto":
        rows, skipped = load_kto_unpaired(src)
    else:
        rows, skipped = load_paired_preferences(src)

    pf = preflight_blackwell(require_gpu=not dry_run, min_free_vram_gb=4.5)
    summary: Dict[str, Any] = {
        "stage": f"preference_{mode}_v9",
        "method": mode,
        "preset": preset.key,
        "hf_model_id": preset.hf_model_id,
        "adapter_init": adapter_init,
        "data_path": str(src),
        "valid_rows": len(rows),
        "skipped_invalid_rows": skipped,
        "epochs": epochs,
        "lr": lr,
        "beta": beta,
        "gamma": gamma,
        "lambda_or": lambda_or,
        "output_dir": str(out_dir),
        "preflight": pf,
        "dry_run": dry_run,
    }
    if dry_run:
        summary["status"] = "dry_run_ok"
        return summary
    if not rows:
        raise ValueError(f"No valid training rows found for method='{mode}' in {src} (skipped={skipped}).")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    use_bf16 = bool(pf["bf16_supported"])
    cfg = AutoConfig.from_pretrained(preset.hf_model_id, trust_remote_code=True)
    has_quant_cfg = getattr(cfg, "quantization_config", None) is not None

    tokenizer = AutoTokenizer.from_pretrained(preset.hf_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "attn_implementation": pf["recommended_attn"],
    }
    if not has_quant_cfg:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(preset.hf_model_id, **load_kwargs)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    if adapter_init and Path(adapter_init).exists():
        model = PeftModel.from_pretrained(model, adapter_init, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=min(32, preset.recommended_lora_r),
                lora_alpha=min(64, preset.recommended_lora_alpha),
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                use_rslora=True,
            ),
        )

    torch.cuda.reset_peak_memory_stats()
    eos = tokenizer.eos_token or "<|im_end|>"
    sys_default = (system_prompt or "").strip() or (
        "You are PaiGen AI, Arjun Singh's local, privacy-first, verified engineering companion."
    )

    if mode in ("simpo", "orpo"):
        import bitsandbytes as bnb  # type: ignore

        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
        model.train()
        device = next(model.parameters()).device
        grad_accum = 4
        losses: List[float] = []
        step_idx = 0
        optimizer.zero_grad(set_to_none=True)
        for ep in range(epochs):
            for idx, r in enumerate(rows):
                p_txt = format_chat_text(
                    tokenizer,
                    [{"role": "system", "content": sys_default}, {"role": "user", "content": r["prompt"]}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                avg_w, nll_w = _seq_avg_logp_and_nll(model, tokenizer, p_txt, r["chosen"] + eos, max_length, device)
                avg_l, _ = _seq_avg_logp_and_nll(model, tokenizer, p_txt, r["rejected"] + eos, max_length, device)
                if mode == "simpo":
                    loss = compute_simpo_loss(avg_w, avg_l, beta=beta, gamma=gamma)
                else:
                    loss = compute_orpo_loss(nll_w, avg_w, avg_l, lambda_or=lambda_or)
                (loss / grad_accum).backward()
                lval = float(loss.detach().item())
                losses.append(lval)
                if (idx + 1) % grad_accum == 0 or (idx + 1) == len(rows):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step_idx += 1
                    if step_idx % 4 == 0 or (idx + 1) == len(rows):
                        avg_r = sum(losses[-min(8, len(losses)):]) / max(1, min(8, len(losses)))
                        print(f"[{mode}] ep={ep+1}/{epochs} pair={idx+1}/{len(rows)} step={step_idx} loss={avg_r:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
        final_loss = round(sum(losses[-min(10, len(losses)):]) / max(1, min(10, len(losses))), 4)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        summary["final_loss"] = final_loss
        summary["optimizer_steps"] = step_idx
    elif mode == "kto":
        from trl import KTOConfig, KTOTrainer

        formatted = [
            {
                "prompt": format_chat_text(
                    tokenizer,
                    [{"role": "system", "content": sys_default}, {"role": "user", "content": r["prompt"]}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                "completion": r["completion"] + eos,
                "label": r["label"],
            }
            for r in rows
        ]
        kto_params = inspect.signature(KTOConfig.__init__).parameters
        k_cfg = KTOConfig(**{
            k: v
            for k, v in {
                "output_dir": str(out_dir),
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 4,
                "gradient_checkpointing": True,
                "optim": "paged_adamw_8bit",
                "learning_rate": lr,
                "num_train_epochs": epochs,
                "beta": 0.1,
                "max_length": max_length,
                "bf16": use_bf16,
                "fp16": not use_bf16,
                "logging_steps": 2,
                "save_strategy": "no",
                "report_to": "none",
            }.items()
            if k in kto_params
        })
        tp = inspect.signature(KTOTrainer.__init__).parameters
        tk: Dict[str, Any] = {"model": model, "args": k_cfg, "train_dataset": Dataset.from_list(formatted)}
        if "processing_class" in tp:
            tk["processing_class"] = tokenizer
        elif "tokenizer" in tp:
            tk["tokenizer"] = tokenizer
        trainer = KTOTrainer(**tk)
        tr = trainer.train()
        out_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        summary["final_loss"] = getattr(tr, "training_loss", None)
    else:
        from trl import DPOConfig, DPOTrainer

        formatted = [
            {
                "prompt": format_chat_text(
                    tokenizer,
                    [{"role": "system", "content": sys_default}, {"role": "user", "content": r["prompt"]}],
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                "chosen": r["chosen"] + eos,
                "rejected": r["rejected"] + eos,
            }
            for r in rows
        ]
        dpo_params = inspect.signature(DPOConfig.__init__).parameters
        d_cfg = DPOConfig(**{
            k: v
            for k, v in {
                "output_dir": str(out_dir),
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 4,
                "gradient_checkpointing": True,
                "optim": "paged_adamw_8bit",
                "learning_rate": lr,
                "num_train_epochs": epochs,
                "beta": 0.1,
                "max_length": max_length,
                "bf16": use_bf16,
                "fp16": not use_bf16,
                "logging_steps": 2,
                "save_strategy": "no",
                "report_to": "none",
                "remove_unused_columns": False,
            }.items()
            if k in dpo_params
        })
        tp = inspect.signature(DPOTrainer.__init__).parameters
        tk = {"model": model, "ref_model": None, "args": d_cfg, "train_dataset": Dataset.from_list(formatted)}
        if "processing_class" in tp:
            tk["processing_class"] = tokenizer
        elif "tokenizer" in tp:
            tk["tokenizer"] = tokenizer
        trainer = DPOTrainer(**tk)
        tr = trainer.train()
        out_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        summary["final_loss"] = getattr(tr, "training_loss", None)

    summary.update({
        "status": "completed",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "elapsed_s": round(time.time() - t0, 1),
    })
    (out_dir / f"v9_{mode}_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="PaiGen v9 Reference-Free Alignment (SimPO/ORPO/KTO/DPO)")
    p.add_argument("--method", default="simpo", choices=("simpo", "orpo", "kto", "dpo"))
    p.add_argument("--profile", default="qwen3_4b_router")
    p.add_argument("--adapter-init", default="")
    p.add_argument("--data", default="")
    p.add_argument("--output", default="")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.8)
    p.add_argument("--lambda-or", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--system-prompt-file", default="")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    sys_txt = Path(a.system_prompt_file).read_text(encoding="utf-8").strip() if a.system_prompt_file else ""
    res = run_preference_alignment(
        method=a.method,
        profile=a.profile,
        adapter_init=a.adapter_init,
        data_path=Path(a.data) if a.data else None,
        output_dir=Path(a.output) if a.output else None,
        epochs=a.epochs,
        lr=a.lr,
        beta=a.beta,
        gamma=a.gamma,
        lambda_or=a.lambda_or,
        max_length=a.max_length,
        system_prompt=sys_txt,
        dry_run=a.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

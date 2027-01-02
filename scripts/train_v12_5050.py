"""
PaiGen v12 Full RTX 5050 (Blackwell sm_120) Two-Stage Weight Trainer
Stage 1: rsLoRA + NEFTune (alpha=5.0) SFT warm-started from `paigen_v10_simpo_lora`
Stage 2: Reference-Free SimPO Preference Alignment (`beta=2.0, gamma=0.8, lr=5e-6`)

Fits comfortably inside 8 GB VRAM (RTX 5050 Laptop GPU) using 4-bit NF4 base,
bf16 compute, SDPA attention, gradient checkpointing, and paged_adamw_8bit.
Never modifies protected Ollama tags or SHA-256-sealed verifier files.
"""

from __future__ import annotations

import gc
import inspect
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.qlora_v9_config import format_chat_text, preflight_blackwell
from training.train_preference_v9 import compute_simpo_loss, _seq_avg_logp_and_nll


def main() -> None:
    import torch
    from datasets import load_dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import trl
    from trl import SFTTrainer

    t_all = time.time()
    base_id = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    init_adapter = ROOT / "output" / "paigen_v10_simpo_lora"
    sft_out = ROOT / "output" / "paigen_v12_rslora_sft"
    simpo_out = ROOT / "output" / "paigen_v12_simpo_lora"
    sft_data = ROOT / "output" / "datasets" / "v12_full_sft.jsonl"
    simpo_data = ROOT / "output" / "datasets" / "v12_simpo_pairs.jsonl"
    report_path = ROOT / "output" / "eval_reports" / "v12_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    pf = preflight_blackwell(require_gpu=True, min_free_vram_gb=5.0)
    use_bf16 = bool(pf["bf16_supported"])
    print(f"[v12] Preflight OK: {pf['gpu_name']} | free VRAM={pf['vram_free_gb']} GB | bf16={use_bf16} | attn={pf['recommended_attn']}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=pf["recommended_attn"],
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    model.print_trainable_parameters()

    # ── STAGE 1: rsLoRA + NEFTune SFT ──────────────────────────────────────────
    t1 = time.time()
    raw_ds = load_dataset("json", data_files=str(sft_data), split="train")
    split = raw_ds.train_test_split(test_size=0.1, seed=2027)

    def _fmt(ex):
        return {
            "text": format_chat_text(
                tokenizer,
                ex["messages"],
                add_generation_prompt=False,
                enable_thinking=False,
            )
        }

    train_ds = split["train"].map(_fmt, remove_columns=list(split["train"].column_names))
    eval_ds = split["test"].map(_fmt, remove_columns=list(split["test"].column_names))

    eff_steps = max(25, min(60, (len(train_ds) + 7) // 8))
    print(f"[Stage 1 SFT] rows={len(train_ds)} train / {len(eval_ds)} eval | steps={eff_steps} (grad_accum=8)", flush=True)

    SFTConfig = getattr(trl, "SFTConfig")
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs = {
        "output_dir": str(sft_out),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "warmup_steps": 4,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 0.3,
        "max_steps": eff_steps,
        "learning_rate": 3.0e-5,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "neftune_noise_alpha": 5.0,
        "eval_strategy": "no",
        "save_strategy": "no",
        "logging_steps": 5,
        "report_to": "none",
        "dataset_text_field": "text",
        "max_length": 600,
        "max_seq_length": 600,
        "dataloader_pin_memory": False,
        "data_seed": 2027,
    }
    args = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_params})
    t_params = inspect.signature(SFTTrainer.__init__).parameters
    t_kwargs = {"model": model, "train_dataset": train_ds, "eval_dataset": eval_ds, "args": args}
    if "processing_class" in t_params:
        t_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in t_params:
        t_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**t_kwargs)
    torch.cuda.reset_peak_memory_stats()
    tr_out = trainer.train()
    eval_metrics = trainer.evaluate()
    sft_peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    sft_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_out))
    tokenizer.save_pretrained(str(sft_out))
    sft_elapsed = round(time.time() - t1, 1)
    print(f"[Stage 1 SFT] DONE in {sft_elapsed}s | train_loss={tr_out.training_loss:.4f} | eval_loss={eval_metrics.get('eval_loss', 0):.4f} | peak_vram={sft_peak_vram} GB", flush=True)

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # ── STAGE 2: Reference-Free SimPO Preference Alignment ────────────────────
    t2 = time.time()
    pairs = [json.loads(ln) for ln in simpo_data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    device = next(model.parameters()).device
    beta, gamma, lr_simpo, epochs_simpo = 2.0, 0.8, 5.0e-6, 2
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_simpo, weight_decay=0.01)

    model.train()
    torch.cuda.reset_peak_memory_stats()
    simpo_losses = []
    acc_steps = 4
    optimizer.zero_grad(set_to_none=True)
    global_idx = 0
    for ep in range(1, epochs_simpo + 1):
        ep_losses = []
        ep_margins = []
        for idx, row in enumerate(pairs, 1):
            sys_txt = row.get("system", "")
            p_txt = format_chat_text(
                tokenizer,
                ([{"role": "system", "content": sys_txt}] if sys_txt else []) + [{"role": "user", "content": row["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            lp_w, _ = _seq_avg_logp_and_nll(model, tokenizer, p_txt, row["chosen"], max_length=640, device=device)
            lp_l, _ = _seq_avg_logp_and_nll(model, tokenizer, p_txt, row["rejected"], max_length=640, device=device)
            loss = compute_simpo_loss(lp_w, lp_l, beta=beta, gamma=gamma)
            (loss / acc_steps).backward()
            ep_losses.append(float(loss.detach().cpu().item()))
            ep_margins.append(float((lp_w - lp_l).detach().cpu().item()))
            global_idx += 1
            if global_idx % acc_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if global_idx % acc_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        mean_l = round(sum(ep_losses) / max(1, len(ep_losses)), 4)
        mean_m = round(sum(ep_margins) / max(1, len(ep_margins)), 4)
        win_rate = round(sum(1 for m in ep_margins if m > 0) / max(1, len(ep_margins)), 4)
        simpo_losses.append({"epoch": ep, "mean_loss": mean_l, "mean_margin": mean_m, "pref_win_rate": win_rate})
        print(f"[Stage 2 SimPO] epoch={ep}/{epochs_simpo} | mean_loss={mean_l} | mean_margin={mean_m:+.4f} | pref_win_rate={win_rate:.1%}", flush=True)

    simpo_peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    simpo_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(simpo_out))
    tokenizer.save_pretrained(str(simpo_out))
    simpo_elapsed = round(time.time() - t2, 1)

    report = {
        "version": "paigen-v12",
        "base_model": base_id,
        "init_adapter": str(init_adapter),
        "gpu": pf["gpu_name"],
        "sft": {
            "rows_train": len(train_ds),
            "rows_eval": len(eval_ds),
            "steps": eff_steps,
            "train_loss": round(float(tr_out.training_loss), 4),
            "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
            "peak_vram_gb": sft_peak_vram,
            "elapsed_s": sft_elapsed,
            "adapter_dir": str(sft_out),
        },
        "simpo": {
            "pairs": len(pairs),
            "beta": beta,
            "gamma": gamma,
            "lr": lr_simpo,
            "epochs": simpo_losses,
            "peak_vram_gb": simpo_peak_vram,
            "elapsed_s": simpo_elapsed,
            "adapter_dir": str(simpo_out),
        },
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[v12] COMPLETE in {report['total_elapsed_s']}s -> {report_path}", flush=True)


if __name__ == "__main__":
    main()

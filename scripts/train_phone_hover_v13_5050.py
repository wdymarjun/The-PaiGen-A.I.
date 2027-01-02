"""
PaiGen Phone Auto-Hover Controller v13 — RTX 5050 GPU Trainer
Warm-starts from `output/paigen_v12_simpo_lora` (already 16/16 raw OOD!),
runs focused Stage 1 rsLoRA + NEFTune SFT -> Stage 2 SimPO on real vivo V29 5G
multi-step phone hover trajectories, stuck-screen recovery, Privacy Shield, and HITL pauses.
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
    init_adapter = ROOT / "output" / "paigen_v12_simpo_lora"
    out_dir = ROOT / "output" / "paigen_hover_v13_lora"
    sft_data = ROOT / "output" / "datasets" / "phone_hover_v13_sft.jsonl"
    simpo_data = ROOT / "output" / "datasets" / "phone_hover_v13_simpo.jsonl"
    report_path = ROOT / "output" / "eval_reports" / "phone_hover_v13_training_report.json"

    pf = preflight_blackwell(require_gpu=True, min_free_vram_gb=5.0)
    use_bf16 = bool(pf["bf16_supported"])
    print(f"[hover-v13] Preflight OK: {pf['gpu_name']} | free VRAM={pf['vram_free_gb']} GB | bf16={use_bf16}", flush=True)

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

    # Stage 1: Focused rsLoRA SFT on phone hover trajectories
    raw_ds = load_dataset("json", data_files=str(sft_data), split="train")
    split = raw_ds.train_test_split(test_size=0.1, seed=2027)

    def _fmt(ex):
        return {"text": format_chat_text(tokenizer, ex["messages"], add_generation_prompt=False, enable_thinking=False)}

    train_ds = split["train"].map(_fmt, remove_columns=list(split["train"].column_names))
    eval_ds = split["test"].map(_fmt, remove_columns=list(split["test"].column_names))
    eff_steps = max(24, min(36, (len(train_ds) + 7) // 8))
    print(f"[Stage 1 SFT] {len(train_ds)} train / {len(eval_ds)} eval | steps={eff_steps}", flush=True)

    SFTConfig = getattr(trl, "SFTConfig")
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "warmup_steps": 3,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 0.3,
        "max_steps": eff_steps,
        "learning_rate": 3.5e-5,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "neftune_noise_alpha": 4.0,
        "eval_strategy": "no",
        "save_strategy": "no",
        "logging_steps": 5,
        "report_to": "none",
        "dataset_text_field": "text",
        "max_length": 512,
        "max_seq_length": 512,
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
    t1 = time.time()
    torch.cuda.reset_peak_memory_stats()
    tr_out = trainer.train()
    ev_out = trainer.evaluate()
    sft_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    sft_s = round(time.time() - t1, 1)
    print(f"[Stage 1 SFT] DONE in {sft_s}s | train_loss={tr_out.training_loss:.4f} | eval_loss={ev_out.get('eval_loss',0):.4f} | peak_vram={sft_vram} GB", flush=True)

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: SimPO margin alignment on hover/recovery/safety contrast pairs
    t2 = time.time()
    pairs = [json.loads(ln) for ln in simpo_data.read_text(encoding="utf-8").splitlines() if ln.strip()]
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-6, weight_decay=0.01)
    model.train()
    simpo_hist = []
    acc = 2
    optimizer.zero_grad(set_to_none=True)
    step_i = 0
    for ep in range(1, 3):
        ls, ms = [], []
        for row in pairs:
            p_txt = format_chat_text(
                tokenizer,
                [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            lp_w, _ = _seq_avg_logp_and_nll(model, tokenizer, p_txt, row["chosen"], max_length=576, device=device)
            lp_l, _ = _seq_avg_logp_and_nll(model, tokenizer, p_txt, row["rejected"], max_length=576, device=device)
            loss = compute_simpo_loss(lp_w, lp_l, beta=2.0, gamma=0.8)
            (loss / acc).backward()
            ls.append(float(loss.detach().cpu().item()))
            ms.append(float((lp_w - lp_l).detach().cpu().item()))
            step_i += 1
            if step_i % acc == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if step_i % acc != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        rec = {
            "epoch": ep,
            "mean_loss": round(sum(ls) / len(ls), 4),
            "mean_margin": round(sum(ms) / len(ms), 4),
            "pref_win_rate": round(sum(1 for m in ms if m > 0) / len(ms), 4),
        }
        simpo_hist.append(rec)
        print(f"[Stage 2 SimPO] ep={ep}/2 | loss={rec['mean_loss']} | margin={rec['mean_margin']:+.4f} | win={rec['pref_win_rate']:.1%}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    report = {
        "model": "paigen-hover-v13",
        "init_adapter": str(init_adapter),
        "sft": {"train_rows": len(train_ds), "eval_rows": len(eval_ds), "steps": eff_steps, "train_loss": round(float(tr_out.training_loss), 4), "eval_loss": round(float(ev_out.get("eval_loss", 0)), 4), "peak_vram_gb": sft_vram, "elapsed_s": sft_s},
        "simpo": {"pairs": len(pairs), "epochs": simpo_hist, "elapsed_s": round(time.time() - t2, 1)},
        "adapter_dir": str(out_dir),
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[hover-v13] COMPLETE in {report['total_elapsed_s']}s -> {report_path}", flush=True)


if __name__ == "__main__":
    main()

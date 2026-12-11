"""
PaiGen AI: Targeted 4-bit QLoRA DPO Alignment Script
Architect: Arjun Singh

Applies lightweight reference-free Direct Preference Optimization (`DPOTrainer`)
directly on top of an SFT LoRA adapter to eliminate subtle boundary leaks,
cross-language script bleed, garbled transliterations, and simulated tool hallucinations,
then merges clean safetensors for GGUF quantization.
"""

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.train_lora import _export_dequantized_merged_hf


def run_dpo(
    base_model_id: str = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    adapter_init: str = "./output/paigen-7b-v59-lora",
    dpo_path: str = "./data/dpo_pairs.jsonl",
    output_dir: str = "./output/paigen-7b-v59-dpo-lora",
    export_merged_dir: str = "./output/paigen-7b-v59-dpo-merged",
    lr: float = 5e-6,
    beta: float = 0.1,
    epochs: int = 3,
):
    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for DPO training")

    raw_rows = [json.loads(l) for l in Path(dpo_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    paired = [r for r in raw_rows if r.get("prompt") and r.get("chosen") and r.get("rejected")]
    if not paired:
        raise ValueError(f"No valid paired DPO rows in {dpo_path}")

    use_bf16 = torch.cuda.is_bf16_supported()
    cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    has_quant_cfg = getattr(cfg, "quantization_config", None) is not None

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if not has_quant_cfg:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    print(f"[*] Loading 4-bit base + SFT adapter ({adapter_init}) for DPO alignment ({len(paired)} pairs)...")
    model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, adapter_init, is_trainable=True)

    call_sys = (
        "You are PaiGen AI v5.9 Call Guardian on [CHANNEL: CALL]. Emit ONLY "
        '<meta tier="1|2|3|4" psych="PANIC|ANXIOUS|HOSTILE|SCAM|VAGUE|WARM" action="ESCALATE|EXTRACT|LOG_CALLBACK|TERMINATE" /> '
        "and <say>...</say>. English callers get English <say>; Hindi/Hinglish callers get natural Devanagari Hindi."
    )
    core_sys = (
        "You are PaiGen AI v5.9, Arjun Singh's 100% local multimodal executive assistant. "
        "Mirror exact user script/language, never invent live tool/PR/star counts, never invent thermal hardware, and never emit XML tags outside [CHANNEL: CALL]."
    )

    records = []
    for row in paired:
        prompt_txt = row["prompt"].strip()
        sys_txt = call_sys if "[CHANNEL: CALL]" in prompt_txt else core_sys
        formatted_prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": prompt_txt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        eos = tokenizer.eos_token or "<|im_end|>"
        records.append({
            "prompt": formatted_prompt,
            "chosen": row["chosen"].strip() + eos,
            "rejected": row["rejected"].strip() + eos,
        })

    ds = Dataset.from_list(records)

    dpo_params = inspect.signature(DPOConfig.__init__).parameters
    cfg_kwargs = {
        "output_dir": output_dir,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "num_train_epochs": epochs,
        "beta": beta,
        "max_length": 768,
        "max_prompt_length": 384,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "logging_steps": 2,
        "save_strategy": "no",
        "report_to": "none",
        "remove_unused_columns": False,
    }
    args = DPOConfig(**{k: v for k, v in cfg_kwargs.items() if k in dpo_params})

    trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    t_kwargs = {"model": model, "ref_model": None, "args": args, "train_dataset": ds}
    if "processing_class" in trainer_params:
        t_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        t_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**t_kwargs)
    print(f"[*] Running DPO alignment ({epochs} epochs, lr={lr}, beta={beta})...")
    trainer.train()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    print(f"[+] Saved DPO-aligned LoRA adapter -> {out_path}")

    if export_merged_dir:
        merged_model = trainer.model
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        merge_dtype = torch.bfloat16 if use_bf16 else torch.float16
        _export_dequantized_merged_hf(merged_model, tokenizer, Path(export_merged_dir), merge_dtype)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PaiGen DPO Alignment Runner")
    p.add_argument("--adapter-init", default="./output/paigen-7b-v59-lora")
    p.add_argument("--dpo", default="./data/dpo_pairs.jsonl")
    p.add_argument("--output", default="./output/paigen-7b-v59-dpo-lora")
    p.add_argument("--export-merged", default="./output/paigen-7b-v59-dpo-merged")
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    run_dpo(
        adapter_init=a.adapter_init,
        dpo_path=a.dpo,
        output_dir=a.output,
        export_merged_dir=a.export_merged,
        lr=a.lr,
        beta=a.beta,
        epochs=a.epochs,
    )

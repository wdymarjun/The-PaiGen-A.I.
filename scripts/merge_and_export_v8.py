"""
Low-RAM streaming merge of PaiGen v8 (`rsLoRA + NEFTune` SFT -> `SimPO`) directly into
2GB safetensors shards -> F16 GGUF -> `llama-imatrix` calibration -> `Q4_K_M` GGUF.
Peak system RAM < 3.5 GB (safe on 7 GB free RAM).
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.export_imatrix_v9 import build_imatrix_calibration_txt


def main() -> None:
    import torch
    from peft import PeftModel
    from peft.tuners.lora.bnb import Linear4bit as PeftBnbLinear4bit
    from peft.utils.integrations import dequantize_bnb_weight
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    base_id = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
    adapter_dir = ROOT / "output" / "paigen_v8_simpo_lora"
    merged_dir = ROOT / "output" / "paigen_v8_merged_hf"
    work_dir = ROOT / "output" / "imatrix"
    work_dir.mkdir(parents=True, exist_ok=True)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading 4-bit base + SimPO rsLoRA adapter on GPU...")
    tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(base_id, device_map="auto", trust_remote_code=True)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
    peft_model.eval()

    # Collect clean FP16 tensors and flush every ~1.8 GB directly to disk shard!
    print("[2/4] Streaming dequantized + rsLoRA-merged FP16 shards to disk...")
    merge_dtype = torch.float16
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 1
    max_shard_bytes = int(1.85 * 1024**3)
    weight_map: dict[str, str] = {}
    total_size = 0
    shard_files: list[tuple[str, dict[str, str]]] = []

    def _flush() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        fname = f"model-{shard_idx:05d}.safetensors"
        fpath = merged_dir / fname
        save_file(shard_tensors, str(fpath), metadata={"format": "pt"})
        for k in shard_tensors:
            weight_map[k] = fname
        print(f"    wrote {fname} ({len(shard_tensors)} tensors, {shard_bytes / (1024**3):.2f} GB)")
        shard_tensors.clear()
        shard_bytes = 0
        shard_idx += 1
        gc.collect()

    def _add(name: str, tensor: torch.Tensor) -> None:
        nonlocal shard_bytes, total_size
        t_cpu = tensor.detach().to(device="cpu", dtype=merge_dtype).contiguous()
        nbytes = t_cpu.numel() * t_cpu.element_size()
        if shard_tensors and shard_bytes + nbytes > max_shard_bytes:
            _flush()
        shard_tensors[name] = t_cpu
        shard_bytes += nbytes
        total_size += nbytes

    core = peft_model.base_model.model
    # Iterate every named module and collect leaves once (PeftBnbLinear4bit merged in-place to tensor!)
    visited_prefixes: set[str] = set()
    with torch.no_grad():
        for name, mod in core.named_modules():
            if any(name.startswith(p + ".") for p in visited_prefixes):
                continue
            if isinstance(mod, PeftBnbLinear4bit):
                visited_prefixes.add(name)
                w_bnb = mod.get_base_layer().weight
                w_fp = dequantize_bnb_weight(w_bnb, state=w_bnb.quant_state).to(dtype=merge_dtype)
                for ad in mod.active_adapters:
                    if ad in mod.lora_A:
                        w_fp = w_fp + mod.get_delta_weight(ad).to(dtype=merge_dtype)
                _add(f"{name}.weight", w_fp)
                bias = getattr(mod.get_base_layer(), "bias", None)
                if bias is not None:
                    _add(f"{name}.bias", bias)
                del w_fp
            else:
                for p_name, param in mod.named_parameters(recurse=False):
                    # Skip nested LoRA params & bitsandbytes buffers
                    if "lora_" in name or "lora_" in p_name:
                        continue
                    _add(f"{name}.{p_name}" if name else p_name, param)

    _flush()

    # Write clean safetensors index + unquantized config + tokenizer
    idx_path = merged_dir / "model.safetensors.index.json"
    idx_path.write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    cfg = core.config.to_dict()
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "float16"
    (merged_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tokenizer.save_pretrained(str(merged_dir))

    # Free GPU completely before llama.cpp steps
    del peft_model, base_model, core
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    merged HF ready ({total_size / (1024**3):.2f} GB) in {time.time() - t0:.1f}s")

    # Convert merged HF -> F16 GGUF
    f16_gguf = work_dir / "paigen-v8-f16.gguf"
    q4_gguf = work_dir / "paigen-v8-q4_k_m.gguf"
    imatrix_file = work_dir / "paigen-v8.imatrix"
    calib_txt = work_dir / "paigen_v8_calibration.txt"

    build_imatrix_calibration_txt(
        [
            ROOT / "output" / "datasets" / "v8_sft_dedup.jsonl",
            ROOT / "training" / "paigen_v81_phone_skill_dataset.jsonl",
        ],
        calib_txt,
        max_samples=160,
    )

    print("[3/4] Converting merged HF -> F16 GGUF...")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "output" / "tools" / "llama_src" / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    print("[4/4] Running llama-imatrix + llama-quantize (--imatrix --leave-output-tensor Q4_K_M)...")
    subprocess.run(
        [
            str(ROOT / "output" / "tools" / "llama" / "llama-imatrix.exe"),
            "-m", str(f16_gguf),
            "-f", str(calib_txt),
            "-o", str(imatrix_file),
            "--chunks", "12",
            "-ngl", "0",
            "-t", "8",
        ],
        check=True,
    )
    subprocess.run(
        [
            str(ROOT / "output" / "tools" / "llama" / "llama-quantize.exe"),
            "--leave-output-tensor",
            "--imatrix", str(imatrix_file),
            str(f16_gguf),
            str(q4_gguf),
            "Q4_K_M",
        ],
        check=True,
    )
    # Clean huge intermediates to keep laptop SSD tidy
    if f16_gguf.exists():
        f16_gguf.unlink()
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    print(f"DONE_V8_GGUF: {q4_gguf} ({q4_gguf.stat().st_size / (1024**3):.2f} GB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

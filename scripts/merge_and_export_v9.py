"""
Parameterized low-RAM streaming merge of PaiGen v9 (`rsLoRA + NEFTune` SFT -> `SimPO`)
into 2GB safetensors shards -> F16 GGUF -> `llama-imatrix` calibration -> `Q4_K_M` GGUF.
Peak system RAM < 3.5 GB (safe on RTX 5050 laptops).
"""

from __future__ import annotations

import argparse
import gc
import json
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
    p = argparse.ArgumentParser(description="Streaming FP16 merge + llama-imatrix Q4_K_M export for PaiGen v9")
    p.add_argument("--base", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    p.add_argument("--adapter", default=str(ROOT / "output" / "paigen_v9_simpo_lora"))
    p.add_argument("--out-gguf", default=str(ROOT / "output" / "imatrix" / "paigen-v9-q4_k_m.gguf"))
    p.add_argument("--calib-jsonl", nargs="*", default=[str(ROOT / "output" / "datasets" / "v9_full_sft.jsonl")])
    p.add_argument("--chunks", type=int, default=14)
    p.add_argument("--max-samples", type=int, default=180)
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from peft.tuners.lora.bnb import Linear4bit as PeftBnbLinear4bit
    from peft.utils.integrations import dequantize_bnb_weight
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    adapter_dir = Path(args.adapter)
    q4_gguf = Path(args.out_gguf)
    merged_dir = ROOT / "output" / "paigen_v9_merged_hf"
    work_dir = q4_gguf.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading 4-bit base ({args.base}) + adapter ({adapter_dir}) on GPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base, device_map="auto", trust_remote_code=True)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
    peft_model.eval()

    print("[2/4] Streaming dequantized + rsLoRA-merged FP16 shards to disk...", flush=True)
    merge_dtype = torch.float16
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 1
    max_shard_bytes = int(1.85 * 1024**3)
    weight_map: dict[str, str] = {}
    total_size = 0

    def _flush() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        fname = f"model-{shard_idx:05d}.safetensors"
        fpath = merged_dir / fname
        save_file(shard_tensors, str(fpath), metadata={"format": "pt"})
        for k in shard_tensors:
            weight_map[k] = fname
        print(f"    wrote {fname} ({len(shard_tensors)} tensors, {shard_bytes / (1024**3):.2f} GB)", flush=True)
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
                    if "lora_" in name or "lora_" in p_name:
                        continue
                    _add(f"{name}.{p_name}" if name else p_name, param)

    _flush()
    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    cfg = core.config.to_dict()
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "float16"
    (merged_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tokenizer.save_pretrained(str(merged_dir))

    del peft_model, base_model, core
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    merged HF ready ({total_size / (1024**3):.2f} GB) in {time.time() - t0:.1f}s", flush=True)

    f16_gguf = work_dir / "paigen-v9-f16.gguf"
    imatrix_file = work_dir / "paigen-v9.imatrix"
    calib_txt = work_dir / "paigen_v9_calibration.txt"

    build_imatrix_calibration_txt([Path(x) for x in args.calib_jsonl], calib_txt, max_samples=args.max_samples)

    print("[3/4] Converting merged HF -> F16 GGUF...", flush=True)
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

    print(f"[4/4] Running llama-imatrix ({args.chunks} chunks) + llama-quantize (--leave-output-tensor --imatrix Q4_K_M)...", flush=True)
    subprocess.run(
        [
            str(ROOT / "output" / "tools" / "llama" / "llama-imatrix.exe"),
            "-m", str(f16_gguf),
            "-f", str(calib_txt),
            "-o", str(imatrix_file),
            "--chunks", str(args.chunks),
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

    if f16_gguf.exists():
        f16_gguf.unlink()
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    print(f"DONE_V9_GGUF: {q4_gguf} ({q4_gguf.stat().st_size / (1024**3):.2f} GB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

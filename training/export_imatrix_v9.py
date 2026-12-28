"""
PaiGen AI v9: Zero-Double-Quant Export, `imatrix` Calibration & Safe Candidate Import.
Architect: Arjun Singh

Uses local tools already present in `output/tools/`:
- `llama_src/convert_lora_to_gguf.py` (direct LoRA -> GGUF adapter, zero double-quant!)
- `llama_src/convert_hf_to_gguf.py`   (FP16/BF16 merged HF -> GGUF)
- `llama/llama-imatrix.exe`           (calibration importance matrix on real PaiGen prompts)
- `llama/llama-quantize.exe`          (`--imatrix` + `--leave-output-tensor` -> Q4_K_M / IQ4_XS)

Safety guarantees:
- Checks free physical RAM before heavy merge steps.
- NEVER writes directly to `paigen-ai`, `paigen-ai:latest`, or any `*-rollback*`/`*-backup*` tag.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.qlora_v9_config import get_free_ram_gb, resolve_preset, resolve_safe_ollama_tag

LLAMA_IMATRIX = ROOT / "output" / "tools" / "llama" / "llama-imatrix.exe"
LLAMA_QUANTIZE = ROOT / "output" / "tools" / "llama" / "llama-quantize.exe"
CONVERT_HF = ROOT / "output" / "tools" / "llama_src" / "convert_hf_to_gguf.py"
CONVERT_LORA = ROOT / "output" / "tools" / "llama_src" / "convert_lora_to_gguf.py"


def build_imatrix_calibration_txt(jsonl_sources: List[Path], output_txt: Path, max_samples: int = 240) -> Dict[str, Any]:
    """
    Compiles a plain-text calibration corpus from real deduplicated PaiGen ChatML examples
    so `llama-imatrix.exe` weights JSON/router/safety tensors higher during quantization.
    """
    blocks: List[str] = []
    seen: set[str] = set()
    for src in jsonl_sources:
        if not src.exists():
            continue
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = obj.get("messages") or []
            if len(msgs) < 2:
                continue
            parts = []
            for m in msgs:
                if isinstance(m, dict) and m.get("content"):
                    parts.append(f"<|im_start|>{m.get('role', 'user')}\n{str(m['content']).strip()}<|im_end|>")
            text = "\n".join(parts)
            if not text or text in seen:
                continue
            seen.add(text)
            blocks.append(text)
            if len(blocks) >= max_samples:
                break
        if len(blocks) >= max_samples:
            break

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return {"output_txt": str(output_txt), "samples": len(blocks), "bytes": output_txt.stat().st_size}


def build_lora_adapter_gguf_cmd(adapter_dir: Path, out_gguf: Path, outtype: str = "f16") -> List[str]:
    return [sys.executable, str(CONVERT_LORA), str(adapter_dir), "--outfile", str(out_gguf), "--outtype", outtype]


def build_imatrix_cmd(base_gguf: Path, calib_txt: Path, out_imatrix: Path, chunks: int = 24) -> List[str]:
    return [
        str(LLAMA_IMATRIX),
        "-m", str(base_gguf),
        "-f", str(calib_txt),
        "-o", str(out_imatrix),
        "--chunks", str(chunks),
    ]


def build_quantize_cmd(
    src_f16_gguf: Path,
    out_quant_gguf: Path,
    quant_type: str = "Q4_K_M",
    imatrix_path: Path | None = None,
    leave_output_tensor: bool = True,
) -> List[str]:
    if quant_type not in ("Q4_K_M", "IQ4_XS", "Q5_K_M", "Q8_0"):
        raise ValueError(f"Unsupported quant type '{quant_type}'. Choose Q4_K_M, IQ4_XS, Q5_K_M, or Q8_0.")
    cmd = [str(LLAMA_QUANTIZE)]
    if leave_output_tensor:
        cmd.append("--leave-output-tensor")
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    cmd.extend([str(src_f16_gguf), str(out_quant_gguf), quant_type])
    return cmd


def export_pipeline(
    profile: str = "qwen3_4b_router",
    adapter_dir: Path | None = None,
    merged_dir: Path | None = None,
    base_f16_gguf: Path | None = None,
    quant_type: str = "Q4_K_M",
    candidate_tag: str = "",
    execute: bool = False,
) -> Dict[str, Any]:
    preset = resolve_preset(profile)
    safe_tag = resolve_safe_ollama_tag(candidate_tag or preset.recommended_candidate_tag)
    free_ram = get_free_ram_gb()

    calib_sources = [
        ROOT / "output" / "datasets" / f"{preset.key}_v9_dedup.jsonl",
        ROOT / "training" / "paigen_v81_phone_skill_dataset.jsonl",
        ROOT / "training" / "paigen_v8_disciplined_dataset.jsonl",
    ]
    calib_txt = ROOT / "output" / "imatrix" / f"{preset.key}_calibration.txt"
    calib_info = build_imatrix_calibration_txt(calib_sources, calib_txt)

    work_dir = ROOT / "output" / "imatrix"
    work_dir.mkdir(parents=True, exist_ok=True)
    commands: List[List[str]] = []

    if adapter_dir is not None and not merged_dir:
        adapter_gguf = work_dir / f"{preset.key}-v9-lora.gguf"
        commands.append(build_lora_adapter_gguf_cmd(adapter_dir, adapter_gguf))

    f16_path = base_f16_gguf or (work_dir / f"{preset.key}-v9-f16.gguf")
    if merged_dir is not None:
        if 0 < free_ram < preset.merge_min_free_ram_gb and execute:
            raise RuntimeError(
                f"RAM safety guard aborted export: {free_ram:.1f} GB free < {preset.merge_min_free_ram_gb:.1f} GB needed. "
                "Close heavy apps (Blender/browsers) and retry."
            )
        commands.append([sys.executable, str(CONVERT_HF), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"])

    imatrix_file = work_dir / f"{preset.key}.imatrix"
    quant_gguf = work_dir / f"{preset.key}-v9-{quant_type.lower()}.gguf"
    if base_f16_gguf or merged_dir:
        commands.append(build_imatrix_cmd(f16_path, calib_txt, imatrix_file))
        commands.append(build_quantize_cmd(f16_path, quant_gguf, quant_type=quant_type, imatrix_path=imatrix_file))

    plan: Dict[str, Any] = {
        "stage": "export_imatrix_v9",
        "preset": preset.key,
        "safe_candidate_tag": safe_tag,
        "quant_type": quant_type,
        "free_ram_gb": free_ram,
        "min_ram_gb_for_merge": preset.merge_min_free_ram_gb,
        "calibration": calib_info,
        "tools_available": {
            "llama_imatrix": LLAMA_IMATRIX.exists(),
            "llama_quantize": LLAMA_QUANTIZE.exists(),
            "convert_hf_to_gguf": CONVERT_HF.exists(),
            "convert_lora_to_gguf": CONVERT_LORA.exists(),
        },
        "commands": [" ".join(c) for c in commands],
        "executed": False,
    }
    if execute:
        for cmd in commands:
            proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
        plan["executed"] = True
    return plan


def main() -> None:
    p = argparse.ArgumentParser(description="PaiGen v9 imatrix / Zero-Double-Quant Export Pipeline")
    p.add_argument("--profile", default="qwen3_4b_router")
    p.add_argument("--adapter-dir", default="")
    p.add_argument("--merged-dir", default="")
    p.add_argument("--base-f16-gguf", default="")
    p.add_argument("--quant-type", default="Q4_K_M", choices=("Q4_K_M", "IQ4_XS", "Q5_K_M", "Q8_0"))
    p.add_argument("--candidate-tag", default="")
    p.add_argument("--execute", action="store_true", help="Actually run export commands (default: plan only)")
    a = p.parse_args()

    res = export_pipeline(
        profile=a.profile,
        adapter_dir=Path(a.adapter_dir) if a.adapter_dir else None,
        merged_dir=Path(a.merged_dir) if a.merged_dir else None,
        base_f16_gguf=Path(a.base_f16_gguf) if a.base_f16_gguf else None,
        quant_type=a.quant_type,
        candidate_tag=a.candidate_tag,
        execute=a.execute,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

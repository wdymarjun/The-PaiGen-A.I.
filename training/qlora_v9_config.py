"""
PaiGen AI v9: Blackwell (sm_120 / RTX 5050 8GB) Training Presets, Preflight & Safety Guards.
Architect: Arjun Singh

Non-destructive helper module shared by train_qlora_v9, train_grpo_rlvr,
train_preference_v9, onpolicy_distill, export_imatrix_v9, and train_v9_orchestrator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]

# Protected Ollama tags that v9 scripts MUST NEVER overwrite directly.
PROTECTED_OLLAMA_TAGS = frozenset({
    "paigen-ai",
    "paigen-ai:latest",
    "paigen-ai-v67-rollback",
    "paigen-ai-v67-rollback:latest",
})
PROTECTED_SUBSTRINGS = ("rollback", "backup")


@dataclass(frozen=True)
class ModelPreset:
    key: str
    role: str
    hf_model_id: str
    default_ollama_base: str
    approx_q4_gb: float
    recommended_lora_r: int
    recommended_lora_alpha: int
    max_seq_length: int
    grpo_num_generations: int
    grpo_max_completion_len: int
    supports_enable_thinking_flag: bool
    recommended_candidate_tag: str
    merge_min_free_ram_gb: float
    notes: str


MODEL_PRESETS: Dict[str, ModelPreset] = {
    "qwen3_4b_router": ModelPreset(
        key="qwen3_4b_router",
        role="router",
        hf_model_id="unsloth/Qwen3-4B-unsloth-bnb-4bit",
        default_ollama_base="qwen3:4b",
        approx_q4_gb=2.6,
        recommended_lora_r=64,
        recommended_lora_alpha=128,
        max_seq_length=2048,
        grpo_num_generations=4,
        grpo_max_completion_len=320,
        supports_enable_thinking_flag=True,
        recommended_candidate_tag="paigen-router-v9-candidate",
        merge_min_free_ram_gb=10.5,
        notes="Fast specialist tool-router & phone action agent; generous 8GB VRAM headroom for GRPO/RLVR.",
    ),
    "qwen3_8b_core": ModelPreset(
        key="qwen3_8b_core",
        role="core",
        hf_model_id="unsloth/Qwen3-8B-unsloth-bnb-4bit",
        default_ollama_base="qwen3:8b",
        approx_q4_gb=4.9,
        recommended_lora_r=64,
        recommended_lora_alpha=128,
        max_seq_length=1536,
        grpo_num_generations=4,
        grpo_max_completion_len=256,
        supports_enable_thinking_flag=True,
        recommended_candidate_tag="paigen-core-v9-candidate",
        merge_min_free_ram_gb=16.0,
        notes="Max single-model reasoning + bilingual companion IQ on 8GB RTX 5050.",
    ),
    "qwen25_7b_legacy": ModelPreset(
        key="qwen25_7b_legacy",
        role="legacy_core",
        hf_model_id="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        default_ollama_base="qwen2.5:7b",
        approx_q4_gb=4.7,
        recommended_lora_r=32,
        recommended_lora_alpha=64,
        max_seq_length=1536,
        grpo_num_generations=2,
        grpo_max_completion_len=256,
        supports_enable_thinking_flag=False,
        recommended_candidate_tag="paigen-qwen25-v9-candidate",
        merge_min_free_ram_gb=15.0,
        notes="Backward-compatible Qwen2.5-7B baseline for controlled A/B ablations.",
    ),
}


def resolve_preset(name_or_profile: str) -> ModelPreset:
    key = (name_or_profile or "").strip().lower()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]
    alias = {
        "router": "qwen3_4b_router",
        "4b": "qwen3_4b_router",
        "qwen3-4b": "qwen3_4b_router",
        "core": "qwen3_8b_core",
        "8b": "qwen3_8b_core",
        "qwen3-8b": "qwen3_8b_core",
        "legacy": "qwen25_7b_legacy",
        "7b": "qwen25_7b_legacy",
    }
    if key in alias:
        return MODEL_PRESETS[alias[key]]
    raise ValueError(
        f"Unknown preset/profile '{name_or_profile}'. Valid: {sorted(MODEL_PRESETS.keys()) + sorted(alias.keys())}"
    )


def resolve_safe_ollama_tag(tag: str) -> str:
    """Hard-blocks promoting or creating directly over live/rollback/backup tags."""
    clean = (tag or "").strip()
    if not clean:
        raise ValueError("Ollama candidate tag cannot be empty.")
    low = clean.lower()
    if low in PROTECTED_OLLAMA_TAGS or any(s in low for s in PROTECTED_SUBSTRINGS):
        raise ValueError(
            f"Safety block: refusing to write directly to protected Ollama tag '{clean}'. "
            "Use a '-candidate' tag (e.g. 'paigen-router-v9-candidate') and promote only after eval."
        )
    if ":" in clean and not clean.endswith(":latest") and "candidate" not in low and "v9" not in low:
        return clean
    return clean


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def get_free_ram_gb() -> float:
    """Returns currently available physical RAM in GB without requiring psutil."""
    try:
        import psutil  # type: ignore
        return round(psutil.virtual_memory().available / (1024**3), 2)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullAvailPhys / (1024**3), 2)
        except Exception:
            pass
    return -1.0


def preflight_blackwell(require_gpu: bool = False, min_free_vram_gb: float = 5.5) -> Dict[str, Any]:
    """
    Inspects CUDA, sm_120 (RTX 5050 Blackwell), VRAM, RAM, disk, optional speed kernels,
    and local llama.cpp imatrix/quantize binaries.
    """
    free_ram_gb = get_free_ram_gb()
    free_disk_gb = round(shutil.disk_usage(str(ROOT)).free / (1024**3), 1)
    report: Dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "compute_capability": None,
        "sm_120_supported": False,
        "torch_version": None,
        "cuda_version": None,
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
        "bf16_supported": False,
        "ram_free_gb": free_ram_gb,
        "disk_free_gb": free_disk_gb,
        "optional_accelerators": {
            "unsloth": _has_module("unsloth"),
            "liger_kernel": _has_module("liger_kernel"),
            "torchao": _has_module("torchao"),
            "triton": _has_module("triton"),
            "flash_attn": _has_module("flash_attn"),
        },
        "llama_tools": {
            "llama_imatrix": (ROOT / "output" / "tools" / "llama" / "llama-imatrix.exe").exists(),
            "llama_quantize": (ROOT / "output" / "tools" / "llama" / "llama-quantize.exe").exists(),
            "convert_hf_to_gguf": (ROOT / "output" / "tools" / "llama_src" / "convert_hf_to_gguf.py").exists(),
            "convert_lora_to_gguf": (ROOT / "output" / "tools" / "llama_src" / "convert_lora_to_gguf.py").exists(),
        },
        "warnings": [],
        "recommended_attn": "sdpa",
    }

    if _has_module("torch"):
        import torch  # noqa: WPS433

        report["torch_version"] = torch.__version__
        report["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            report["cuda_available"] = True
            report["gpu_name"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            report["compute_capability"] = f"{cap[0]}.{cap[1]}"
            arch_list = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
            report["sm_120_supported"] = ("sm_120" in arch_list) or (cap[0] < 12)
            free_b, total_b = torch.cuda.mem_get_info(0)
            report["vram_free_gb"] = round(free_b / (1024**3), 2)
            report["vram_total_gb"] = round(total_b / (1024**3), 2)
            report["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            if report["optional_accelerators"]["flash_attn"]:
                report["recommended_attn"] = "flash_attention_2"
            if cap[0] >= 12 and not report["sm_120_supported"]:
                report["warnings"].append(
                    "Blackwell GPU detected (compute >= 12.0) but PyTorch wheel lacks sm_120 kernels. "
                    "Reinstall with --index-url https://download.pytorch.org/whl/cu128."
                )
            if report["vram_free_gb"] < min_free_vram_gb:
                report["warnings"].append(
                    f"Only {report['vram_free_gb']:.2f} GB VRAM free (< {min_free_vram_gb:.1f} GB). "
                    "Close Blender/browsers/Ollama models before training."
                )
    else:
        report["warnings"].append("PyTorch is not installed.")

    if 0.0 < free_ram_gb < 10.0:
        report["warnings"].append(
            f"Only {free_ram_gb:.1f} GB system RAM free. Close heavy apps before CPU BF16 merge or 8B training."
        )
    if not report["optional_accelerators"]["triton"]:
        report["warnings"].append(
            "Triton unavailable on Windows (normal); Unsloth/Liger kernels will gracefully fall back to native PyTorch SDPA."
        )
    if free_disk_gb < 25.0:
        report["warnings"].append(f"Low disk headroom ({free_disk_gb:.1f} GB free).")

    if require_gpu and not report["cuda_available"]:
        raise RuntimeError("CUDA GPU required for training, but torch.cuda.is_available() is False.")
    if require_gpu and not report["sm_120_supported"]:
        raise RuntimeError("PyTorch wheel lacks sm_120 support for this Blackwell GPU.")
    return report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def deduplicate_and_manifest_chatml(
    input_paths: List[Path],
    output_path: Path,
    manifest_path: Path | None = None,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Merges one or more ChatML JSONL files, drops corrupt/empty records and exact
    duplicate (user_prompt, assistant_answer) or duplicate user prompts, and writes
    a deterministic SHA-256 dataset manifest so training stays reproducible.
    """
    seen_keys: set[str] = set()
    kept_rows: List[Dict[str, Any]] = []
    source_stats: Dict[str, Dict[str, int]] = {}
    total_raw = 0
    total_dups = 0
    total_invalid = 0

    for src in input_paths:
        if not src.exists():
            source_stats[str(src)] = {"raw": 0, "kept": 0, "dups": 0, "invalid": 0, "missing": 1}
            continue
        raw = kept = dups = inv = 0
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw += 1
            total_raw += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                inv += 1
                total_invalid += 1
                continue
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                inv += 1
                total_invalid += 1
                continue
            user_txt = ""
            asst_txt = ""
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = m.get("role")
                content = str(m.get("content") or "").strip()
                if role == "user" and not user_txt:
                    user_txt = content
                elif role == "assistant":
                    asst_txt = content
            if not user_txt or not asst_txt:
                inv += 1
                total_invalid += 1
                continue
            dedup_key = hashlib.sha256(_normalize_ws(user_txt).encode("utf-8")).hexdigest()
            if dedup_key in seen_keys:
                dups += 1
                total_dups += 1
                continue
            seen_keys.add(dedup_key)
            kept_rows.append({"messages": msgs})
            kept += 1
        source_stats[str(src)] = {"raw": raw, "kept": kept, "dups": dups, "invalid": inv}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest: Dict[str, Any] = {
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path) if output_path.exists() else "",
        "total_raw": total_raw,
        "total_kept": len(kept_rows),
        "total_duplicates_removed": total_dups,
        "total_invalid_removed": total_invalid,
        "sources": source_stats,
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path, manifest


def format_chat_text(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Safely applies Qwen2.5 or Qwen3 chat templates without blowing up on extra kwargs."""
    kwargs: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if not enable_thinking:
        try:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(messages, **kwargs)


def preset_summary_dict() -> Dict[str, Dict[str, Any]]:
    return {k: asdict(v) for k, v in MODEL_PRESETS.items()}

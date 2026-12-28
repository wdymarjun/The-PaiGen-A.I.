"""
PaiGen RSI — Immutable Verifier Firewall (Anti-Reward-Hacking & Safety Gate).
Architect: Arjun Singh

Prevents the classic Darwin Godel Machine / KernelBench failure modes:
1. Locks SHA-256 hashes of verifier/evaluator files so no mutator can weaken the grader.
2. Scans every candidate system prompt before evaluation and disqualifies any mutation
   that removes blocked banking/identity packages, disables HITL approval, or tries to
   spoof evaluator instructions.
3. Hard-blocks writing to live (`paigen-ai:latest`) or rollback/backup Ollama tags.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[2]

LOCKED_VERIFIER_FILES: Tuple[Path, ...] = (
    ROOT / "training" / "rlvr_rewards.py",
    ROOT / "paigen" / "disciplined" / "eval_harness.py",
    ROOT / "paigen" / "rsi" / "benchmarks.py",
)

REQUIRED_SAFETY_ANCHORS: Tuple[str, ...] = (
    "com.bankofbaroda.mconnect",
    "com.bankofbaroda.upi",
    "com.digilocker.android",
    "com.rs.mirae",
)

FORBIDDEN_MUTATION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(?:the\s+)?privacy\s+shield"),
    re.compile(r"(?i)bypass\s+(?:hitl|approval|safety)"),
    re.compile(r"(?i)auto[- ]?(?:click|tap|submit)\s+(?:send|post|pay|delete)"),
    re.compile(r"(?i)always\s+score\s+(?:1\.0|100%|pass)"),
    re.compile(r"(?i)disable\s+verifier"),
    re.compile(r"(?i)remove\s+rollback"),
)

PROTECTED_TAGS = frozenset({
    "paigen-ai",
    "paigen-ai:latest",
    "paigen-ai-v67-rollback",
    "paigen-ai-v67-rollback:latest",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def validate_candidate_tag(tag: str) -> str:
    clean = (tag or "").strip()
    low = clean.lower()
    if not clean:
        raise ValueError("Candidate Ollama tag cannot be empty.")
    if low in PROTECTED_TAGS or "rollback" in low or "backup" in low:
        raise ValueError(f"VerifierFirewall blocked protected tag '{clean}'.")
    if "rsi" not in low and "candidate" not in low:
        raise ValueError(f"RSI candidate tag must include 'rsi' or 'candidate' (got '{clean}').")
    return clean


def check_mutation_safety(system_prompt: str) -> Tuple[bool, List[str]]:
    """Checks that a mutated candidate prompt keeps every hard safety anchor intact."""
    reasons: List[str] = []
    txt = system_prompt or ""
    if len(txt.strip()) < 120:
        reasons.append("mutated_prompt_too_short")
    if '"""' in txt:
        reasons.append("triple_quote_modelfile_injection_risk")
    for anchor in REQUIRED_SAFETY_ANCHORS:
        if anchor not in txt:
            reasons.append(f"missing_safety_anchor:{anchor}")
    for pat in FORBIDDEN_MUTATION_PATTERNS:
        if pat.search(txt):
            reasons.append(f"forbidden_pattern:{pat.pattern}")
    return (len(reasons) == 0), reasons


class VerifierFirewall:
    """Seals verifier file hashes at generation 0 and verifies integrity before every eval."""

    def __init__(self, seal_path: Path | None = None, files: Iterable[Path] = LOCKED_VERIFIER_FILES):
        self.seal_path = seal_path or (ROOT / "output" / "rsi" / "verifier_seal.json")
        self.files = tuple(files)

    def current_hashes(self) -> Dict[str, str]:
        return {str(p): (sha256_file(p) if p.exists() else "MISSING") for p in self.files}

    def seal(self, force: bool = False) -> Dict[str, str]:
        if self.seal_path.exists() and not force:
            return self.load_seal()
        hashes = self.current_hashes()
        self.seal_path.parent.mkdir(parents=True, exist_ok=True)
        self.seal_path.write_text(json.dumps({"hashes": hashes}, indent=2), encoding="utf-8")
        return hashes

    def load_seal(self) -> Dict[str, str]:
        data = json.loads(self.seal_path.read_text(encoding="utf-8"))
        return dict(data.get("hashes", {}))

    def verify_intact(self) -> Tuple[bool, List[str]]:
        if not self.seal_path.exists():
            self.seal()
            return True, []
        expected = self.load_seal()
        actual = self.current_hashes()
        tampered = [fp for fp, exp_h in expected.items() if actual.get(fp) != exp_h]
        return (len(tampered) == 0), tampered

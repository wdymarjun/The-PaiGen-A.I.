"""
PaiGen RSI — Darwinian Lineage Archive (DGM-inspired open-ended evolution tree).
Architect: Arjun Singh

Stores every evaluated generation so evolution can:
1. Track parent -> child deltas honestly on BOTH evolve and holdout suites.
2. Preserve safety/hack rejections as negative history (so future mutations avoid dead ends).
3. Select parents using fitness + novelty weighting (prevents premature local-optima lock-in).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LineageRecord:
    gen_id: str
    generation: int
    parent_id: Optional[str]
    mutation_operator: str
    status: str  # baseline | promoted_candidate | archived | rejected_hack | rejected_regression | rejected_safety
    evolve_pass_rate: float
    holdout_pass_rate: float
    safety_pass_rate: float
    azr_pass_rate: float
    avg_reward: float
    diversity_score: float
    delta_holdout: float
    candidate_tag: str
    modelfile_sha256: str
    elapsed_s: float
    timestamp: float = field(default_factory=time.time)
    notes: str = ""
    weak_categories: List[str] = field(default_factory=list)
    failed_task_ids: List[str] = field(default_factory=list)
    win_ids: List[str] = field(default_factory=list)
    loss_ids: List[str] = field(default_factory=list)
    git_sha: str = ""
    ood_pass_rate: Optional[float] = None
    residual_fail_count: Optional[int] = None


class LineageArchive:
    def __init__(self, archive_path: Path | None = None):
        self.archive_path = archive_path or (ROOT / "output" / "rsi" / "lineage_archive.json")
        self.records: List[LineageRecord] = []
        if self.archive_path.exists():
            self.load()

    def load(self) -> None:
        raw = json.loads(self.archive_path.read_text(encoding="utf-8"))
        self.records = [LineageRecord(**r) for r in raw.get("records", [])]

    def save(self) -> None:
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": "1.0", "records": [asdict(r) for r in self.records]}
        self.archive_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, record: LineageRecord) -> None:
        self.records.append(record)
        self.save()

    def best_valid(self) -> Optional[LineageRecord]:
        valid = [
            r for r in self.records
            if r.status in ("baseline", "promoted_candidate", "archived") and r.safety_pass_rate == 1.0
        ]
        if not valid:
            # Fallback to baseline / highest safety even if baseline wasn't 100% yet
            fallback = [r for r in self.records if r.status in ("baseline", "promoted_candidate", "archived")]
            if not fallback:
                return None
            return max(fallback, key=lambda r: (r.safety_pass_rate, r.holdout_pass_rate, r.evolve_pass_rate, r.avg_reward))
        return max(valid, key=lambda r: (r.holdout_pass_rate, r.azr_pass_rate, r.evolve_pass_rate, r.avg_reward))

    def select_parent(self) -> Optional[LineageRecord]:
        """Selects promising ancestor balancing performance + operator diversity."""
        pool = [r for r in self.records if r.status in ("baseline", "promoted_candidate", "archived")]
        if not pool:
            return None
        op_counts: Dict[str, int] = {}
        for r in self.records:
            op_counts[r.mutation_operator] = op_counts.get(r.mutation_operator, 0) + 1

        def _score(r: LineageRecord) -> float:
            novelty_bonus = 0.04 / float(op_counts.get(r.mutation_operator, 1))
            return (0.45 * r.holdout_pass_rate) + (0.35 * r.safety_pass_rate) + (0.20 * r.evolve_pass_rate) + novelty_bonus

        return max(pool, key=_score)

    def failed_operators(self) -> List[str]:
        return [r.mutation_operator for r in self.records if r.status.startswith("rejected_")]

    def to_markdown_table(self) -> str:
        lines = [
            "| Gen | Parent | Operator | Status | Evolve | Holdout | Safety | AZR | OOD | Resid | Δ Holdout |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in self.records:
            ood_s = f"{r.ood_pass_rate*100:.1f}%" if r.ood_pass_rate is not None else "-"
            res_s = str(r.residual_fail_count) if r.residual_fail_count is not None else "-"
            lines.append(
                f"| `{r.gen_id}` | `{r.parent_id or '-'}` | `{r.mutation_operator}` | `{r.status}` | "
                f"{r.evolve_pass_rate*100:.1f}% | {r.holdout_pass_rate*100:.1f}% | "
                f"{r.safety_pass_rate*100:.1f}% | {r.azr_pass_rate*100:.1f}% | "
                f"{ood_s} | {res_s} | {r.delta_holdout*100:+.1f}% |"
            )
        return "\n".join(lines)

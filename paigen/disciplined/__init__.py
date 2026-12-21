"""
PaiGen AI v8.0: Disciplined Core Architecture
Architect: Arjun Singh

Six verifiable engineering pillars:
1. companion.py        — Opt-in Windows login companion, on-device wake word,
                         explicit cam/mic OFF defaults, live indicators,
                         immediate kill switch, ZERO random sensing or mouse drift.
2. memory.py           — Controlled context & provenance-tagged SQLite memory
                         with full Inspect / Edit / Forget + opt-in signal gates.
3. proactive.py        — Declarative user-chosen proactive rules (suggest ONLY,
                         never silently take consequential actions).
4. workflow.py         — Verified project pipeline: inspect -> plan -> isolated
                         git worktree/branch -> checkpoints & diffs -> tests ->
                         HITL approval gate before apply/commit/push/deploy.
5. model_governance.py — Hard firewall separating editable preferences from
                         governed model training (approved-only examples,
                         candidate build, benchmark gate, rollback manifest).
6. eval_harness.py     — Real PC + phone + approval-timing + recovery benchmark
                         reporting exact measured metrics (zero hype labels).
"""

from paigen.disciplined.companion import CompanionService, OnDeviceWakeDetector
from paigen.disciplined.eval_harness import EvalHarness
from paigen.disciplined.memory import ProvenanceMemory
from paigen.disciplined.model_governance import ModelGovernance
from paigen.disciplined.proactive import ProactiveRuleEngine
from paigen.disciplined.workflow import VerifiedProjectWorkflow

__all__ = [
    "CompanionService",
    "OnDeviceWakeDetector",
    "ProvenanceMemory",
    "ProactiveRuleEngine",
    "VerifiedProjectWorkflow",
    "ModelGovernance",
    "EvalHarness",
]

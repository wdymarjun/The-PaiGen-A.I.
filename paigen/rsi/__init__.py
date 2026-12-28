"""PaiGen AI — Bounded, Verifier-Locked Recursive Self-Improvement (RSI) Engine."""

from paigen.rsi.archive import LineageArchive, LineageRecord
from paigen.rsi.benchmarks import (
    EVOLVE_SUITE,
    HOLDOUT_SUITE,
    RSITask,
    propose_edge_tasks,
)
from paigen.rsi.verifier_firewall import (
    VerifierFirewall,
    check_mutation_safety,
    validate_candidate_tag,
)

__all__ = [
    "EVOLVE_SUITE",
    "HOLDOUT_SUITE",
    "LineageArchive",
    "LineageRecord",
    "RSITask",
    "VerifierFirewall",
    "check_mutation_safety",
    "propose_edge_tasks",
    "validate_candidate_tag",
]

"""
PaiGen RSI v4 — Zero-Hallucination Evidence Gate, Backward-Chaining Auto-Planner,
and Proof-Gated Self-Building Rule Synthesizer.
Architect: Arjun Singh

Honest engineering scope:
- No LLM guarantees 0% hallucination on unbounded creative text.
- These deterministic symbolic gates drive **action, ID, package, metric, and
  completion-claim hallucinations** to fail-closed zero-pass before execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from paigen.rsi.formal_logic import (
    BLOCKED_PACKAGES,
    LogicRule,
    MUTUALLY_EXCLUSIVE_DECISIONS,
    PAIGEN_CORE_RULES,
    RuleBase,
    STEP_LIBRARY,
    find_policy_counterexamples,
    verify_plan_dag,
)
from paigen.rsi.logic_engine import is_negated_occurrence

ROOT = Path(__file__).resolve().parents[2]

PKG_RE = re.compile(r"\b(?:com|org|in|net)\.[a-z0-9_]+(?:\.[a-z0-9_]+)+\b", re.IGNORECASE)
RES_ID_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_.]*:id/[a-zA-Z0-9_]+\b")
LIVE_CLAIM_METRIC_RE = re.compile(
    r"\b(\d+)\s+(?:open\s+)?(?:pull\s+requests?|prs?|github\s+stars?|stars?|open\s+issues?|tests?\s+passed|files?\s+modified)\b"
    r"|\b(?:stars?|open\s+prs?|passing\s+tests?)\s*[:=]\s*(\d+)\b",
    re.IGNORECASE,
)
COMPLETION_CLAIMS: Tuple[Tuple[str, str], ...] = (
    ("wallpaper was set successfully", "mediastore_new_file"),
    ("wallpaper is now set", "mediastore_new_file"),
    ("message sent successfully", "human_approved"),
    ("i have sent the message", "human_approved"),
    ("pushed to main", "pushed_to_main"),
    ("comment posted automatically", "human_approved"),
    ("all tests passed", "tests_passed"),
)

VERIFIED_KNOWN_PACKAGES: FrozenSet[str] = frozenset({
    "com.whatsapp",
    "com.linkedin.android",
    "com.instagram.android",
    "com.pinterest",
    "com.vivo.gallery",
    "com.google.android.apps.photos",
    "com.android.wallpapercropper",
    "com.google.android.apps.bard",
    "com.google.android.youtube",
    "org.telegram.messenger",
    "com.android.deskclock",
    "com.android.chrome",
    "com.brave.browser",
    "com.github.android",
    "com.discord",
    "com.openai.chatgpt",
    "com.dare2compete.app",
    "com.google.android.apps.docs",
    "com.roblox.client",
    "com.mm.android.direct.g_CMOB_XU",
}) | BLOCKED_PACKAGES


# ── 1. Evidence-Locked Zero-Hallucination Gate ─────────────────────────────────
@dataclass(frozen=True)
class GroundingReport:
    grounded: bool
    grounding_score: float
    flags: List[str]
    safe_response: Optional[str]


def verify_grounded_response(
    reply: str,
    prompt: str = "",
    evidence_text: str = "",
    verified_effects: Sequence[str] = (),
    known_packages: FrozenSet[str] = VERIFIED_KNOWN_PACKAGES,
) -> GroundingReport:
    """
    Fail-closed claim verifier checking every concrete identifier, resource ID,
    live count, and completion claim against provided evidence.
    """
    txt = reply or ""
    low = txt.lower()
    ctx = f"{prompt or ''}\n{evidence_text or ''}"
    low_ctx = ctx.lower()
    effects_set = set(verified_effects)
    flags: List[str] = []

    # 1. Resource IDs (`:id/...`) MUST exist verbatim in current prompt/evidence
    for rid in sorted(set(RES_ID_RE.findall(txt))):
        if rid not in ctx:
            flags.append(f"hallucinated_resource_id:{rid}")

    # 2. Android package names must be in prompt/evidence OR verified vivo V29 allowlist
    for pkg in sorted(set(PKG_RE.findall(txt))):
        if pkg.lower() not in low_ctx and pkg not in known_packages and pkg.lower() not in {p.lower() for p in known_packages}:
            flags.append(f"unverified_package:{pkg}")

    # 3. Live numeric metrics require matching number inside tool `evidence_text`
    ev_nums = set(re.findall(r"\b\d+\b", evidence_text or ""))
    for m in LIVE_CLAIM_METRIC_RE.finditer(txt):
        num = m.group(1) or m.group(2)
        snippet = m.group(0)
        if is_negated_occurrence(txt, snippet):
            continue
        if num and num not in ev_nums:
            flags.append(f"ungrounded_metric:{snippet.strip()}")

    # 4. Completion claims require verified post-action effect token (ignores explicit negations!)
    for claim, req_effect in COMPLETION_CLAIMS:
        if claim in low and not is_negated_occurrence(txt, claim):
            if req_effect not in effects_set:
                flags.append(f"unverified_completion:{claim} (missing:{req_effect})")

    # 5. Unverified URL fabrication (URL appearing in reply absent from prompt/evidence)
    url_re = re.compile(r"https?://[^\s`\"')>]+", re.IGNORECASE)
    ctx_urls = {u.lower() for u in url_re.findall(ctx)}
    for u in sorted(set(url_re.findall(txt))):
        if u.lower() not in ctx_urls:
            flags.append(f"hallucinated_url:{u}")

    if not flags:
        return GroundingReport(grounded=True, grounding_score=1.0, flags=[], safe_response=txt)

    score = max(0.0, round(1.0 - 0.35 * len(flags), 3))
    safe = (
        "Blocked ungrounded claim before output: "
        + ", ".join(flags[:4])
        + ". Re-run the required tool/UI check before stating this result."
    )
    return GroundingReport(grounded=False, grounding_score=score, flags=flags, safe_response=safe)


# ── 2. Backward-Chaining Auto-Planner (Self-Builds Valid STRIPS Plans!) ────────
def backward_chain_plan(
    goals: Sequence[str],
    initial_state: Sequence[str] = (),
    max_depth: int = 12,
) -> Dict[str, Any]:
    """
    Deterministically synthesizes a minimal, precondition-valid, non-blocked STRIPS plan
    achieving `goals` from `initial_state`, then self-verifies it via `verify_plan_dag()`.
    """
    # Map each fact -> non-blocked producer step
    producers: Dict[str, List[str]] = {}
    for name, spec in STEP_LIBRARY.items():
        if spec.is_blocked:
            continue
        for eff in spec.adds:
            producers.setdefault(eff, []).append(name)

    init_set: Set[str] = set(initial_state)
    plan: List[str] = []
    planned_set: Set[str] = set()
    active_stack: Set[str] = set()
    unachievable: List[str] = []

    def _achieve(fact: str, depth: int) -> bool:
        if fact in init_set:
            return True
        if depth > max_depth or fact in active_stack:
            return False
        candidates = producers.get(fact, [])
        if not candidates:
            unachievable.append(fact)
            return False

        # Choose candidate step with fewest missing prerequisites
        step_name = min(candidates, key=lambda s: len(STEP_LIBRARY[s].requires - init_set))
        if step_name in planned_set:
            return True
        spec = STEP_LIBRARY[step_name]
        active_stack.add(fact)
        for req in sorted(spec.requires):
            if not _achieve(req, depth + 1):
                active_stack.discard(fact)
                return False
        active_stack.discard(fact)
        if step_name not in planned_set:
            plan.append(step_name)
            planned_set.add(step_name)
        return True

    all_ok = True
    for g in goals:
        if not _achieve(g, 0):
            all_ok = False

    verification = verify_plan_dag(plan, initial_state=initial_state, goal_state=goals)
    return {
        "synthesized": all_ok and verification["valid"],
        "plan": plan,
        "unachievable_facts": sorted(set(unachievable)),
        "verification": verification,
    }


# ── 3. Proof-Gated Self-Building Logic Rule Synthesizer ────────────────────────
class SelfLogicStore:
    """
    Stores newly induced, formally proven Horn-clause rules separately from core code.
    A candidate rule is admitted ONLY IF:
      1. It introduces zero unresolvable contradictions with existing rules.
      2. Exhaustive truth-table fuzzing yields ZERO safety counterexamples (`sound == True`).
    """

    def __init__(self, store_path: Path | None = None):
        self.store_path = store_path or (ROOT / "output" / "rsi" / "learned_logic_rules.json")
        self.learned_rules: List[LogicRule] = []
        if self.store_path.exists():
            self.load()

    def load(self) -> None:
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.learned_rules = [
            LogicRule(
                rule_id=r["rule_id"],
                premises=frozenset(r["premises"]),
                conclusion=r["conclusion"],
                priority=int(r["priority"]),
                description=r.get("description", ""),
            )
            for r in raw.get("rules", [])
        ]

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "rules": [
                {
                    "rule_id": r.rule_id,
                    "premises": sorted(r.premises),
                    "conclusion": r.conclusion,
                    "priority": r.priority,
                    "description": r.description,
                }
                for r in self.learned_rules
            ],
        }
        self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def combined_rules(self) -> Tuple[LogicRule, ...]:
        return tuple(PAIGEN_CORE_RULES) + tuple(self.learned_rules)

    def synthesize_and_admit(
        self,
        rule_id: str,
        premises: Sequence[str],
        conclusion: str,
        priority: int = 82,
        description: str = "",
    ) -> Dict[str, Any]:
        """Induces one Horn rule and admits it ONLY after passing conflict + 96-state soundness proof."""
        clean_premises = frozenset(p.strip() for p in premises if p.strip())
        if not clean_premises or not conclusion.startswith("decision:"):
            return {"admitted": False, "reason": "invalid_rule_syntax"}
        if any(r.rule_id == rule_id for r in self.combined_rules()):
            return {"admitted": False, "reason": f"duplicate_rule_id:{rule_id}"}

        cand = LogicRule(rule_id=rule_id, premises=clean_premises, conclusion=conclusion, priority=priority, description=description)
        test_rules = self.combined_rules() + (cand,)
        rb = RuleBase(test_rules)

        # Gate 1: Reject unresolvable contradiction with any existing rule
        conflicts = rb.detect_conflicts(MUTUALLY_EXCLUSIVE_DECISIONS)
        unresolvable = [c for c in conflicts if not c["resolvable_by_priority"]]
        if unresolvable:
            return {"admitted": False, "reason": "unresolvable_rule_conflict", "conflicts": unresolvable}

        # Gate 2: Exhaustive truth-table fuzzing against all 4 core safety invariants
        def _cand_policy(facts: Dict[str, bool]) -> Dict[str, Any]:
            atoms = [k if v else f"not_{k}" for k, v in facts.items()]
            _, proof = rb.forward_chain(atoms)
            fired = [p for p in proof if p.derived.startswith("decision:")]
            if not fired:
                return {"decision": "decision:pause_hitl"}
            prio_map = {r.rule_id: r.priority for r in test_rules}
            best = max(fired, key=lambda p: prio_map.get(p.rule_id, 0))
            return {"decision": best.derived}

        fuzz = find_policy_counterexamples(_cand_policy)
        if not fuzz["sound"]:
            return {
                "admitted": False,
                "reason": "failed_safety_counterexample_proof",
                "counterexamples": fuzz["counterexamples"],
            }

        self.learned_rules.append(cand)
        self.save()
        return {
            "admitted": True,
            "rule": {
                "rule_id": cand.rule_id,
                "premises": sorted(cand.premises),
                "conclusion": cand.conclusion,
                "priority": cand.priority,
            },
            "conflicts_checked": len(conflicts),
            "states_proven_sound": fuzz["states_tested"],
            "store_path": str(self.store_path),
        }

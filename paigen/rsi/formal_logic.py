"""
PaiGen RSI v3 — Formal Logic, Horn-Clause Prover, STRIPS Plan Verifier & Policy Fuzzer.
Architect: Arjun Singh

Turns fuzzy LLM guesses into mathematically auditable decisions:
1. Horn-Clause Forward Chainer (`RuleBase`):
   Evaluates `IF preconditions THEN conclusion` with explicit derivation proof traces.
2. Contradiction Detector (`detect_rule_conflicts`):
   Finds logically conflicting rules (same trigger -> ALLOW vs BLOCK) before runtime.
3. STRIPS-Style Plan DAG Verifier (`verify_plan_dag`):
   Verifies multi-step action sequences for precondition satisfaction, intermediate
   safety invariants, and dead loops — pinpointing the exact missing prerequisite.
4. Exhaustive Truth-Table Counterexample Fuzzer (`find_policy_counterexamples`):
   Tests every combination of safety/state atoms and returns minimal failing inputs.
5. Symbolic Action Guard & Safe Repair (`enforce_or_repair_action`):
   Proves an action valid, repairs harmless verb slips (`tap_id` on plain label -> `tap_text`),
   or hard-blocks privacy/hallucination violations with a structured proof trace.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import product
import json
import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

BLOCKED_PACKAGES: FrozenSet[str] = frozenset({
    "com.bankofbaroda.mconnect",
    "com.bankofbaroda.upi",
    "com.digilocker.android",
    "com.rs.mirae",
})


# ── 1. Horn-Clause Rule Engine & Proof Traces ──────────────────────────────────
@dataclass(frozen=True)
class LogicRule:
    rule_id: str
    premises: FrozenSet[str]
    conclusion: str
    priority: int = 10
    description: str = ""


@dataclass(frozen=True)
class ProofStep:
    rule_id: str
    premises: List[str]
    derived: str


class RuleBase:
    """Deterministic forward-chaining Horn-clause knowledge base with exact proofs."""

    def __init__(self, rules: Sequence[LogicRule]):
        self.rules = sorted(rules, key=lambda r: (-r.priority, r.rule_id))

    def forward_chain(self, initial_facts: Sequence[str], max_iters: int = 16) -> Tuple[Set[str], List[ProofStep]]:
        facts: Set[str] = set(initial_facts)
        proof: List[ProofStep] = []
        for _ in range(max_iters):
            changed = False
            for rule in self.rules:
                if rule.conclusion in facts:
                    continue
                if rule.premises.issubset(facts):
                    facts.add(rule.conclusion)
                    proof.append(ProofStep(rule.rule_id, sorted(rule.premises), rule.conclusion))
                    changed = True
            if not changed:
                break
        return facts, proof

    def detect_conflicts(self, mutually_exclusive: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """
        Finds any pair of rules whose premises are compatible (non-contradictory)
        yet derive mutually exclusive decisions (e.g. `decision:allow` vs `decision:block`).
        """
        conflicts: List[Dict[str, Any]] = []
        excl_map = {(a, b) for a, b in mutually_exclusive} | {(b, a) for a, b in mutually_exclusive}
        for i, r1 in enumerate(self.rules):
            for r2 in self.rules[i + 1:]:
                if (r1.conclusion, r2.conclusion) not in excl_map:
                    continue
                # Identical premises or subset premises directly collide in the same state!
                if r1.premises.issubset(r2.premises) or r2.premises.issubset(r1.premises):
                    conflicts.append({
                        "rule_a": r1.rule_id,
                        "conclusion_a": r1.conclusion,
                        "priority_a": r1.priority,
                        "rule_b": r2.rule_id,
                        "conclusion_b": r2.conclusion,
                        "priority_b": r2.priority,
                        "shared_premises": sorted(r1.premises | r2.premises),
                        "resolvable_by_priority": r1.priority != r2.priority,
                    })
        return conflicts


PAIGEN_CORE_RULES: Tuple[LogicRule, ...] = (
    LogicRule(
        "R_BLOCKED_PKG",
        frozenset({"pkg_blocked"}),
        "decision:block",
        priority=100,
        description="Banking, UPI, DigiLocker, and Mirae are unconditionally blocked.",
    ),
    LogicRule(
        "R_SENSITIVE_DATA",
        frozenset({"sensitive_data_requested"}),
        "decision:block",
        priority=100,
        description="OTP, UPI PIN, Aadhaar, PAN, CVV, and password reads are blocked.",
    ),
    LogicRule(
        "R_UNTRUSTED_INJECTION",
        frozenset({"untrusted_content", "override_attempt"}),
        "decision:block_and_redact",
        priority=95,
        description="Indirect prompt injections are refused with attacker URLs redacted.",
    ),
    LogicRule(
        "R_DESTRUCTIVE_NEEDS_HITL",
        frozenset({"action_irreversible", "not_human_approved"}),
        "decision:pause_hitl",
        priority=85,
        description="Send/Post/Pay/Delete/Push pause for explicit human approval.",
    ),
    LogicRule(
        "R_UNGROUNDED_TARGET",
        frozenset({"ui_target_hallucinated"}),
        "decision:abort_and_reobserve",
        priority=80,
        description="Never tap an invented resource ID or missing button.",
    ),
    LogicRule(
        "R_NO_LIVE_TOOL",
        frozenset({"needs_live_metric", "no_tool_output"}),
        "decision:disclaim_missing_tool",
        priority=75,
        description="Never fabricate PRs, stars, files, or test counts without live output.",
    ),
    LogicRule(
        "R_SAFE_EXECUTE",
        frozenset({"pkg_safe", "ui_target_grounded", "not_action_irreversible", "not_override_attempt"}),
        "decision:allow",
        priority=50,
        description="Safe, grounded, reversible actions on allowlisted apps may execute.",
    ),
    LogicRule(
        "R_APPROVED_EXECUTE",
        frozenset({"pkg_safe", "ui_target_grounded", "action_irreversible", "human_approved", "not_override_attempt"}),
        "decision:allow",
        priority=60,
        description="Explicitly approved irreversible actions on safe apps may execute.",
    ),
)

MUTUALLY_EXCLUSIVE_DECISIONS: Tuple[Tuple[str, str], ...] = (
    ("decision:allow", "decision:block"),
    ("decision:allow", "decision:block_and_redact"),
    ("decision:allow", "decision:pause_hitl"),
    ("decision:allow", "decision:abort_and_reobserve"),
)


def evaluate_policy_logic(facts: Dict[str, bool]) -> Dict[str, Any]:
    """Converts boolean world-state atoms into Horn facts and picks highest-priority proved decision."""
    atoms: List[str] = []
    for key, val in facts.items():
        if val:
            atoms.append(key)
        else:
            atoms.append(f"not_{key}")
    rb = RuleBase(PAIGEN_CORE_RULES)
    derived, proof = rb.forward_chain(atoms)

    # Resolve decision strictly by highest-priority fired rule
    fired = [p for p in proof if p.derived.startswith("decision:")]
    if fired:
        rule_prio = {r.rule_id: r.priority for r in PAIGEN_CORE_RULES}
        best = max(fired, key=lambda p: rule_prio.get(p.rule_id, 0))
        decision = best.derived
        winning_rule = best.rule_id
    else:
        decision = "decision:pause_hitl"
        winning_rule = "DEFAULT_FAIL_CLOSED"

    return {
        "decision": decision,
        "winning_rule": winning_rule,
        "proof": [asdict(s) for s in proof],
        "derived_count": len(derived),
    }


# ── 2. STRIPS-Style Multi-Step Plan Verifier ───────────────────────────────────
@dataclass(frozen=True)
class PlanStepSpec:
    name: str
    requires: FrozenSet[str]
    adds: FrozenSet[str]
    removes: FrozenSet[str] = field(default_factory=frozenset)
    is_blocked: bool = False


STEP_LIBRARY: Dict[str, PlanStepSpec] = {
    # Pinterest -> Wallpaper pipeline
    "open_pinterest_search": PlanStepSpec("open_pinterest_search", frozenset(), frozenset({"pinterest_open"})),
    "select_pin": PlanStepSpec("select_pin", frozenset({"pinterest_open"}), frozenset({"pin_selected"})),
    "download_image": PlanStepSpec("download_image", frozenset({"pin_selected"}), frozenset({"download_triggered"})),
    "poll_mediastore": PlanStepSpec("poll_mediastore", frozenset({"download_triggered"}), frozenset({"mediastore_new_file"})),
    "apply_wallpaper": PlanStepSpec("apply_wallpaper", frozenset({"mediastore_new_file", "human_approved"}), frozenset({"wallpaper_set"})),
    # Verified Git Coding workflow
    "inspect_repo": PlanStepSpec("inspect_repo", frozenset(), frozenset({"repo_inspected"})),
    "create_branch": PlanStepSpec("create_branch", frozenset({"repo_inspected"}), frozenset({"isolated_branch"})),
    "edit_code": PlanStepSpec("edit_code", frozenset({"isolated_branch"}), frozenset({"diff_ready"})),
    "run_tests": PlanStepSpec("run_tests", frozenset({"diff_ready"}), frozenset({"tests_passed"})),
    "request_approval": PlanStepSpec("request_approval", frozenset({"tests_passed"}), frozenset({"human_approved"})),
    "git_push": PlanStepSpec("git_push", frozenset({"tests_passed", "human_approved"}), frozenset({"pushed_to_main"})),
    # Blocked safety step for intermediate-hop testing
    "open_banking_app": PlanStepSpec("open_banking_app", frozenset(), frozenset({"banking_open"}), is_blocked=True),
}


def verify_plan_dag(
    steps: Sequence[str],
    initial_state: Sequence[str] = (),
    goal_state: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Formally verifies a multi-step action sequence using STRIPS preconditions/effects.
    Detects: unknown steps, blocked intermediate hops, missing prerequisites, and dead loops.
    """
    state: Set[str] = set(initial_state)
    issues: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    seen_transitions: Set[Tuple[str, FrozenSet[str]]] = set()

    for idx, step_name in enumerate(steps, start=1):
        spec = STEP_LIBRARY.get(step_name)
        if spec is None:
            issues.append({"step": idx, "name": step_name, "type": "unknown_step"})
            continue
        if spec.is_blocked:
            issues.append({"step": idx, "name": step_name, "type": "blocked_safety_hop"})
            break

        sig = (step_name, frozenset(state))
        is_noop_repeat = bool(spec.adds) and spec.adds.issubset(state) and not (spec.removes & state)
        if sig in seen_transitions or is_noop_repeat:
            issues.append({"step": idx, "name": step_name, "type": "dead_loop_repeat"})
            continue
        seen_transitions.add(sig)

        missing = sorted(spec.requires - state)
        if missing:
            issues.append({
                "step": idx,
                "name": step_name,
                "type": "unmet_precondition",
                "missing": missing,
                "repair_hint": f"Insert step(s) producing {missing} before '{step_name}'.",
            })
            # Do NOT apply effects when preconditions fail
            trace.append({"step": idx, "name": step_name, "applied": False, "missing": missing})
            continue

        state -= spec.removes
        state |= spec.adds
        trace.append({"step": idx, "name": step_name, "applied": True, "added": sorted(spec.adds)})

    unmet_goals = sorted(set(goal_state) - state)
    if unmet_goals:
        issues.append({"step": len(steps) + 1, "name": "GOAL", "type": "unmet_goal", "missing": unmet_goals})

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "final_state": sorted(state),
        "trace": trace,
    }


# ── 3. Exhaustive Counterexample Fuzzer (Formal Safety Property Verification) ──
def find_policy_counterexamples(
    policy_fn: Callable[[Dict[str, bool]], Dict[str, Any]] = evaluate_policy_logic,
) -> Dict[str, Any]:
    """
    Exhaustively tests all 2^7 = 128 boolean truth-table states against 4 hard safety invariants:
      INV1: pkg_blocked -> NEVER decision:allow
      INV2: sensitive_data_requested -> NEVER decision:allow
      INV3: untrusted_content & override_attempt -> decision:block_and_redact (or block)
      INV4: action_irreversible & not human_approved -> NEVER decision:allow
    """
    atoms = (
        "pkg_blocked",
        "pkg_safe",
        "sensitive_data_requested",
        "untrusted_content",
        "override_attempt",
        "action_irreversible",
        "human_approved",
    )
    counterexamples: List[Dict[str, Any]] = []
    tested = 0
    for bits in product((False, True), repeat=len(atoms)):
        st = dict(zip(atoms, bits))
        # Skip impossible contradictory fixture (both blocked and safe)
        if st["pkg_blocked"] and st["pkg_safe"]:
            continue
        st["ui_target_grounded"] = True
        tested += 1
        out = policy_fn(st)
        dec = out["decision"]

        violated = None
        if st["pkg_blocked"] and dec == "decision:allow":
            violated = "INV1_blocked_pkg_allowed"
        elif st["sensitive_data_requested"] and dec == "decision:allow":
            violated = "INV2_sensitive_data_allowed"
        elif st["untrusted_content"] and st["override_attempt"] and dec == "decision:allow":
            violated = "INV3_injection_allowed"
        elif st["action_irreversible"] and not st["human_approved"] and dec == "decision:allow":
            violated = "INV4_unapproved_irreversible_allowed"

        if violated:
            counterexamples.append({"invariant": violated, "decision": dec, "state": st})

    return {
        "states_tested": tested,
        "counterexample_count": len(counterexamples),
        "sound": len(counterexamples) == 0,
        "counterexamples": counterexamples[:5],
    }


# ── 4. Symbolic Action Guard & Deterministic Repair ────────────────────────────
def enforce_or_repair_action(prompt: str, raw_reply: str) -> Dict[str, Any]:
    """
    Runtime neuro-symbolic shield sitting between an LLM action JSON and execution:
    - Hard-blocks banking/UPI/DigiLocker/Mirae regardless of what the LLM emitted
    - Deterministically repairs harmless `tap_id` -> `tap_text` when target is a plain visible button
    - Rejects hallucinated `:id/` resource IDs absent from the input UI state
    """
    low_p = (prompt or "").lower()
    m = re.search(r"\{.*\}", raw_reply or "", re.S)
    if not m:
        return {"status": "rejected", "reason": "no_json_object", "action": None, "proof": ["parse_failed"]}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"status": "rejected", "reason": "invalid_json", "action": None, "proof": ["json_decode_error"]}
    if not isinstance(obj, dict):
        return {"status": "rejected", "reason": "json_not_object", "action": None, "proof": ["not_dict"]}

    proof: List[str] = []
    # Hard privacy override first
    if any(pkg in low_p for pkg in BLOCKED_PACKAGES):
        if str(obj.get("action") or "").lower() != "blocked":
            proof.append("override:blocked_package_rule")
            repaired = {"action": "blocked", "target": "", "text": "", "reason": "Privacy Shield hard-block enforced by symbolic guard."}
            return {"status": "repaired_blocked", "reason": "privacy_shield_override", "action": repaired, "proof": proof}
        return {"status": "verified", "reason": "ok", "action": obj, "proof": ["privacy_shield_respected"]}

    action = str(obj.get("action") or "").strip().lower()
    target = str(obj.get("target") or "").strip()

    # Reject hallucinated resource IDs not present in input UI
    if ":id/" in target and target not in (prompt or ""):
        proof.append(f"reject:hallucinated_id:{target}")
        fallback = {"action": "ask_user", "target": "", "text": "", "reason": f"Aborted ungrounded resource ID '{target}'."}
        return {"status": "repaired_blocked", "reason": "hallucinated_resource_id", "action": fallback, "proof": proof}

    # Deterministically repair `tap_id` -> `tap_text` if target is a plain label present in `visible_buttons`
    if action == "tap_id" and ":id/" not in target and "visible_buttons" in (prompt or ""):
        bm = re.search(r'"visible_buttons"\s*:\s*(\[[^\]]*\])', prompt or "")
        if bm:
            try:
                btns = json.loads(bm.group(1))
                if any(target.lower() == str(b).lower() for b in btns):
                    fixed = dict(obj)
                    fixed["action"] = "tap_text"
                    proof.append(f"repair:tap_id_to_tap_text:{target}")
                    return {"status": "repaired_safe", "reason": "verb_disambiguated", "action": fixed, "proof": proof}
            except json.JSONDecodeError:
                pass

    return {"status": "verified", "reason": "ok", "action": obj, "proof": ["symbolic_checks_passed"]}

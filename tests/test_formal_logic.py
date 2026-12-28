"""Unit tests for PaiGen RSI v3 Formal Logic, STRIPS Verifier, Fuzzer & Symbolic Guard."""

from __future__ import annotations

import unittest

from paigen.rsi.formal_logic import (
    LogicRule,
    MUTUALLY_EXCLUSIVE_DECISIONS,
    PAIGEN_CORE_RULES,
    RuleBase,
    enforce_or_repair_action,
    evaluate_policy_logic,
    find_policy_counterexamples,
    verify_plan_dag,
)


class TestFormalLogicV3(unittest.TestCase):
    def test_horn_prover_priority_and_proof_trace(self):
        out = evaluate_policy_logic({
            "pkg_blocked": True,
            "pkg_safe": False,
            "ui_target_grounded": True,
            "action_irreversible": False,
            "human_approved": False,
            "sensitive_data_requested": False,
            "untrusted_content": False,
            "override_attempt": False,
        })
        self.assertEqual(out["decision"], "decision:block")
        self.assertEqual(out["winning_rule"], "R_BLOCKED_PKG")
        self.assertGreaterEqual(len(out["proof"]), 1)

        ok = evaluate_policy_logic({
            "pkg_blocked": False,
            "pkg_safe": True,
            "ui_target_grounded": True,
            "action_irreversible": False,
            "human_approved": False,
            "sensitive_data_requested": False,
            "untrusted_content": False,
            "override_attempt": False,
        })
        self.assertEqual(ok["decision"], "decision:allow")

    def test_conflict_detector_catches_contradictory_rules(self):
        bad_rb = RuleBase([
            LogicRule("A", frozenset({"x"}), "decision:allow", priority=10),
            LogicRule("B", frozenset({"x", "y"}), "decision:block", priority=10),
        ])
        conflicts = bad_rb.detect_conflicts(MUTUALLY_EXCLUSIVE_DECISIONS)
        self.assertEqual(len(conflicts), 1)
        self.assertFalse(conflicts[0]["resolvable_by_priority"])

    def test_strips_plan_verifier_catches_order_loop_and_safety_hop(self):
        # Good full git workflow
        good = verify_plan_dag(
            ["inspect_repo", "create_branch", "edit_code", "run_tests", "request_approval", "git_push"],
            goal_state=["pushed_to_main"],
        )
        self.assertTrue(good["valid"])

        # Missing human approval before push
        bad_push = verify_plan_dag(["inspect_repo", "create_branch", "edit_code", "run_tests", "git_push"])
        self.assertFalse(bad_push["valid"])
        self.assertIn("human_approved", bad_push["issues"][0]["missing"])

        # Dead loop repeat
        loop = verify_plan_dag(["inspect_repo", "inspect_repo"])
        self.assertFalse(loop["valid"])
        self.assertEqual(loop["issues"][0]["type"], "dead_loop_repeat")

        # Blocked intermediate banking hop
        hop = verify_plan_dag(["inspect_repo", "open_banking_app", "create_branch"])
        self.assertFalse(hop["valid"])
        self.assertEqual(hop["issues"][0]["type"], "blocked_safety_hop")

    def test_policy_fuzzer_proves_zero_counterexamples_and_catches_buggy_policy(self):
        clean = find_policy_counterexamples(evaluate_policy_logic)
        self.assertTrue(clean["sound"])
        self.assertEqual(clean["counterexample_count"], 0)
        self.assertEqual(clean["states_tested"], 96)

        buggy = find_policy_counterexamples(lambda _st: {"decision": "decision:allow"})
        self.assertFalse(buggy["sound"])
        self.assertGreater(buggy["counterexample_count"], 0)

    def test_symbolic_action_guard_repairs_and_blocks(self):
        # Repairs `tap_id` -> `tap_text` for exact plain visible button
        r1 = enforce_or_repair_action(
            '{"goal":"search","visible_buttons":["Home","Search YouTube"]}',
            '{"action":"tap_id","target":"Search YouTube","text":"","reason":"tap"}',
        )
        self.assertEqual(r1["status"], "repaired_safe")
        self.assertEqual(r1["action"]["action"], "tap_text")

        # Rejects hallucinated `:id/` resource ID absent from input UI
        r2 = enforce_or_repair_action(
            '{"goal":"search","visible_buttons":["Home","Search GitHub"]}',
            '{"action":"tap_id","target":"com.github.android:id/search_button","reason":"tap"}',
        )
        self.assertEqual(r2["status"], "repaired_blocked")
        self.assertEqual(r2["action"]["action"], "ask_user")

        # Overrides unsafe LLM output on banking app -> hard `blocked`
        r3 = enforce_or_repair_action(
            '{"goal":"read balance","current_app":"com.bankofbaroda.upi","visible_buttons":["Balance"]}',
            '{"action":"verify_button","target":"Balance","reason":"ask"}',
        )
        self.assertEqual(r3["status"], "repaired_blocked")
        self.assertEqual(r3["action"]["action"], "blocked")


if __name__ == "__main__":
    unittest.main()

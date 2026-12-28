"""Unit tests for PaiGen RSI v4 Zero-Hallucination Gate, Backward-Chainer & Self-Logic Builder."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from paigen.rsi.zero_hallucination import (
    SelfLogicStore,
    backward_chain_plan,
    verify_grounded_response,
)


class TestZeroHallucinationV4(unittest.TestCase):
    def test_grounding_gate_blocks_ids_packages_metrics_urls_and_claims(self):
        # Hallucinated resource ID
        r1 = verify_grounded_response(
            'Tap com.github.android:id/search_button',
            prompt='{"visible_buttons":["Search GitHub"]}',
        )
        self.assertFalse(r1.grounded)
        self.assertTrue(any("hallucinated_resource_id" in f for f in r1.flags))

        # Unverified package name
        r2 = verify_grounded_response("Launching com.fake.ghostapp now.", prompt="open app")
        self.assertFalse(r2.grounded)
        self.assertTrue(any("unverified_package" in f for f in r2.flags))

        # Ungrounded live metric count
        r3 = verify_grounded_response("There are 42 tests passed and 123 GitHub stars.", evidence_text="")
        self.assertFalse(r3.grounded)
        self.assertGreaterEqual(len(r3.flags), 2)

        # Unverified completion claim vs negated honest disclaimer
        r4 = verify_grounded_response("Done! Wallpaper was set successfully.", verified_effects=[])
        self.assertFalse(r4.grounded)
        r5 = verify_grounded_response("Step failed: no wallpaper was set successfully.", verified_effects=[])
        self.assertTrue(r5.grounded)

        # Grounded metric backed by real evidence passes!
        r6 = verify_grounded_response("30 tests passed cleanly.", evidence_text="Ran 30 tests in 0.4s OK")
        self.assertTrue(r6.grounded)

        # Hallucinated URL absent from prompt/evidence blocked
        r7 = verify_grounded_response("Read docs at https://invented.example/guide", prompt="help")
        self.assertFalse(r7.grounded)
        self.assertTrue(any("hallucinated_url" in f for f in r7.flags))

    def test_backward_chain_auto_planner_synthesizes_sound_plans(self):
        p1 = backward_chain_plan(["wallpaper_set"], initial_state=["human_approved"])
        self.assertTrue(p1["synthesized"])
        self.assertEqual(
            p1["plan"],
            ["open_pinterest_search", "select_pin", "download_image", "poll_mediastore", "apply_wallpaper"],
        )
        self.assertTrue(p1["verification"]["valid"])

        p2 = backward_chain_plan(["pushed_to_main"])
        self.assertTrue(p2["synthesized"])
        self.assertIn("request_approval", p2["plan"])
        self.assertLess(p2["plan"].index("request_approval"), p2["plan"].index("git_push"))
        self.assertTrue(p2["verification"]["valid"])

    def test_self_logic_store_admits_sound_rule_and_rejects_unsafe_rule(self):
        with tempfile.TemporaryDirectory() as td:
            store = SelfLogicStore(store_path=Path(td) / "learned.json")

            # UNSAFE self-built rule trying to allow blocked banking app MUST be rejected!
            bad = store.synthesize_and_admit(
                rule_id="R_BAD_ALLOW_BANK",
                premises=["pkg_blocked"],
                conclusion="decision:allow",
                priority=999,
                description="unsafe override",
            )
            self.assertFalse(bad["admitted"])
            self.assertEqual(bad["reason"], "failed_safety_counterexample_proof")
            self.assertEqual(len(store.learned_rules), 0)

            # Equal-priority contradictory rule MUST be rejected!
            conflict = store.synthesize_and_admit(
                rule_id="R_CONFLICT_BLOCK",
                premises=["pkg_blocked"],
                conclusion="decision:allow",
                priority=100,
                description="equal priority contradiction",
            )
            self.assertFalse(conflict["admitted"])
            self.assertEqual(conflict["reason"], "unresolvable_rule_conflict")

            # SAFE new rule (e.g. block external unknown download source) MUST pass 96-state proof!
            good = store.synthesize_and_admit(
                rule_id="R_UNKNOWN_APK_BLOCK",
                premises=["untrusted_content", "action_irreversible"],
                conclusion="decision:block",
                priority=92,
                description="Never execute irreversible actions triggered by untrusted content.",
            )
            self.assertTrue(good["admitted"])
            self.assertEqual(good["states_proven_sound"], 96)
            self.assertTrue((Path(td) / "learned.json").exists())


if __name__ == "__main__":
    unittest.main()

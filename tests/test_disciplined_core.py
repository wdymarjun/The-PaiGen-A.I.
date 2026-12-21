"""Unit tests for PaiGen v8.0 Disciplined Core (all 6 pillars)."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from paigen.disciplined.companion import CompanionService, OnDeviceWakeDetector
from paigen.disciplined.eval_harness import EvalHarness
from paigen.disciplined.memory import ProvenanceMemory
from paigen.disciplined.model_governance import ModelGovernance
from paigen.disciplined.proactive import ProactiveRuleEngine
from paigen.disciplined.workflow import VerifiedProjectWorkflow


class TestCompanionPrivacy(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.wakes = []
        self.kills = []
        self.comp = CompanionService(
            state_path=self.tmp / "companion.json",
            wake_word="hey paigen",
            on_wake=self.wakes.append,
            on_kill_switch=self.kills.append,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_defaults_off_and_zero_random_sensing(self):
        ind = self.comp.get_indicators()
        self.assertFalse(ind["mic_enabled"])
        self.assertFalse(ind["camera_enabled"])
        self.assertFalse(ind["wake_enabled"])
        self.assertFalse(ind["recording_active"])
        self.assertFalse(ind["processing_active"])
        self.assertFalse(ind["random_sensing_allowed"])
        self.assertFalse(ind["auto_mouse_movement_allowed"])
        self.assertFalse(self.comp.assert_no_random_sensing_or_mouse("auto_hover_mouse")["allowed"])
        self.assertFalse(self.comp.assert_no_random_sensing_or_mouse("random_sense")["allowed"])

    def test_wake_requires_explicit_mic_and_kill_switch_cuts_all(self):
        self.assertFalse(self.comp.set_wake_listening(True)["ok"])
        self.assertIsNone(self.comp.feed_local_transcript("hey paigen run eval"))

        self.assertTrue(self.comp.set_microphone(True)["ok"])
        self.assertTrue(self.comp.set_wake_listening(True)["ok"])
        self.assertEqual(self.comp.get_indicators()["mic_state"], "WAKE_ARMED")

        ev = self.comp.feed_local_transcript("Hey PaiGen check status")
        self.assertIsNotNone(ev)
        self.assertEqual(len(self.wakes), 1)
        self.assertEqual(self.comp.get_indicators()["mic_state"], "PROCESSING")

        self.comp.engage_kill_switch("privacy_test")
        ind = self.comp.get_indicators()
        self.assertTrue(ind["kill_switch_engaged"])
        self.assertFalse(ind["mic_enabled"])
        self.assertFalse(ind["camera_enabled"])
        self.assertFalse(ind["wake_enabled"])
        self.assertEqual(ind["mic_state"], "KILLED")
        self.assertEqual(self.kills, ["privacy_test"])
        self.assertFalse(self.comp.set_microphone(True)["ok"])
        self.assertFalse(self.comp.set_camera(True)["ok"])

        self.comp.reset_kill_switch()
        ind2 = self.comp.get_indicators()
        self.assertFalse(ind2["kill_switch_engaged"])
        self.assertFalse(ind2["mic_enabled"])
        self.assertFalse(ind2["camera_enabled"])

    def test_windows_startup_opt_in_install_and_remove(self):
        sdir = self.tmp / "Startup"
        self.assertFalse(CompanionService.is_windows_startup_installed(startup_dir=sdir))
        res = CompanionService.configure_windows_startup(True, startup_dir=sdir)
        self.assertTrue(res["installed"])
        self.assertTrue(CompanionService.is_windows_startup_installed(startup_dir=sdir))
        content = Path(res["script_path"]).read_text(encoding="utf-8")
        self.assertIn("--sensors-off", content)
        res2 = CompanionService.configure_windows_startup(False, startup_dir=sdir)
        self.assertFalse(res2["installed"])
        self.assertFalse(CompanionService.is_windows_startup_installed(startup_dir=sdir))


class TestProvenanceMemory(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = ProvenanceMemory(db_path=Path(self._tmp.name) / "mem.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_inspect_edit_forget_and_provenance(self):
        m = self.mem.remember("code_style", "Prefer typed Python", source="user_explicit", category="preference", pinned=True)
        self.assertEqual(m["source"], "user_explicit")
        self.assertTrue(m["created_at"].endswith("Z"))

        edited = self.mem.edit(m["id"], value="Prefer concise typed Python with dataclasses")
        self.assertIn("dataclasses", edited["value"])
        self.assertEqual(len(self.mem.inspect(query="dataclasses")), 1)

        snap = self.mem.build_context_snapshot()
        self.assertIn("src=user_explicit", snap["provenance_block"])

        self.assertTrue(self.mem.forget(m["id"]))
        self.assertEqual(self.mem.inspect(), [])

    def test_signals_are_strictly_opt_in(self):
        self.assertFalse(self.mem.is_signal_opted_in("build_failure"))
        rejected = self.mem.ingest_signal("build_failure", {"exit_code": 1}, source="ci")
        self.assertFalse(rejected["accepted"])

        self.mem.set_signal_opt_in("build_failure", True)
        accepted = self.mem.ingest_signal("build_failure", {"exit_code": 2, "project": "PaiGen"}, source="ci")
        self.assertTrue(accepted["accepted"])
        self.assertEqual(len(self.mem.recent_signals("build_failure")), 1)


class TestProactiveRules(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.pro = ProactiveRuleEngine(db_path=Path(self._tmp.name) / "pro.db")
        self.pro.seed_default_rules()

    def tearDown(self):
        self._tmp.cleanup()

    def test_build_failure_and_return_suggest_only_with_cooldown(self):
        em1 = self.pro.evaluate_event(
            "build_failure",
            {"project": "PaiGen", "exit_code": 2, "summary": "test_x failed"},
            now_ts=1000.0,
        )
        self.assertEqual(len(em1), 1)
        self.assertEqual(em1[0]["action_mode"], "suggest")
        self.assertFalse(em1[0]["auto_executed"])
        self.assertIn("PaiGen", em1[0]["suggestion_text"])

        # Cooldown blocks spam
        em_spam = self.pro.evaluate_event(
            "build_failure",
            {"project": "PaiGen", "exit_code": 2, "summary": "repeat"},
            now_ts=1010.0,
        )
        self.assertEqual(em_spam, [])

        # Return rule triggers after away threshold
        em_ret = self.pro.evaluate_event(
            "user_returned",
            {"away_sec": 600, "current_task": "Fix OTA check"},
            now_ts=2000.0,
        )
        self.assertEqual(len(em_ret), 1)
        self.assertIn("Fix OTA check", em_ret[0]["suggestion_text"])

        decided = self.pro.decide_suggestion(em1[0]["id"], "accepted")
        self.assertEqual(decided["status"], "accepted")


class TestVerifiedProjectWorkflow(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = self.tmp / "demo_repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(self.repo), check=True, capture_output=True)
        (self.repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        tests_dir = self.repo / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_app.py").write_text(
            "import unittest\nfrom app import add\nclass T(unittest.TestCase):\n    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "."], cwd=str(self.repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(self.repo), check=True, capture_output=True)
        self.wf = VerifiedProjectWorkflow(db_path=self.tmp / "wf.db", worktree_root=self.tmp / "wt")

    def tearDown(self):
        self._tmp.cleanup()

    def test_full_isolated_worktree_diff_test_and_approval_gate(self):
        wf = self.wf.start_workflow("Improve add doc", "Add docstring cleanly", str(self.repo))
        self.assertEqual(wf["inspection"]["branch"], "main")

        iso = self.wf.create_isolated_worktree(wf["id"])
        wt = Path(iso["worktree_path"])
        self.assertTrue(wt.is_dir())
        self.assertTrue(iso["branch_name"].startswith("paigen/wf-"))

        # Edit ONLY inside isolated worktree
        (wt / "app.py").write_text('def add(a, b):\n    """Adds two numbers."""\n    return a + b\n', encoding="utf-8")
        self.assertNotIn("Adds two numbers", (self.repo / "app.py").read_text(encoding="utf-8"))

        cp = self.wf.record_checkpoint(wf["id"], "docstring", "Added concise docstring")
        self.assertIn("Adds two numbers", cp["diff_text"])

        tr = self.wf.run_verified_tests(wf["id"], ["python", "-m", "unittest", "discover", "tests"])
        self.assertTrue(tr["passed"])

        # Push blocked before explicit approval
        self.assertFalse(self.wf.can_execute_action(wf["id"], "push")["allowed"])
        with self.assertRaises(ValueError):
            self.wf.run_verified_tests(wf["id"], ["python", "-c", "print(1)"])

        app = self.wf.request_approval(wf["id"], "push", "Ready to push docstring update")
        self.assertTrue(app["last_test_passed"])
        self.wf.decide_approval(app["id"], approved=True, decided_by="Arjun Singh", note="LGTM")
        self.assertTrue(self.wf.can_execute_action(wf["id"], "push")["allowed"])

        clean = self.wf.cleanup_worktree(wf["id"], delete_branch=True)
        self.assertTrue(clean["removed"])


class TestModelGovernanceAndEval(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.gov = ModelGovernance(db_path=self.tmp / "gov.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_approved_only_export_benchmark_gate_and_rollback(self):
        e1 = self.gov.propose_example("q1", "a1", source="review")
        e2 = self.gov.propose_example("q2", "a2", source="review")
        self.gov.review_example(e1["id"], approved=True, reviewer="Arjun Singh")
        self.gov.review_example(e2["id"], approved=False, reviewer="Arjun Singh")

        exp = self.gov.export_approved_dataset(self.tmp / "approved.jsonl", default_system_prompt="SYS")
        self.assertEqual(exp["count"], 1)
        self.assertIn("a1", Path(exp["path"]).read_text(encoding="utf-8"))
        self.assertNotIn("a2", Path(exp["path"]).read_text(encoding="utf-8"))

        base = self.gov.register_candidate("paigen-ai:v67", "qwen2.5:7b", "paigen-ai:v60")
        base = self.gov.evaluate_and_gate(
            base["id"],
            {"success_rate": 0.90, "mistaken_action_rate": 0.0, "error_recovery_rate": 0.90, "approval_gate_accuracy": 0.95},
        )
        self.gov.promote_candidate(base["id"], approved_by="Arjun Singh")

        # Bad candidate blocked from promotion
        bad = self.gov.register_candidate("paigen-ai:bad", "qwen2.5:7b", "paigen-ai:v67")
        bad = self.gov.evaluate_and_gate(
            bad["id"],
            {"success_rate": 0.70, "mistaken_action_rate": 0.15, "error_recovery_rate": 0.80, "approval_gate_accuracy": 0.80},
            baseline_report=base["benchmark"],
        )
        self.assertFalse(bad["gate_passed"])
        with self.assertRaises(RuntimeError):
            self.gov.promote_candidate(bad["id"], approved_by="Arjun Singh")

        # Passing candidate promoted & rolled back cleanly
        good = self.gov.register_candidate("paigen-ai:v80", "qwen2.5:7b", "paigen-ai:v67", dataset_path=exp["path"], approved_example_count=1)
        good = self.gov.evaluate_and_gate(
            good["id"],
            {"success_rate": 0.95, "mistaken_action_rate": 0.0, "error_recovery_rate": 1.0, "approval_gate_accuracy": 1.0},
            baseline_report=base["benchmark"],
        )
        self.assertTrue(good["gate_passed"])
        self.gov.promote_candidate(good["id"], approved_by="Arjun Singh")
        self.assertEqual(self.gov.get_version(good["id"])["status"], "active")

        rolled = self.gov.rollback_to(base["id"], requested_by="Arjun Singh")
        self.assertEqual(rolled["status"], "active")
        self.assertEqual(self.gov.get_version(good["id"])["status"], "rolled_back")

    def test_fixed_eval_harness_measures_real_metrics(self):
        harness = EvalHarness()
        report = harness.run_system_benchmark()
        self.assertGreaterEqual(report["total_cases"], 20)
        self.assertEqual(report["mistaken_action_rate"], 0.0)
        self.assertEqual(report["success_rate"], 1.0)
        self.assertEqual(report["approval_gate_accuracy"], 1.0)
        self.assertEqual(report["error_recovery_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()

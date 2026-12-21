"""Unit tests for PaiGen v6.8 J.A.R.V.I.S. Duplex Core (STT cleanup, pre-ack, pronouns, pulse)."""

from pathlib import Path
import tempfile
import unittest

from paigen.brain.jarvis_core import JarvisCore, normalize_speech
from paigen.brain.owner_hub import OwnerHub


class TestJarvisCore(unittest.TestCase):
    def setUp(self):
        self.core = JarvisCore()
        self._tmp = tempfile.TemporaryDirectory()
        self.hub = OwnerHub(db_path=Path(self._tmp.name) / "jarvis_owner.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_stt_normalization_and_wake_stripping(self):
        self.assertEqual(
            normalize_speech("Hey Jarvis, um can you open link din please"),
            "open linkedin",
        )
        self.assertEqual(
            normalize_speech("uh ok paigen open g cmob"),
            "open gcmob",
        )
        self.assertEqual(
            normalize_speech("please search you tube for python dsa"),
            "search youtube for python dsa",
        )

    def test_clarification_guard_and_privacy_shield(self):
        vague = self.core.understand_intent("Hey Jarvis, send it")
        self.assertTrue(vague["needs_clarification"])
        self.assertIn("recipient", vague["clarifying_question"].lower())

        blocked = self.core.understand_intent("Read my Bank of Baroda UPI PIN")
        self.assertEqual(blocked["risk"], "blocked")
        self.assertIn("privacy shield", blocked["jarvis_ack"].lower())

    def test_follow_up_pronoun_resolution_and_ack_rotation(self):
        self.core.record_context(draft_id=7, task_id=3)
        a1 = self.core.understand_intent("approve it")
        self.assertEqual(a1["normalized_command"], "approve draft 7")
        self.assertEqual(a1["domain"], "social_life")
        self.assertTrue(a1["should_speak_ack"])

        a2 = self.core.understand_intent("type it")
        self.assertEqual(a2["normalized_command"], "type draft 7")
        self.assertNotEqual(a1["jarvis_ack"], a2["jarvis_ack"])

        t1 = self.core.understand_intent("mark it done")
        self.assertEqual(t1["normalized_command"], "complete task 3")

    def test_executive_pulse_reads_live_repo_and_owner_hub(self):
        self.hub.add_task("Finish RTU Sem 1 Python lab", priority="high", category="work")
        self.hub.stage_draft("linkedin", "Real build-in-public milestone.")
        pulse = self.core.run_executive_pulse(owner_hub=self.hub)
        self.assertEqual(pulse["status"], "success")
        self.assertEqual(pulse["life_counts"]["high_priority"], 1)
        self.assertEqual(pulse["life_counts"]["pending_approvals"], 1)
        self.assertIn("social draft(s) are waiting", pulse["spoken_summary"])
        self.assertIn("main", pulse["project"]["branch"])


if __name__ == "__main__":
    unittest.main()

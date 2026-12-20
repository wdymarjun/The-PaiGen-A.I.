"""Unit tests for PaiGen v6.1 OwnerHub (Personal Life, Work & Social Media Executive Agent)."""

from pathlib import Path
import tempfile
import unittest

from paigen.brain.muse_flow import MuseFlowEngine, MuseMode, MuseSentinel, RiskTier
from paigen.brain.owner_hub import OwnerHub, build_compose_url, split_x_thread


class TestOwnerHub(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.hub = OwnerHub(db_path=Path(self._tmp.name) / "owner_hub_test.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_tasks_priority_sorting_and_completion(self):
        t_low = self.hub.add_task("Clean downloads folder", category="personal", priority="low")
        t_high = self.hub.add_task("Ship PaiGen v6.1 update", category="work", priority="high", due_at="2026-12-22")
        t_crit = self.hub.add_task("Renew SSL cert", category="admin", priority="critical", due_at="2026-12-21")

        open_tasks = self.hub.list_tasks(status="open")
        self.assertEqual([t["id"] for t in open_tasks], [t_crit["id"], t_high["id"], t_low["id"]])

        done = self.hub.update_task_status(t_crit["id"], "done")
        self.assertEqual(done["status"], "done")
        self.assertEqual(len(self.hub.list_tasks(status="open")), 2)

        with self.assertRaises(KeyError):
            self.hub.update_task_status(9999, "done")

    def test_x_thread_splitter_and_compose_urls(self):
        long_post = (
            "Building a 100% local Muse-style personal agent on an 8GB laptop GPU taught us a few sharp lessons.\n\n"
            + " ".join(["Isolation matters more than prompt wording when untrusted text enters your loop."] * 8)
        )
        chunks = split_x_thread(long_post, limit=280)
        self.assertGreater(len(chunks), 1)
        for idx, ch in enumerate(chunks, start=1):
            self.assertLessEqual(len(ch), 280)
            self.assertTrue(ch.endswith(f"({idx}/{len(chunks)})"))

        self.assertTrue(build_compose_url("x", "Hello world").startswith("https://twitter.com/intent/tweet?text="))
        self.assertTrue(build_compose_url("linkedin", "Launch update").startswith("https://www.linkedin.com/feed/"))
        self.assertTrue(build_compose_url("email", "Body", subject="Hi", recipient="a@b.com").startswith("mailto:a@b.com?"))
        self.assertTrue(build_compose_url("whatsapp", "Hey", recipient="+919876543210").startswith("https://wa.me/919876543210?text="))

    def test_social_draft_approval_lifecycle_and_sentinel_guard(self):
        def fake_llm(messages, _opts):
            return "Shipped local Muse v6.1 today. Zero cloud leakage, full human approval before anything posts."

        draft = self.hub.draft_social_post("linkedin", "Launching PaiGen Muse v6.1", llm_caller=fake_llm)
        self.assertEqual(draft["status"], "pending_approval")
        self.assertEqual(draft["platform"], "linkedin")
        self.assertIn("human approval", draft["body"])

        approved = self.hub.decide_draft(draft["id"], "approve", note="looks good")
        self.assertEqual(approved["status"], "approved_ready")
        self.assertEqual(approved["approval_note"], "looks good")

        posted = self.hub.decide_draft(draft["id"], "posted")
        self.assertEqual(posted["status"], "posted")
        self.assertTrue(posted["posted_at"])

        # Sentinel MUST require approval on ARJUN and hard-block on CALL
        v_arjun = MuseSentinel.inspect_action("post_linkedin", "launch post", channel="ARJUN")
        self.assertTrue(v_arjun.requires_approval)
        self.assertEqual(v_arjun.risk_tier, RiskTier.HIGH_RISK_APPROVAL)

        v_call = MuseSentinel.inspect_action("post_x", "tweet", channel="CALL")
        self.assertFalse(v_call.allowed)
        self.assertEqual(v_call.risk_tier, RiskTier.BLOCKED)

    def test_call_channel_never_reads_or_mutates_owner_hub(self):
        self.hub.add_task("Secret roadmap", priority="high")
        self.assertIsNone(self.hub.handle_natural_command("daily briefing", channel="CALL"))
        self.assertIsNone(self.hub.handle_natural_command("approve draft 1", channel="CALL"))
        self.assertIsNone(self.hub.handle_natural_command("draft x post about password", channel="CALL"))

    def test_muse_flow_executive_mode_and_full_paren_math_fix(self):
        def fake_llm(messages, _opts):
            joined = " ".join(m.get("content", "") for m in messages)
            if "X" in joined and "ghostwriting" in joined:
                return "Local-first AI > cloud hype. PaiGen Muse v6.1 runs on 8GB VRAM and asks before posting."
            return "Calculated 1711.0 cleanly."

        engine = MuseFlowEngine(llm_caller=fake_llm)

        # Draft tweet alias routes straight to X in EXECUTIVE mode and stages pending_approval
        r_x = engine.execute(
            "draft tweet about local-first AI agents",
            [{"role": "user", "content": "draft tweet about local-first AI agents"}],
            owner_hub=self.hub,
        )
        self.assertEqual(r_x.mode, MuseMode.EXECUTIVE)
        self.assertIn("Staged X Draft #1", r_x.answer)
        self.assertIn("pending_approval", r_x.answer)
        self.assertEqual(len(self.hub.list_drafts(status="pending_approval")), 1)

        # Template-leak guard rejects "**Verdict:**" / pip install inside social copy
        r_guard = self.hub.draft_social_post(
            "linkedin",
            "local AI",
            llm_caller=lambda _m, _o: "**Verdict:** Run pip install torch==2.0.1",
        )
        self.assertNotIn("Verdict:", r_guard["body"])
        self.assertNotIn("pip install", r_guard["body"])

        # Add task + schedule + wellness + briefing
        r_t = engine.execute(
            "add high priority work task Publish LinkedIn demo due 2026-12-22",
            [{"role": "user", "content": "add high priority work task Publish LinkedIn demo due 2026-12-22"}],
            owner_hub=self.hub,
        )
        self.assertEqual(r_t.mode, MuseMode.EXECUTIVE)
        self.assertIn("HIGH", r_t.answer)

        r_s = engine.execute(
            "schedule Mentor sync at Tomorrow 11:00 AM",
            [{"role": "user", "content": "schedule Mentor sync at Tomorrow 11:00 AM"}],
            owner_hub=self.hub,
        )
        self.assertEqual(r_s.mode, MuseMode.EXECUTIVE)

        r_w = engine.execute(
            "log energy 4/5 sharp morning focus",
            [{"role": "user", "content": "log energy 4/5 sharp morning focus"}],
            owner_hub=self.hub,
        )
        self.assertEqual(r_w.mode, MuseMode.EXECUTIVE)

        r_b = engine.execute(
            "morning briefing",
            [{"role": "user", "content": "morning briefing"}],
            owner_hub=self.hub,
        )
        self.assertEqual(r_b.mode, MuseMode.EXECUTIVE)
        self.assertIn("Publish LinkedIn demo", r_b.answer)
        self.assertIn("Mentor sync", r_b.answer)
        self.assertIn("Draft #1", r_b.answer)
        self.assertIn("Energy 4/5", r_b.answer)

        # Outer-parentheses math expression extraction fix
        r_m = engine.execute(
            "agent: calculate (1450 * 0.18) + 1450",
            [{"role": "user", "content": "agent: calculate (1450 * 0.18) + 1450"}],
        )
        self.assertEqual(r_m.mode, MuseMode.AGENTIC)
        self.assertEqual(r_m.trace[0]["input"], "(1450 * 0.18) + 1450")
        self.assertAlmostEqual(r_m.trace[0]["observation"]["result"], 1711.0, places=3)


if __name__ == "__main__":
    unittest.main()

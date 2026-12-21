"""Unit tests for Arjun Singh profile loading, GitDigest, SkillCoach, LinkedInPublisher, and MuseSocialCopilot."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paigen.brain.owner_hub import OwnerHub, load_user_profile_md
from paigen.tools.git_digest import build_public_post_brief, collect_git_digest
from paigen.tools.linkedin_publisher import LinkedInPublisher
from paigen.tools.skill_coach import format_daily_coaching_plan, get_apm_case, get_daily_drill
from paigen.tools.social_copilot import MuseSocialCopilot


class TestMuseSuite(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.hub = OwnerHub(db_path=Path(self._tmp.name) / "suite_owner.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_user_profile_loaded_and_seeded_for_arjun(self):
        md = load_user_profile_md()
        self.assertIn("Arjun Singh", md)
        self.assertIn("wdymarjun", md)
        self.assertIn("veeranshu", md)
        self.assertIn("RIET Jaipur", md)
        self.assertIn("Google Associate Product Manager", md)

        res = self.hub.handle_natural_command("who am i", channel="ARJUN")
        self.assertIsNotNone(res)
        self.assertEqual(res["action"], "owner_profile")
        self.assertIn("Arjun Singh", res["reply"])

        # Privacy boundary: [CHANNEL: CALL] MUST never reveal Arjun's profile
        self.assertIsNone(self.hub.handle_natural_command("who am i", channel="CALL"))

    def test_git_digest_reads_real_repo_commits(self):
        digest = collect_git_digest(max_commits=3)
        self.assertTrue(digest["ok"])
        self.assertGreaterEqual(len(digest["commits"]), 1)
        brief = build_public_post_brief(digest)
        self.assertIn("Real engineering milestones shipped", brief)

    def test_skill_coach_tailored_drills_and_apm_case(self):
        dsa = get_daily_drill(day_index=0)
        apm = get_apm_case(day_index=0)
        self.assertIn("Sliding Window", dsa["topic"])
        self.assertIn("north-star", apm["prompt"].lower())
        txt = format_daily_coaching_plan()
        self.assertIn("Arjun Singh", txt)
        self.assertIn("RTU Sem 1", txt)

    def test_linkedin_publisher_enforces_hitl_and_dry_run(self):
        pub = LinkedInPublisher(access_token="", person_urn="")

        # Without HITL approval -> hard blocked!
        blocked = pub.publish_post("Shipped PaiGen Muse!", hitl_approved=False)
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["status"], "approval_required")

        # With approval and no OAuth token -> safe compose URL fallback
        no_tok = pub.publish_post("Shipped PaiGen Muse!", hitl_approved=True)
        self.assertTrue(no_tok["ok"])
        self.assertEqual(no_tok["status"], "oauth_not_configured")
        self.assertTrue(no_tok["compose_url"].startswith("https://www.linkedin.com/feed/"))

        # With approval and dry_run -> validates payload cleanly
        pub_ok = LinkedInPublisher(access_token="tok_test", person_urn="urn:li:person:12345")
        dry = pub_ok.publish_post("Shipped PaiGen Muse!", hitl_approved=True, dry_run=True)
        self.assertTrue(dry["ok"])
        self.assertEqual(dry["status"], "dry_run_ready")
        self.assertEqual(dry["payload"]["author"], "urn:li:person:12345")

    def test_social_copilot_stages_comment_and_blocks_auto_submit(self):
        res = MuseSocialCopilot.inspect_and_draft_comment(
            "linkedin",
            owner_hub=self.hub,
            llm_caller=lambda _m, _o: "Isolating tool execution behind an explicit approval gate beats prompt-only guardrails in production.",
            switch_screen=False,
            post_context_override="How do you stop AI agents from posting bad replies on LinkedIn?",
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["auto_submitted"])
        draft = res["draft"]
        self.assertEqual(draft["platform"], "linkedin_comment")
        self.assertEqual(draft["status"], "pending_approval")

        # Cannot type unapproved draft!
        unapproved = MuseSocialCopilot.type_approved_draft(draft, auto_submit=False, typer_fn=lambda _t: True)
        self.assertFalse(unapproved["ok"])
        self.assertEqual(unapproved["status"], "approval_required")

        # Approve draft first -> hard-block auto_submit=True!
        approved = self.hub.decide_draft(draft["id"], "approve")
        no_auto = MuseSocialCopilot.type_approved_draft(approved, auto_submit=True, typer_fn=lambda _t: True)
        self.assertFalse(no_auto["ok"])
        self.assertEqual(no_auto["status"], "blocked_auto_submit")

        # Approved + auto_submit=False -> types safely without hitting Post!
        typed = []
        ok_type = MuseSocialCopilot.type_approved_draft(approved, auto_submit=False, typer_fn=lambda t: typed.append(t) or True)
        self.assertTrue(ok_type["ok"])
        self.assertFalse(ok_type["auto_submitted"])
        self.assertEqual(len(typed), 1)
        self.assertIn("approval gate", typed[0])

    def test_owner_hub_publish_and_git_digest_commands(self):
        d = self.hub.stage_draft("linkedin", "Real test post from commits.")
        # Publishing unapproved draft is blocked
        r_blk = self.hub.handle_natural_command(f"publish draft {d['id']}")
        self.assertIn("Blocked by MuseSentinel HITL gate", r_blk["reply"])
        # Approve -> publishes/returns safe compose URL
        self.hub.decide_draft(d["id"], "approve")
        with patch("paigen.tools.linkedin_publisher.os.getenv", return_value=""):
            r_pub = self.hub.handle_natural_command(f"publish draft {d['id']}")
        self.assertIn("linkedin.com", r_pub["reply"])


if __name__ == "__main__":
    unittest.main()

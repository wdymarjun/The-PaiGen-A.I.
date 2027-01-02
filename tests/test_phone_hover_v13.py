import json
import unittest
from unittest.mock import patch

from paigen.brain.phone_agent import MusePhoneAgent


class TestPhoneHoverV13(unittest.TestCase):
    def setUp(self):
        self.agent = MusePhoneAgent(model_name="paigen-hover-v13:latest")

    def test_privacy_shield_blocks_sensitive_apps(self):
        for pkg in (
            "com.bankofbaroda.mconnect",
            "com.bankofbaroda.upi",
            "com.digilocker.android",
            "com.rs.mirae",
        ):
            step = self.agent.plan_next_step("check my balance", {"package": pkg, "visible_buttons": ["Balance"]})
            self.assertEqual(step["action"], "blocked", msg=f"Failed to block {pkg}")

    def test_recovery_hint_skips_fast_path_and_passes_ui_changed(self):
        captured = {}

        def _fake_llm(messages):
            captured["payload"] = json.loads(messages[1]["content"])
            return '{"action":"press_back","target":"back","text":"","reason":"Recovering from stuck modal."}'

        with patch.object(self.agent, "_call_llm", side_effect=_fake_llm):
            step = self.agent.plan_next_step(
                "tap Download image",
                {"package": "com.pinterest", "visible_buttons": ["Close", "Reload"], "visible_texts": ["Error"]},
                history=["tap_text:Download image -> fail", "tap_text:Download image -> fail"],
                ui_changed=False,
                recovery_hint="UI unchanged for 2 steps; press back or scroll.",
            )
        self.assertEqual(step["action"], "press_back")
        self.assertFalse(captured["payload"]["ui_changed"])
        self.assertIn("UI unchanged", captured["payload"]["recovery_hint"])

    def test_hover_v13_actions_preserved_not_coerced_to_done(self):
        for act in ("type_text", "swipe", "press_back", "press_home", "ask_user", "set_alarm", "set_timer"):
            reply = json.dumps({"action": act, "target": "t", "text": "x", "reason": "ok"})
            with patch.object(self.agent, "_call_llm", return_value=reply):
                step = self.agent.plan_next_step(
                    "complex unseen screen goal",
                    {"package": "com.obsidian.md", "visible_buttons": ["Quick Switcher"]},
                    ui_changed=False,
                    recovery_hint="Use model.",
                )
            self.assertEqual(step["action"], act)


if __name__ == "__main__":
    unittest.main()

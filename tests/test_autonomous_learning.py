import unittest

from paigen.brain.autonomous_learning import (
    AutonomousLearningController,
    LearningConsent,
)


class TestAutonomousLearning(unittest.TestCase):
    def test_disabled_consent_blocks_research(self):
        consent = LearningConsent(
            enabled=False,
            camera=False,
            microphone=False,
            desktop=False,
            external_ai=False,
            model_upgrade=False,
        )
        result = AutonomousLearningController(consent).research_once("SQLite WAL")
        self.assertEqual(result["status"], "blocked")

    def test_camera_requires_hardware_opt_in(self):
        consent = LearningConsent(
            enabled=True,
            camera=True,
            microphone=False,
            desktop=False,
            external_ai=False,
            model_upgrade=False,
        )
        result = AutonomousLearningController(consent).research_once("human emotion")
        self.assertEqual(result["status"], "blocked")
        self.assertIn("PAIGEN_CAMERA_ENABLED", result["reason"])

    def test_auto_upgrade_is_always_blocked(self):
        consent = LearningConsent(
            enabled=True,
            camera=False,
            microphone=False,
            desktop=False,
            external_ai=False,
            model_upgrade=True,
        )
        result = AutonomousLearningController(consent).research_once("LoRA safety")
        self.assertEqual(result["status"], "blocked")
        self.assertIn("upgrades", result["reason"])


if __name__ == "__main__":
    unittest.main()

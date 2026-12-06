import tempfile
import unittest
from pathlib import Path

from paigen.brain.project_executive import ProjectExecutive


class TestProjectExecutive(unittest.TestCase):
    def test_goal_plan_and_safe_status_action(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            repo = Path(temp_dir)
            db = repo / "projects.db"
            (repo / ".git").mkdir()

            executive = ProjectExecutive(db)
            goal = executive.create_goal("Inspect the repository", "Check repository state", str(repo))
            self.assertEqual(goal["title"], "Inspect the repository")
            self.assertEqual(len(goal["plan"]), 5)

            result = executive.run_safe_action(goal["id"], "status")
            self.assertIn("status", result)

    def test_only_allowlisted_safe_actions_run(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            repo = Path(temp_dir)
            executive = ProjectExecutive(repo / "projects.db")
            goal = executive.create_goal("Test allowlist", "Repository checks", str(repo))
            with self.assertRaises(ValueError):
                executive.run_safe_action(goal["id"], "rm")

    def test_destructive_action_is_staged(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            repo = Path(temp_dir)
            executive = ProjectExecutive(repo / "projects.db")
            goal = executive.create_goal("Release project", "Prepare a release", str(repo))
            staged = executive.stage_action(goal["id"], "deploy", {"target": "render"})
            self.assertEqual(staged["approval_status"], "awaiting_approval")


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

from paigen.brain import project_collaboration


class TestProjectCollaboration(unittest.TestCase):
    def test_external_agents_require_explicit_consent(self):
        events = []
        project_collaboration.run_project_collaboration(
            {
                "goal_id": 7,
                "description": "Build a dashboard",
                "repo_path": "unused",
                "agents": ["anthropic"],
                "allow_external": False,
            },
            events.append,
        )
        self.assertEqual(events[-1]["phase"], "consent")
        self.assertEqual(events[-1]["status"], "blocked")

    def test_parallel_agent_results_emit_checkpoints_without_source_paths(self):
        events = []
        repo_info = {
            "repo_root": "C:\\Private\\Projects\\Sample",
            "repo_name": "Sample",
            "branch": "main",
            "working_tree_dirty": False,
            "changed_file_count": 0,
        }

        with patch.object(project_collaboration, "_repository_context", return_value=repo_info), \
             patch.object(project_collaboration, "_open_agent_portal", return_value=True), \
             patch.object(project_collaboration, "_query_agent", side_effect=lambda agent, idea, context: f"{agent} analysis"):
            project_collaboration.run_project_collaboration(
                {
                    "goal_id": 8,
                    "description": "Build an app",
                    "repo_path": "C:\\Private\\Projects\\Sample",
                    "agents": ["ollama", "gemini"],
                    "allow_external": True,
                },
                events.append,
            )

        phases = [event["phase"] for event in events]
        self.assertIn("ollama", phases)
        self.assertIn("gemini", phases)
        self.assertEqual(phases[-1], "synthesis")
        serialized = str(events)
        self.assertNotIn("C:\\Private\\Projects", serialized)
        self.assertEqual(events[-1]["details"]["execution_note"], "No files were changed and no generated code was executed.")


if __name__ == "__main__":
    unittest.main()

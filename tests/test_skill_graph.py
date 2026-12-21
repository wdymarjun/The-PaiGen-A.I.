"""Unit tests for PaiGen v8.1 Dynamic Skill Graph & Pinterest/WhatsApp workflows."""

from pathlib import Path
import shutil
import tempfile
import unittest

from paigen.brain.app_skill_graph import AppSkillGraph
from paigen.brain.phone_agent import MusePhoneAgent


class TestAppSkillGraph(unittest.TestCase):
    def test_loads_real_vivo_v29_graph_and_blocks_sensitive_apps(self):
        sg = AppSkillGraph()
        st = sg.stats()
        self.assertGreaterEqual(st["total_apps"], 90)
        self.assertEqual(st["blocked_packages"], 4)
        self.assertTrue(sg.is_package_blocked("com.bankofbaroda.upi"))
        self.assertTrue(sg.is_package_blocked("com.digilocker.android"))
        self.assertTrue(sg.is_package_blocked("com.rs.mirae"))
        self.assertFalse(sg.is_package_blocked("com.pinterest"))
        self.assertEqual(sg.resolve_app("pinterest")["package"], "com.pinterest")
        self.assertEqual(sg.resolve_app("gallery")["package"], "com.vivo.gallery")
        self.assertEqual(sg.resolve_app("gemini")["package"], "com.google.android.apps.bard")

    def test_bfs_shortest_cross_app_handoff_paths(self):
        sg = AppSkillGraph()
        p_wp = sg.shortest_handoff_path("pinterest", "wallpaper_system")
        self.assertEqual(len(p_wp), 2)
        self.assertEqual(p_wp[0]["to"], "mediastore")
        self.assertEqual(p_wp[1]["to"], "wallpaper_system")

        p_gl = sg.shortest_handoff_path("gemini", "linkedin")
        self.assertEqual(len(p_gl), 1)
        self.assertEqual(p_gl[0]["mechanism"], "android_share_intent")

    def test_direct_intent_and_runtime_node_learning_blocks_sensitive(self):
        with tempfile.TemporaryDirectory() as td:
            copy_p = Path(td) / "graph.json"
            shutil.copy2(AppSkillGraph().graph_path, copy_p)
            sg = AppSkillGraph(graph_path=copy_p)

            url = sg.get_direct_intent("pinterest", "search", "dark samurai wallpaper")
            self.assertIn("dark%20samurai%20wallpaper", url)

            blk = sg.record_discovered_node("com.bankofbaroda.upi", "home", "Pay")
            self.assertFalse(blk["recorded"])

            ok = sg.record_discovered_node("com.pinterest", "pin_detail", "Download image", "com.pinterest:id/download")
            self.assertTrue(ok["recorded"])

    def test_pinterest_to_wallpaper_step_plan(self):
        agent = MusePhoneAgent(llm_caller=lambda _m, _o: '{"action":"done"}')
        plan = agent.build_step_plan("search dark samurai on pinterest and set wallpaper")
        self.assertEqual(plan["category"], "pinterest_to_wallpaper")
        actions = [s["action"] for s in plan["steps"]]
        self.assertEqual(actions, ["search_app", "tap_text", "tap_text", "poll_mediastore", "set_wallpaper_preview"])
        self.assertEqual(plan["steps"][0]["target"], "pinterest")
        self.assertIn("dark samurai", plan["steps"][0]["text"].lower())


if __name__ == "__main__":
    unittest.main()

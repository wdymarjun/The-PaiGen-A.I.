"""Tests for unified Gemini API failover when local Ollama or PC is offline."""

import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from paigen.brain import gemini_provider
from paigen.brain.cognitive import CognitiveBrain, TelemetryContext
from paigen.database.sqlite_store import SQLiteWALStore
from paigen.senses.desktop_controller import DesktopController
import vercel_cloud.api.index as vercel_api


class _DummyResp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class TestGeminiFailover(unittest.TestCase):
    def setUp(self):
        gemini_provider.OLLAMA_CIRCUIT.reset()
        self._td = tempfile.TemporaryDirectory()
        self.db = SQLiteWALStore(db_path=str(Path(self._td.name) / "test_brain.db"))
        self.brain = CognitiveBrain(db_store=self.db)

    def tearDown(self):
        gemini_provider.OLLAMA_CIRCUIT.reset()
        self._td.cleanup()

    def test_online_ollama_primary_never_calls_gemini(self):
        """When local Ollama responds, CognitiveBrain stays local and keeps Gemini untouched."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaFakeKey123"}), patch(
            "urllib.request.urlopen",
            return_value=_DummyResp({"message": {"content": "Local Ollama answer."}}),
        ), patch.object(gemini_provider, "generate_text") as mock_gem:
            ans = self.brain.query("hello", TelemetryContext(session_id="s1"))
        self.assertEqual(ans, "Local Ollama answer.")
        mock_gem.assert_not_called()
        self.assertFalse(gemini_provider.OLLAMA_CIRCUIT.is_open())

    def test_offline_ollama_failover_to_gemini_and_circuit_breaker(self):
        """When PAIGEN_ALLOW_GEMINI=1 and Ollama fails, trips circuit breaker and fails over to Gemini."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaFakeKey123", "PAIGEN_ALLOW_GEMINI": "1", "PAIGEN_DISABLE_GEMINI": "0", "PAIGEN_MIND_MODE": "auto"}), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ) as mock_ollama, patch.object(
            gemini_provider, "generate_text", return_value="Gemini failover reply."
        ) as mock_gem:
            ans1 = self.brain.query("explain circuits", TelemetryContext(session_id="s2"))
            self.assertEqual(ans1, "Gemini failover reply.")
            self.assertTrue(gemini_provider.OLLAMA_CIRCUIT.is_open())
            self.assertEqual(mock_ollama.call_count, 1)

            # Second call skips Ollama immediately via circuit breaker
            ans2 = self.brain.query("follow up", TelemetryContext(session_id="s2"))
            self.assertEqual(ans2, "Gemini failover reply.")
            self.assertEqual(mock_ollama.call_count, 1)
            self.assertEqual(mock_gem.call_count, 2)

    def test_offline_stream_failover_to_gemini(self):
        """Streaming query_stream yields Gemini tokens cleanly when PAIGEN_ALLOW_GEMINI=1 and Ollama is offline."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaFakeKey123", "PAIGEN_ALLOW_GEMINI": "1", "PAIGEN_DISABLE_GEMINI": "0", "PAIGEN_MIND_MODE": "auto"}), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("down"),
        ), patch.object(
            gemini_provider, "stream_text", return_value=iter(["Hello ", "from ", "Gemini!"])
        ):
            chunks = list(self.brain.query_stream("hi stream", TelemetryContext(session_id="s3")))
        self.assertEqual("".join(chunks), "Hello from Gemini!")

    def test_offline_without_gemini_key_returns_local_offline(self):
        """Without a configured Gemini key, offline Ollama returns the explicit offline notice."""
        with patch.dict(os.environ, {}, clear=False), patch.object(
            gemini_provider, "get_gemini_api_key", return_value=""
        ), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("down"),
        ):
            ans = self.brain.query("hello", TelemetryContext(session_id="s4"))
        self.assertIn("[Local Model Offline]", ans)

    def test_desktop_vision_and_planning_failover_with_privacy_guard(self):
        """DesktopController vision & planning fail over to Gemini offline (when allowed) while blocking private windows."""
        env_allow = {"GEMINI_API_KEY": "AIzaFakeKey123", "PAIGEN_ALLOW_GEMINI": "1", "PAIGEN_DISABLE_GEMINI": "0", "PAIGEN_MIND_MODE": "auto"}
        with patch.dict(os.environ, env_allow), patch.object(
            DesktopController, "capture_screen_base64", return_value="ZmFrZWpwZw=="
        ), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("ollama down"),
        ), patch.object(
            gemini_provider, "generate_vision", return_value="VS Code open with token AIzaSyDummySecretKey1234567890abcdefghi"
        ):
            out = DesktopController.analyze_live_screen("what is on screen?")
        self.assertIn("VS Code open", out)
        self.assertNotIn("AIzaSyDummySecretKey1234567890abcdefghi", out)

        with patch.dict(os.environ, env_allow), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("ollama down"),
        ), patch.object(
            gemini_provider, "generate_text", return_value="ZOOM_IN"
        ):
            act = DesktopController._plan_action_with_llm("please paigen zoom in")
        self.assertEqual(act, "ZOOM_IN")

        # SoM JSON fallback via Gemini when Ollama offline
        fake_img = Image.new("RGB", (1920, 1080), color=(20, 20, 20))
        cands = [{"id": 1, "name": "OK", "type": "Button", "rect": (100, 100, 180, 140), "center": (140, 120)}]
        with patch.dict(os.environ, env_allow), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("ollama down"),
        ), patch.object(
            gemini_provider, "generate_json", return_value={"box_id": 1, "confidence": 0.91}
        ):
            hit = DesktopController._som_select_box_or_coords("OK", fake_img, cands)
        self.assertEqual(hit[:2], (140, 120))

    def test_rest_interactions_and_render_cloud_gemini_v1(self):
        """Render cloud Gemini generateContent uses x-goog-api-key + gemini-3.5-flash-lite and includes cloud feed history."""
        seen = []

        def fake_urlopen(req, timeout=15):
            seen.append((req.full_url, dict(req.header_items()), json.loads(req.data.decode("utf-8"))))
            return _DummyResp({"candidates": [{"content": {"parts": [{"text": "Cloud Gemini reply."}]}}]})

        vercel_api._MEM_KV.clear()
        vercel_api._append_chat_feed("user", "My name is Arjun", origin="mobile")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaCloudTestKey"}), patch(
            "urllib.request.urlopen", side_effect=fake_urlopen
        ):
            res = vercel_api._cloud_llm_reply("What is my name?")

        self.assertEqual(res["engine"], "render_gemini")
        self.assertEqual(res["reply"], "Cloud Gemini reply.")
        url, headers, body = seen[0]
        self.assertIn("generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent", url)
        self.assertEqual(headers.get("X-goog-api-key"), "AIzaCloudTestKey")
        self.assertIn("My name is Arjun", json.dumps(body["contents"]))

    def test_local_ollama_only_mode_blocks_gemini_api(self):
        """Default personal-assistant mode stays strictly on Ollama and never invokes Gemini API."""
        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "AIzaFakeKey123",
                "PAIGEN_MIND_MODE": "",
                "PAIGEN_DISABLE_GEMINI": "",
                "PAIGEN_ALLOW_GEMINI": "",
                "PAIGEN_FRONTIER_ESCALATION": "1",
            },
        ), patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("ollama down"),
        ) as mock_url:
            self.assertTrue(gemini_provider.is_local_only_mode())
            self.assertFalse(gemini_provider.is_configured())
            self.assertEqual(gemini_provider.generate_text("hello"), "")
            self.assertIsNone(gemini_provider.generate_json("hello", {"type": "object"}))
            ans = self.brain.query("design complex distributed database", TelemetryContext(session_id="s_local"))
        self.assertIn("[Local Model Offline]", ans)
        # Only localhost Ollama URL was ever attempted, zero external Gemini API URLs
        for call in mock_url.call_args_list:
            req = call.args[0]
            url_str = getattr(req, "full_url", str(req))
            self.assertNotIn("generativelanguage.googleapis.com", url_str)


if __name__ == "__main__":
    unittest.main()

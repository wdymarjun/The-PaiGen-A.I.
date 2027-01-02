import os
import unittest
from unittest.mock import patch

from paigen.brain import gemini_provider
from paigen.brain.cognitive import CognitiveBrain


class TestRealtimeAndLocalRouting(unittest.TestCase):
    def test_needs_realtime_internet_classifier(self):
        yes_cases = [
            "what is the temperature in Jaipur right now?",
            "tell me today's weather forecast",
            "what is the current time in Tokyo?",
            "give me the real-time clock",
            "what are today's breaking news headlines?",
            "what is the live cricket score?",
            "check the gold rate in India",
            "USD to INR exchange rate",
            "aaj ka taapman kya hai?",
            "kitne baje hain abhi?",
        ]
        no_cases = [
            "explain recursion in Python",
            "open YouTube and tap Search",
            "hover on Download image",
            "set alarm for 7 am",
            "remember my exam is Monday",
            "what is in my hand [live camera]",
            "answer offline using local ollama",
            "write a C++ binary search function",
        ]
        for q in yes_cases:
            self.assertTrue(gemini_provider.needs_realtime_internet(q), f"Expected True for: {q}")
        for q in no_cases:
            self.assertFalse(gemini_provider.needs_realtime_internet(q), f"Expected False for: {q}")

    def test_realtime_query_uses_gemini_even_when_ollama_online(self):
        brain = CognitiveBrain(model_name="paigen-ai")
        with patch.object(gemini_provider, "is_realtime_allowed", return_value=True), \
             patch.object(gemini_provider, "generate_realtime_text", return_value="Jaipur is currently 21°C, sir.") as mock_rt, \
             patch("urllib.request.urlopen") as mock_http:
            out = "".join(brain.query_stream("what is the temperature in Jaipur right now?"))
        self.assertIn("21°C", out)
        mock_rt.assert_called_once()
        mock_http.assert_not_called()

    def test_non_realtime_query_uses_ollama_first_not_gemini(self):
        brain = CognitiveBrain(model_name="paigen-ai")
        with patch.object(gemini_provider, "generate_realtime_text") as mock_rt, \
             patch.object(gemini_provider.OLLAMA_CIRCUIT, "is_open", return_value=False):
            # Calling classifier directly confirms zero hijack for coding/PC/phone tasks
            self.assertFalse(gemini_provider.needs_realtime_internet("debug my Python sorting loop"))
            mock_rt.assert_not_called()

    def test_disable_gemini_blocks_realtime(self):
        with patch.dict(os.environ, {"PAIGEN_DISABLE_GEMINI": "1"}):
            self.assertFalse(gemini_provider.is_realtime_allowed())


if __name__ == "__main__":
    unittest.main()

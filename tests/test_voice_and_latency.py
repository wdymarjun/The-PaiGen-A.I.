"""Verification tests for PaiGen voice quality, normal pitch/speed, full-sentence TTS, and <6-7s flash latency."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "vercel_cloud") not in sys.path:
    sys.path.insert(0, str(ROOT / "vercel_cloud"))

import api.index as cloud_srv  # noqa: E402


class TestVoicePitchSpeedAndLatency(unittest.TestCase):
    def test_normal_pitch_speed_defaults_and_clamping(self) -> None:
        self.assertEqual(cloud_srv._sanitize_tts_rate(""), "+0%")
        self.assertEqual(cloud_srv._sanitize_tts_rate("+99%"), "+35%")
        self.assertEqual(cloud_srv._sanitize_tts_rate("-99%"), "-35%")
        self.assertEqual(cloud_srv._sanitize_tts_rate("bad"), "+0%")
        self.assertEqual(cloud_srv._sanitize_tts_pitch(""), "+0Hz")
        self.assertEqual(cloud_srv._sanitize_tts_pitch("+99Hz"), "+20Hz")
        self.assertEqual(cloud_srv._sanitize_tts_pitch("-99Hz"), "-20Hz")
        self.assertEqual(cloud_srv._sanitize_tts_pitch("bad"), "+0Hz")

    def test_detailed_answer_detection(self) -> None:
        self.assertFalse(cloud_srv._wants_detailed_answer("What is HTTP 429?"))
        self.assertFalse(cloud_srv._wants_detailed_answer("How is the weather?"))
        self.assertTrue(cloud_srv._wants_detailed_answer("Explain step by step how attention works"))
        self.assertTrue(cloud_srv._wants_detailed_answer("Write code for binary search in Python"))

    def test_no_stale_fast_pitch_or_dead_model_defaults(self) -> None:
        java_txt = (ROOT / "android/app/src/main/java/com/paigen/ai/MainActivity.java").read_text(encoding="utf-8")
        html_txt = (ROOT / "android/app/src/main/assets/index.html").read_text(encoding="utf-8")
        py_txt = (ROOT / "vercel_cloud/api/index.py").read_text(encoding="utf-8")

        self.assertIn("tts.setSpeechRate(1.0f)", java_txt)
        self.assertIn("tts.setPitch(1.0f)", java_txt)
        self.assertIn("TextToSpeech.QUEUE_ADD", java_txt)
        self.assertNotIn("setSpeechRate(1.22f)", java_txt)
        self.assertNotIn("0.78f", java_txt)

        self.assertIn("u.rate = 1.0;", html_txt)
        self.assertIn("u.pitch = 1.0;", html_txt)
        self.assertIn("en-GB-RyanNeural", html_txt)
        self.assertNotIn("en-AU-WilliamMultilingualNeural", html_txt)
        self.assertNotIn("u.rate = 1.22", html_txt)

        self.assertIn('"en-GB-RyanNeural"', py_txt)
        self.assertIn("gemini-3.5-flash-lite", py_txt)
        self.assertNotIn("en-AU-WilliamMultilingualNeural", py_txt)
        self.assertNotIn("en-US-AndrewMultilingualNeural", py_txt)

    def test_live_tts_full_sentence_and_cache(self) -> None:
        if os.getenv("PAIGEN_SKIP_LIVE_NET") == "1":
            self.skipTest("PAIGEN_SKIP_LIVE_NET=1")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), cloud_srv.handler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            en_sent = (
                "Good evening Arjun. All PaiGen systems are online, and I am speaking a complete sentence "
                "at normal speed and natural pitch from beginning to end."
            )
            url_en = f"http://127.0.0.1:{port}/api/audio/tts?" + urllib.parse.urlencode({"voice": "jarvis", "text": en_sent})
            t0 = time.time()
            with urllib.request.urlopen(url_en, timeout=15) as r:
                mp3_en = r.read()
                dt_miss = time.time() - t0
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers.get("X-PaiGen-Voice"), "en-GB-RyanNeural")
                self.assertEqual(r.headers.get("X-PaiGen-Rate"), "+0%")
                self.assertEqual(r.headers.get("X-PaiGen-Pitch"), "+0Hz")
            # Verify valid MPEG MP3 frame header (no leaked HTTP chunked-encoding hex prefixes!)
            self.assertEqual(r.headers.get("X-PaiGen-Cache"), "MISS")
            self.assertEqual(int(r.headers.get("Content-Length") or "0"), len(mp3_en))
            self.assertTrue(mp3_en[:2] in (b"\xff\xf3", b"\xff\xfb", b"\xff\xf2") or mp3_en[:3] == b"ID3", f"Corrupt MP3 header: {mp3_en[:4].hex()}")
            # 25+ words at 48kbps (~6KB/s) => expected >= 30KB if full sentence spoken
            self.assertGreaterEqual(len(mp3_en), 30000, f"EN MP3 looks truncated: {len(mp3_en)} bytes")

            # Cache HIT should be near-instant (<0.2s)
            t1 = time.time()
            with urllib.request.urlopen(url_en, timeout=5) as r2:
                mp3_hit = r2.read()
                dt_hit = time.time() - t1
                self.assertEqual(r2.headers.get("X-PaiGen-Cache"), "HIT")
                self.assertEqual(len(mp3_hit), len(mp3_en))
            self.assertLess(dt_hit, 0.25)

            hi_sent = "नमस्ते अर्जुन। सभी सिस्टम ऑनलाइन हैं और मैं अब पूरा वाक्य सामान्य गति और स्पष्ट आवाज़ में बोल रहा हूँ।"
            url_hi = f"http://127.0.0.1:{port}/api/audio/tts?" + urllib.parse.urlencode({"voice": "jarvis", "text": hi_sent})
            with urllib.request.urlopen(url_hi, timeout=15) as rh:
                mp3_hi = rh.read()
                self.assertEqual(rh.status, 200)
                self.assertEqual(rh.headers.get("X-PaiGen-Voice"), "hi-IN-MadhurNeural")
                self.assertEqual(rh.headers.get("X-PaiGen-Rate"), "+0%")
                self.assertEqual(rh.headers.get("X-PaiGen-Pitch"), "+0Hz")
            self.assertGreaterEqual(len(mp3_hi), 30000, f"HI MP3 looks truncated: {len(mp3_hi)} bytes")
            print(f"\n[VOICE_OK] EN RyanNeural miss={dt_miss:.2f}s hit={dt_hit*1000:.1f}ms bytes={len(mp3_en)} | HI MadhurNeural bytes={len(mp3_hi)}")
        finally:
            httpd.shutdown()

    def test_live_flash_latency_and_accuracy(self) -> None:
        key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
        if not key:
            kf = Path.home() / ".paigen" / "gemini_api_key"
            if kf.is_file():
                key = kf.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0].strip()
        if not key or os.getenv("PAIGEN_SKIP_LIVE_NET") == "1":
            self.skipTest("No live GEMINI_API_KEY available")

        cases = [
            ("What is HTTP 429?", ("too many", "rate limit", "limit")),
            ("What is 17 multiplied by 6?", ("102",)),
            ("अर्जुन को 'सर' कहकर एक शांत लाइन में बताओ कि सिस्टम ऑनलाइन है।", ("सर", "ऑनलाइन")),
        ]
        for q, expects in cases:
            os.environ["GEMINI_API_KEY"] = key
            res = cloud_srv._cloud_llm_reply(q)
            txt = (res.get("reply") or "").strip()
            ms = res.get("latency_ms") or 0
            print(f"\n[FLASH_OK] {ms}ms model={res.get('model')} q={q[:32]!r} -> {txt[:110]!r}")
            self.assertEqual(res.get("engine"), "render_gemini")
            self.assertLess(ms, 7000, f"Flash answer exceeded 7s: {ms}ms for {q}")
            self.assertTrue(txt.endswith((".", "!", "?", "।")), f"Sentence looks incomplete: {txt!r}")
            self.assertTrue(any(e in txt.lower() for e in expects), f"Accuracy check failed for {q!r}: {txt!r}")


if __name__ == "__main__":
    unittest.main()

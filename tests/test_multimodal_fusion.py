"""
Tests for PaiGen Live Camera + Mic Multimodal Fusion, CognitiveBrain Streaming & Face Pipeline
Architect: Arjun Singh
"""

import struct
import tempfile
import unittest
from unittest.mock import patch

import paigen_face
from paigen.brain.cognitive import CognitiveBrain, TelemetryContext
from paigen.brain.psychology import PsychologicalEngine
from paigen.core.multimodal_fusion import MultimodalAffectFusion, extract_acoustic_features
from paigen.database.sqlite_store import SQLiteWALStore


def _make_pcm(amplitude: int = 3000, seconds: float = 2.0, rate: int = 16000) -> bytes:
    n = int(rate * seconds)
    return struct.pack("<" + ("h" * n), *([amplitude, -amplitude] * (n // 2)))


class TestMultimodalCameraMicPipeline(unittest.TestCase):
    def test_extract_acoustic_features_and_wpm(self):
        pcm = _make_pcm(amplitude=3200, seconds=3.0, rate=16000)
        feat = extract_acoustic_features(pcm, 16000, "yaar bahut thak gaya hoon aaj")
        self.assertGreater(feat["duration_sec"], 2.5)
        self.assertGreater(feat["rms_energy"], 0.1)
        self.assertGreater(feat["words_per_min"], 50.0)

        silent = _make_pcm(amplitude=10, seconds=1.0, rate=16000)
        sil_feat = extract_acoustic_features(silent, 16000, "")
        self.assertLess(sil_feat["rms_energy"], 0.01)

    def test_multimodal_fusion_clears_focus_and_detects_fatigue(self):
        fusion = MultimodalAffectFusion(ema_alpha=0.5)
        s1 = fusion.ingest_visual("focused", "User leaning forward coding silently")
        self.assertTrue(s1.is_deep_focus)
        self.assertIn("sustained_deep_focus", s1.perception_signals)

        # Next turn: happy/relaxed camera + low-energy slow speech -> deep focus clears, fatigue detected
        s2 = fusion.ingest_visual("tired", "AU45 heavy eyelids and slouched posture", face_detected=True)
        self.assertFalse(s2.is_deep_focus)
        s3 = fusion.ingest_voice(
            "Yaar bahut neend aa rahi hai eyes hurt",
            duration_sec=4.0,
            rms_energy=0.14,
            words_per_min=75.0,
        )
        self.assertGreaterEqual(s3.inferred_fatigue, 0.65)
        self.assertIn("eye_strain", s3.perception_signals)
        self.assertEqual(s3.recommended_face_emotion, "SAD")
        self.assertIn("[LIVE CAMERA & MIC TELEMETRY]", s3.prompt_context)

    def test_psychological_engine_accepts_perception_signals(self):
        eng = PsychologicalEngine.get_instance()
        prof = eng.analyze(
            "Debug loop not stopping at 2am",
            speaker_role="arjun",
            perception_signals=["eye_strain", "slouched_posture"],
            continuous_work_mins=140,
            consecutive_errors=3,
        )
        self.assertIn("PSYCHOLOGICAL ENGINE TELEMETRY", prof.prompt_directive)
        self.assertGreater(len(prof.active_mental_models), 0)

    def test_cognitive_query_stream_yields_autolearner_and_skips_hijack_on_camera(self):
        with tempfile.TemporaryDirectory() as td:
            db = SQLiteWALStore(db_path=f"{td}/cog.db")
            brain = CognitiveBrain(db_store=db)

            # 1. Verify query_stream yields AutoLearner result directly (no StopIteration empty yield bug)
            with patch.object(brain, "_auto_wikipedia_context", return_value=""), \
                 patch.object(brain, "_recall_learned_context", return_value=""), \
                 patch("paigen.brain.autolearner.ask_paigen", return_value="Verified tool answer.") as mock_ask:
                tokens = list(brain.query_stream("what is FastAPI", ctx=TelemetryContext(session_id="s1")))
            self.assertEqual("".join(tokens), "Verified tool answer.")
            mock_ask.assert_called_once()

            # 2. Verify live camera perception bypasses ask_paigen web search hijack
            with patch.object(brain, "_auto_wikipedia_context", return_value=""), \
                 patch.object(brain, "_recall_learned_context", return_value=""), \
                 patch("paigen.brain.autolearner.ask_paigen") as mock_ask2, \
                 patch("paigen.brain.gemini_provider.is_configured", return_value=True), \
                 patch("paigen.brain.gemini_provider.stream_text", return_value=iter(["You are holding a silver mug."])), \
                 patch("urllib.request.urlopen", side_effect=OSError("offline")):
                toks2 = list(brain.query_stream("[LIVE CAMERA PERCEPTION]: silver mug\n\nwhat is in my hand", ctx=TelemetryContext(session_id="s2")))
            mock_ask2.assert_not_called()
            self.assertIn("silver mug", "".join(toks2))

    def test_face_app_vision_parser_updates_fusion_telemetry(self):
        paigen_face._apply_vision_description(
            "[EMOTION: tired] Arjun looks fatigued rubbing eyes.",
            face_detected=True,
            motion=4.0,
        )
        self.assertGreaterEqual(paigen_face.telemetry.inferred_fatigue, 0.5)
        self.assertFalse(paigen_face.telemetry.is_deep_focus)
        self.assertIn("eye_strain", paigen_face.telemetry.perception_signals)
        self.assertEqual(paigen_face.state.target_emotion, paigen_face.Emotion.SAD)


if __name__ == "__main__":
    unittest.main()

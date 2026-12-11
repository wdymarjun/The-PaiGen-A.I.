"""Comprehensive tests for VisualCompanion face memory, subtle details, habits, and human bonding."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from paigen.brain.cognitive import CognitiveBrain, TelemetryContext
from paigen.core.multimodal_fusion import MultimodalAffectFusion
from paigen.database.sqlite_store import SQLiteWALStore
from paigen.senses.room_sentinel import RoomSentinel
from paigen.senses.visual_companion import VisualCompanion, extract_face_descriptor


def _make_synthetic_face(variant: str = "arjun", luma_scale: float = 1.0, bias: float = 0.0) -> np.ndarray:
    """Creates a synthetic 96x96 BGR portrait with distinct facial landmark geometry."""
    img = np.full((96, 96, 3), 90, dtype=np.float32)
    if variant == "arjun":
        # Wide-set eyes, vertical nose bridge, curved smile band
        img[24:36, 20:36] = 215
        img[24:36, 58:74] = 215
        img[36:60, 44:52] = 230
        img[66:74, 30:66] = 205
        img[14:20, 22:72] = 45
    else:
        # Close narrow eyes, triangular jaw shadow, flat thin brow
        img[30:38, 34:44] = 225
        img[30:38, 52:62] = 225
        img[42:54, 42:54] = 175
        img[68:84, 24:72] = 35
        img[12:18, 12:84] = 195
    scaled = np.clip(img * luma_scale + bias, 0, 255).astype(np.uint8)
    return scaled


class TestVisualCompanion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "companion_test.db"
        self.db = SQLiteWALStore(db_path=self.db_path)
        self.vc = VisualCompanion(db_store=self.db, match_threshold=0.78)

    def tearDown(self):
        self.tmp.cleanup()

    def test_illumination_invariant_face_recognition_and_sqlite_persistence(self):
        """Recognizes Arjun across bright-to-dim lighting shifts, persists across restart, rejects strangers."""
        arjun_day = _make_synthetic_face("arjun", luma_scale=1.1, bias=10.0)
        arjun_night = _make_synthetic_face("arjun", luma_scale=0.52, bias=-12.0)
        stranger = _make_synthetic_face("stranger", luma_scale=1.0, bias=0.0)

        emb = extract_face_descriptor(arjun_day)
        self.assertIsNotNone(emb)
        self.assertEqual(len(emb), 128)

        enr = self.vc.enroll_face(arjun_day, display_name="Arjun", relation="owner", face_box=(0, 0, 96, 96))
        self.assertEqual(enr["status"], "success")
        self.assertEqual(enr["person_id"], "arjun")

        # Simulate full app restart by constructing a brand-new VisualCompanion on same SQLite DB
        restarted_vc = VisualCompanion(db_store=SQLiteWALStore(db_path=self.db_path), match_threshold=0.78)
        night_match = restarted_vc.observe_frame(arjun_night, face_box=(0, 0, 96, 96), now_ts=1000.0, current_hour=23.2)
        self.assertTrue(night_match.recognized)
        self.assertEqual(night_match.display_name, "Arjun")
        self.assertGreaterEqual(night_match.confidence, 0.78)
        self.assertTrue(night_match.greeting_suggestion)

        # No repeat greeting spam 60 seconds later
        repeat_match = restarted_vc.observe_frame(arjun_night, face_box=(0, 0, 96, 96), now_ts=1060.0, current_hour=23.25)
        self.assertTrue(repeat_match.recognized)
        self.assertEqual(repeat_match.greeting_suggestion, "")

        # Stranger does not spoof Arjun
        stranger_match = restarted_vc.observe_frame(stranger, face_box=(0, 0, 96, 96), now_ts=1100.0)
        self.assertFalse(stranger_match.recognized)
        self.assertEqual(stranger_match.display_name, "Unknown Visitor")

        # Privacy wipe removes face, details, and habits cleanly
        self.assertTrue(restarted_vc.db.forget_person("arjun"))
        self.assertIsNone(restarted_vc.db.get_known_face("arjun"))

    def test_subtle_detail_noticing_habits_and_relational_bond(self):
        """Notices changes (glasses/headphones/desk mug/rubbing eyes), learns habits, and nurtures bond."""
        arjun_img = _make_synthetic_face("arjun")
        self.vc.enroll_face(arjun_img, display_name="Arjun", relation="owner", face_box=(0, 0, 96, 96))
        start_bond = self.vc.db.get_known_face("arjun")["bond_score"]

        # Pass 1: focused with coffee mug at night
        p1 = self.vc.ingest_visual_details(
            {
                "expression": "focused",
                "glasses_worn": False,
                "headphones_worn": False,
                "outfit_note": "dark hoodie",
                "held_or_desk_item": "coffee mug",
                "posture_cue": "upright",
                "lighting": "warm_lamp",
                "notable_detail": "sitting upright with a warm mug beside the laptop",
            },
            person_id="arjun",
            current_hour=23.0,
        )
        self.assertTrue(any("coffee mug" in c for c in p1["fresh_changes"]))

        # Pass 2: put on glasses & headphones later, rubbing eyes in dark glow
        vlm_json = {
            "expression": "tired",
            "glasses_worn": True,
            "headphones_worn": True,
            "outfit_note": "dark hoodie",
            "held_or_desk_item": "coffee mug",
            "posture_cue": "rubbing_eyes",
            "lighting": "dark_screen_glow",
            "notable_detail": "put on glasses and headphones, rubbing eyes under monitor light",
        }
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps({"message": {"content": json.dumps(vlm_json)}}).encode("utf-8")
        fake_resp.__enter__ = lambda s: s
        fake_resp.__exit__ = lambda s, *_a: None

        with patch("urllib.request.urlopen", return_value=fake_resp):
            p2 = self.vc.analyze_details_with_vlm("ZmFrZQ==", person_id="arjun", question="how do i look")

        self.assertIn("put on glasses", p2["fresh_changes"])
        self.assertIn("put on headphones", p2["fresh_changes"])

        details = [d["detail_text"] for d in self.vc.db.get_person_details("arjun")]
        habits = {h["habit_key"]: h for h in self.vc.db.get_person_habits("arjun")}
        self.assertTrue(any("coffee mug" in d for d in details))
        self.assertIn("tea_coffee_desk_habit", habits)
        self.assertIn("screen_glasses_habit", habits)
        self.assertIn("pushing_past_fatigue", habits)
        self.assertGreater(self.vc.db.get_known_face("arjun")["bond_score"], start_bond)

        # Caring check-in triggers after >= 55 mins of continuous work
        with self.vc._lock:
            self.vc.session_first_seen_ts = 1000.0
            self.vc.last_care_prompt_ts = 0.0
        care = self.vc.evaluate_caring_checkin("arjun", now_ts=1000.0 + 60.0 * 60.0)
        self.assertIn("eye break", care.lower())

    def test_cognitive_brain_and_multimodal_fusion_carry_bond_context(self):
        """CognitiveBrain prompt & MultimodalAffectFusion surface recognized person, details, and habits."""
        arjun_img = _make_synthetic_face("arjun")
        self.vc.enroll_face(arjun_img, display_name="Arjun", relation="owner", face_box=(0, 0, 96, 96))
        self.vc.ingest_visual_details(
            {
                "expression": "smiling",
                "glasses_worn": True,
                "headphones_worn": True,
                "held_or_desk_item": "tea cup",
                "posture_cue": "upright",
                "lighting": "daylight",
                "notable_detail": "smiling while wearing glasses",
            },
            person_id="arjun",
            current_hour=10.5,
        )

        brain = CognitiveBrain(db_store=self.db)
        ctx = TelemetryContext(user_name="Arjun", session_id="bond_session")
        prompt = brain.build_dynamic_system_prompt(ctx, user_query="hey buddy")
        self.assertIn("RECOGNIZED COMPANION MEMORY", prompt)
        self.assertIn("wears glasses while at screen", prompt)
        self.assertGreaterEqual(ctx.trust_score, 20.0)

        fusion = MultimodalAffectFusion()
        snap = fusion.ingest_visual(
            "smiling",
            "smiling while wearing glasses",
            face_detected=True,
            person_name="Arjun",
            identity_confidence=0.94,
            bond_score=ctx.trust_score,
            noticed_details=["wearing glasses today"],
            active_habits=["screen_glasses_habit"],
        )
        self.assertEqual(snap.recognized_person, "Arjun")
        self.assertIn("person=Arjun", snap.prompt_context)
        self.assertIn("wearing glasses today", snap.prompt_context)

    def test_room_sentinel_welcomes_recognized_family_when_bluetooth_off(self):
        """RoomSentinel recognizes enrolled faces cleanly when Bluetooth is unavailable in auto mode."""
        RoomSentinel.reset_state()
        RoomSentinel.set_mode("auto")
        RoomSentinel.set_tripwire(0.20, 0.15, 0.80, 0.90, 0.55)

        bg = np.zeros((288, 352, 3), dtype=np.uint8)
        f_out = bg.copy()
        f_out[50:110, 120:200] = 200
        f_in = bg.copy()
        f_in[160:240, 120:200] = 220

        spoken = []
        RoomSentinel.process_frame(bg, now_ts=100.0)
        with patch.object(RoomSentinel, "_generate_welcome_text", return_value="Welcome home, Priya!"):
            RoomSentinel.process_frame(
                f_out,
                now_ts=101.0,
                owner_checker=lambda: False,
                person_detector=lambda _r: (40, 10, 50, 60),
                speak_fn=spoken.append,
                face_verifier=lambda _f: {"recognized": True, "display_name": "Priya", "relation": "family", "bond_score": 45.0},
            )
            ev = RoomSentinel.process_frame(
                f_in,
                now_ts=102.0,
                owner_checker=lambda: False,
                person_detector=lambda _r: (40, 120, 50, 80),
                speak_fn=spoken.append,
                face_verifier=lambda _f: {"recognized": True, "display_name": "Priya", "relation": "family", "bond_score": 45.0},
            )
        self.assertIsNotNone(ev)
        self.assertEqual(ev["action"], "welcome")
        self.assertEqual(ev["recognized_person"], "Priya")
        self.assertEqual(spoken, ["Welcome home, Priya!"])

    def test_face_app_identity_commands_enroll_recognize_and_forget(self):
        """Voice/chat identity commands in paigen_face enroll, inspect bond, and wipe cleanly."""
        import paigen_face

        arjun_img = _make_synthetic_face("arjun")
        temp_vc = VisualCompanion(db_store=self.db, match_threshold=0.78)
        with patch.object(paigen_face, "visual_companion", temp_vc), \
             patch.object(paigen_face.state, "latest_frame_bgr", arjun_img):
            enr_reply = paigen_face._handle_camera_identity_command("remember my face as TestUser")
            self.assertIn("Testuser", enr_reply)
            self.assertIn("zero photos saved", enr_reply)

            who_reply = paigen_face._handle_camera_identity_command("who am i")
            self.assertIn("Testuser", who_reply)
            self.assertIn("Bond", who_reply)

            wipe_reply = paigen_face._handle_camera_identity_command("forget my face")
            self.assertIn("cleared", wipe_reply.lower())
            self.assertIsNone(self.db.get_known_face("testuser"))


if __name__ == "__main__":
    unittest.main()

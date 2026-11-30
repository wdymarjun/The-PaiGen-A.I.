"""Tests for RoomSentinel CAM2 doorway tripwire, Bluetooth presence fusion, and cooldown gating."""

import unittest
from unittest.mock import patch

import numpy as np

from paigen.senses.room_sentinel import RoomSentinel, build_rtsp_url


class TestRoomSentinel(unittest.TestCase):
    def setUp(self):
        RoomSentinel._active = False
        RoomSentinel._mode = "auto"
        RoomSentinel._channel = 2
        RoomSentinel._cooldown_sec = 60.0
        RoomSentinel._last_trigger_ts = 0.0
        RoomSentinel._prev_centroid_y = None
        RoomSentinel._last_gray_roi = None
        RoomSentinel._recent_events = []
        RoomSentinel._frames_processed = 0
        RoomSentinel.set_tripwire(0.20, 0.15, 0.80, 0.90, 0.55)

    def test_rtsp_url_encoding_and_channel(self):
        """URL-encodes '@' in password and targets channel 2 sub-stream by default."""
        url = build_rtsp_url(
            config={
                "rtsp_host": "192.168.31.64",
                "rtsp_port": 554,
                "username": "admin",
                "password": "Pass@123",
                "channel": 2,
                "sub_stream_subtype": 1,
            }
        )
        self.assertEqual(url, "rtsp://admin:Pass%40123@192.168.31.64:554/cam/realmonitor?channel=2&subtype=1")

    def test_static_frames_ignore_ml_and_llm(self):
        """Stage-1 motion gate skips ML/LLM when doorway ROI is static."""
        blank = np.zeros((288, 352, 3), dtype=np.uint8)
        self.assertIsNone(RoomSentinel.process_frame(blank, now_ts=100.0))
        with patch.object(RoomSentinel, "_detect_person_in_roi") as mock_det:
            ev = RoomSentinel.process_frame(blank, now_ts=101.0)
        self.assertIsNone(ev)
        mock_det.assert_not_called()

    def test_person_entering_with_owner_triggers_welcome_and_cooldown(self):
        """Crossing doorway with owner Bluetooth present triggers Jarvis welcome and enforces 60s cooldown."""
        f1 = np.zeros((288, 352, 3), dtype=np.uint8)
        f2 = np.zeros((288, 352, 3), dtype=np.uint8)
        f2[70:220, 120:220] = 220  # Bright person silhouette in doorway ROI

        RoomSentinel.process_frame(f1, now_ts=100.0)
        spoken = []
        with patch.object(RoomSentinel, "_generate_welcome_text", return_value="Welcome home, Arjun."):
            ev = RoomSentinel.process_frame(
                f2,
                now_ts=110.0,
                owner_checker=lambda: True,
                person_detector=lambda _roi: (40, 60, 50, 110),
                speak_fn=spoken.append,
            )
            self.assertIsNotNone(ev)
            self.assertEqual(ev["action"], "welcome")
            self.assertEqual(spoken, ["Welcome home, Arjun."])

            # Cooldown active (only 10s later): must NOT re-trigger
            ev2 = RoomSentinel.process_frame(
                f1,
                now_ts=120.0,
                owner_checker=lambda: True,
                person_detector=lambda _roi: (40, 60, 50, 110),
                speak_fn=spoken.append,
            )
            self.assertIsNone(ev2)

    def test_armed_unknown_visitor_triggers_security_alert(self):
        """Armed mode with no owner Bluetooth triggers vision description & security alert."""
        RoomSentinel.set_mode("armed")
        f1 = np.zeros((288, 352, 3), dtype=np.uint8)
        f2 = np.zeros((288, 352, 3), dtype=np.uint8)
        f2[70:220, 120:220] = 240

        RoomSentinel.process_frame(f1, now_ts=200.0)
        spoken = []
        with patch.object(
            RoomSentinel, "_describe_visitor_frame", return_value="Person in jacket entered doorway."
        ), patch.object(RoomSentinel, "_save_alert_snapshot", return_value="alert.jpg"):
            ev = RoomSentinel.process_frame(
                f2,
                now_ts=270.0,
                owner_checker=lambda: False,
                person_detector=lambda _roi: (40, 60, 50, 110),
                speak_fn=spoken.append,
            )
        self.assertIsNotNone(ev)
        self.assertEqual(ev["action"], "security_alert")
        self.assertEqual(ev["message"], "Person in jacket entered doorway.")
        self.assertEqual(len(spoken), 1)


if __name__ == "__main__":
    unittest.main()

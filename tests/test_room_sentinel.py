"""Comprehensive tests for RoomSentinel CAM2 doorway tripwire, presence fusion, and resilience."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from paigen.senses.room_sentinel import (
    RoomSentinel,
    _select_reachable_rtsp_url,
    build_candidate_rtsp_urls,
    build_rtsp_url,
    redact_rtsp_url,
)


def _make_frame(
    height: int = 288,
    width: int = 352,
    bg: int = 0,
    box: tuple[int, int, int, int] | None = None,
    fg: int = 220,
) -> np.ndarray:
    """Creates a synthetic BGR frame with an optional bright silhouette box (x, y, w, h)."""
    frame = np.full((height, width, 3), bg, dtype=np.uint8)
    if box is not None:
        x, y, w, h = box
        frame[y : y + h, x : x + w] = fg
    return frame


class TestRoomSentinelHardened(unittest.TestCase):
    def setUp(self):
        RoomSentinel.reset_state()
        RoomSentinel.set_tripwire(0.20, 0.15, 0.80, 0.90, 0.55)

    # ── 1. RTSP URL Construction & Credential Safety ──────────────────────────

    def test_rtsp_url_encodes_all_reserved_password_chars_and_redacts(self):
        """Encodes '@', ':', '/', '#', '?', and '%' cleanly and redacts credentials for logs."""
        url = build_rtsp_url(
            config={
                "rtsp_host": "192.168.31.64",
                "rtsp_port": 554,
                "username": "admin@home",
                "password": "P@ss:1/2#3?%4",
                "channel": 2,
                "sub_stream_subtype": 1,
            }
        )
        self.assertEqual(
            url,
            "rtsp://admin%40home:P%40ss%3A1%2F2%233%3F%254@192.168.31.64:554/cam/realmonitor?channel=2&subtype=1",
        )
        self.assertEqual(
            redact_rtsp_url(url),
            "rtsp://***:***@192.168.31.64:554/cam/realmonitor?channel=2&subtype=1",
        )

    def test_rtsp_url_rejects_empty_host(self):
        """Invalid/missing host fails fast instead of producing a broken 'rtsp://:@:554' URL."""
        with self.assertRaises(ValueError):
            build_rtsp_url(config={"rtsp_host": "", "username": "admin", "password": "pw"})

    # ── 2. Malformed Frame & Tripwire Bounds Resilience ───────────────────────

    def test_malformed_frames_do_not_crash_pipeline(self):
        """RTSP hiccups (None, empty arrays, 1D noise) return None safely."""
        for bad in (None, np.array([]), np.zeros((0, 0, 3), dtype=np.uint8)):
            self.assertIsNone(RoomSentinel.process_frame(bad, now_ts=10.0))

    def test_grayscale_frame_is_handled_gracefully(self):
        """2D grayscale frames from monochrome sub-streams do not crash BGR-to-gray conversion."""
        gray = np.zeros((288, 352), dtype=np.uint8)
        self.assertIsNone(RoomSentinel.process_frame(gray, now_ts=10.0))

    # ── 3. Stage-1 Motion Gate & IR-Cut Flicker Rejection ─────────────────────

    def test_static_frames_skip_detector_and_bluetooth_scan(self):
        """Static ROI skips BOTH person detection and Bluetooth presence polling."""
        blank = _make_frame(bg=10)
        owner_mock = MagicMock(return_value=True)
        det_mock = MagicMock(return_value=(40, 120, 50, 80))

        self.assertIsNone(RoomSentinel.process_frame(blank, now_ts=100.0, owner_checker=owner_mock, person_detector=det_mock))
        self.assertIsNone(RoomSentinel.process_frame(blank, now_ts=101.0, owner_checker=owner_mock, person_detector=det_mock))

        det_mock.assert_not_called()
        owner_mock.assert_not_called()

    def test_uniform_light_switch_or_ir_cut_flicker_does_not_false_trigger(self):
        """Sudden uniform brightness shift across the entire doorway ROI should NOT trigger ML/alert."""
        RoomSentinel.set_mode("armed")
        dark = _make_frame(bg=20)
        bright = _make_frame(bg=200)  # Room light switched on or IR cut engaged

        det_mock = MagicMock(return_value=(40, 120, 50, 80))
        RoomSentinel.process_frame(dark, now_ts=100.0, person_detector=det_mock)
        ev = RoomSentinel.process_frame(
            bright,
            now_ts=100.5,
            owner_checker=lambda: False,
            person_detector=det_mock,
            speak_fn=lambda _msg: None,
        )
        self.assertIsNone(ev)
        det_mock.assert_not_called()

    # ── 4. True Multi-Frame Directional Tripwire Crossing ─────────────────────

    def test_true_entry_crossing_triggers_welcome_and_enforces_exact_cooldown(self):
        """
        Person moves from outside/top side of tripwire across line_y=0.55 to inside.
        Verifies trigger on crossing, suppression at +59s, and re-arm at +61s.
        """
        f_bg = _make_frame()
        f_outside = _make_frame(box=(120, 50, 80, 60))
        f_inside = _make_frame(box=(120, 160, 80, 80))

        roi_outside = (40, 10, 50, 60)   # centroid y=40 (< 119)
        roi_inside = (40, 120, 50, 80)   # centroid y=160 (> 119)

        spoken = []
        owner_mock = MagicMock(return_value=True)

        RoomSentinel.process_frame(f_bg, now_ts=100.0)

        with patch.object(RoomSentinel, "_generate_welcome_text", return_value="Welcome home, Arjun."):
            ev_pre = RoomSentinel.process_frame(
                f_outside, now_ts=105.0, owner_checker=owner_mock,
                person_detector=lambda _roi: roi_outside, speak_fn=spoken.append,
            )
            self.assertIsNone(ev_pre)

            ev_in = RoomSentinel.process_frame(
                f_inside, now_ts=110.0, owner_checker=owner_mock,
                person_detector=lambda _roi: roi_inside, speak_fn=spoken.append,
            )
            self.assertIsNotNone(ev_in)
            self.assertEqual(ev_in["action"], "welcome")
            self.assertEqual(spoken, ["Welcome home, Arjun."])

            # Within cooldown (delta = 59s < 60s) -> suppressed
            RoomSentinel.process_frame(
                f_outside, now_ts=168.0, owner_checker=owner_mock,
                person_detector=lambda _roi: roi_outside, speak_fn=spoken.append,
            )
            ev_cool = RoomSentinel.process_frame(
                f_inside, now_ts=169.0, owner_checker=owner_mock,
                person_detector=lambda _roi: roi_inside, speak_fn=spoken.append,
            )
            self.assertIsNone(ev_cool)

            # After cooldown expires (delta = 61.5s >= 60s) -> triggers again
            RoomSentinel.process_frame(
                f_outside, now_ts=170.5, owner_checker=owner_mock,
                person_detector=lambda _roi: roi_outside, speak_fn=spoken.append,
            )
            ev_again = RoomSentinel.process_frame(
                f_inside, now_ts=171.5, owner_checker=owner_mock,
                person_detector=lambda _roi: roi_inside, speak_fn=spoken.append,
            )
            self.assertIsNotNone(ev_again)
            self.assertEqual(ev_again["action"], "welcome")
            self.assertEqual(len(spoken), 2)

    def test_person_exiting_room_does_not_trigger_false_entry_alert(self):
        """Crossing from inside (y=160) to outside (y=40) is an EXIT and must NOT fire security alert."""
        RoomSentinel.set_mode("armed")
        f_bg = _make_frame()
        f_inside = _make_frame(box=(120, 160, 80, 80))
        f_outside = _make_frame(box=(120, 50, 80, 60))

        spoken = []
        RoomSentinel.process_frame(f_bg, now_ts=200.0)
        RoomSentinel.process_frame(
            f_inside, now_ts=201.0, owner_checker=lambda: False,
            person_detector=lambda _roi: (40, 120, 50, 80), speak_fn=spoken.append,
        )
        ev_exit = RoomSentinel.process_frame(
            f_outside, now_ts=202.0, owner_checker=lambda: False,
            person_detector=lambda _roi: (40, 10, 50, 60), speak_fn=spoken.append,
        )
        self.assertIsNone(ev_exit)
        self.assertEqual(spoken, [])

    # ── 5. Mode Matrix & Failure Resilience ───────────────────────────────────

    def test_armed_unknown_visitor_triggers_alert_even_if_vision_model_fails(self):
        """If Ollama/Qwen2.5-VL is offline, armed mode MUST still save snapshot and raise security alert."""
        RoomSentinel.set_mode("armed")
        f_bg = _make_frame()
        f_outside = _make_frame(box=(120, 50, 80, 60))
        f_inside = _make_frame(box=(120, 160, 80, 80))

        spoken = []
        RoomSentinel.process_frame(f_bg, now_ts=300.0)
        with patch.object(
            RoomSentinel, "_describe_visitor_frame", side_effect=TimeoutError("Ollama offline")
        ), patch.object(
            RoomSentinel, "_save_alert_snapshot", return_value="alerts/cam2_305.jpg"
        ) as mock_snap:
            RoomSentinel.process_frame(
                f_outside, now_ts=304.0, owner_checker=lambda: False,
                person_detector=lambda _roi: (40, 10, 50, 60), speak_fn=spoken.append,
            )
            ev = RoomSentinel.process_frame(
                f_inside, now_ts=305.0, owner_checker=lambda: False,
                person_detector=lambda _roi: (40, 120, 50, 80), speak_fn=spoken.append,
            )

        self.assertIsNotNone(ev)
        self.assertEqual(ev["action"], "security_alert")
        self.assertEqual(ev.get("snapshot"), "alerts/cam2_305.jpg")
        mock_snap.assert_called_once()
        self.assertEqual(len(spoken), 1)

    def test_bluetooth_checker_exception_fails_safe_without_crashing(self):
        """If Bluetooth adapter throws an error, process_frame degrades safely instead of crashing loop."""
        RoomSentinel.set_mode("armed")
        f_bg = _make_frame()
        f_outside = _make_frame(box=(120, 50, 80, 60))
        f_inside = _make_frame(box=(120, 160, 80, 80))

        def _broken_bt():
            raise RuntimeError("Bluetooth adapter busy")

        RoomSentinel.process_frame(f_bg, now_ts=400.0)
        with patch.object(RoomSentinel, "_describe_visitor_frame", return_value="Unknown visitor."), \
             patch.object(RoomSentinel, "_save_alert_snapshot", return_value="alert.jpg"):
            RoomSentinel.process_frame(
                f_outside, now_ts=401.0, owner_checker=_broken_bt,
                person_detector=lambda _roi: (40, 10, 50, 60), speak_fn=lambda _: None,
            )
            ev = RoomSentinel.process_frame(
                f_inside, now_ts=402.0, owner_checker=_broken_bt,
                person_detector=lambda _roi: (40, 120, 50, 80), speak_fn=lambda _: None,
            )
        self.assertIsNotNone(ev)
        self.assertEqual(ev["action"], "security_alert")

    def test_disarmed_mode_never_speaks_or_alerts(self):
        """Disarmed/privacy mode suppresses both welcome speech and security alerts."""
        RoomSentinel.set_mode("disarmed")
        f_bg = _make_frame()
        f_outside = _make_frame(box=(120, 50, 80, 60))
        f_inside = _make_frame(box=(120, 160, 80, 80))
        spoken = []

        RoomSentinel.process_frame(f_bg, now_ts=500.0)
        RoomSentinel.process_frame(
            f_outside, now_ts=501.0, owner_checker=lambda: False,
            person_detector=lambda _roi: (40, 10, 50, 60), speak_fn=spoken.append,
        )
        ev = RoomSentinel.process_frame(
            f_inside, now_ts=502.0, owner_checker=lambda: False,
            person_detector=lambda _roi: (40, 120, 50, 80), speak_fn=spoken.append,
        )
        self.assertIsNone(ev)
        self.assertEqual(spoken, [])

    def test_security_alert_not_suppressed_by_prior_welcome_cooldown(self):
        """Per-action cooldown allows an armed security_alert immediately after a welcome event."""
        f_bg = _make_frame()
        f_outside = _make_frame(box=(120, 50, 80, 60))
        f_inside = _make_frame(box=(120, 160, 80, 80))

        RoomSentinel.process_frame(f_bg, now_ts=600.0)
        with patch.object(RoomSentinel, "_generate_welcome_text", return_value="Welcome!"):
            RoomSentinel.process_frame(
                f_outside, now_ts=601.0, owner_checker=lambda: True,
                person_detector=lambda _roi: (40, 10, 50, 60), speak_fn=lambda _: None,
            )
            ev1 = RoomSentinel.process_frame(
                f_inside, now_ts=602.0, owner_checker=lambda: True,
                person_detector=lambda _roi: (40, 120, 50, 80), speak_fn=lambda _: None,
            )
        self.assertEqual(ev1["action"], "welcome")

        RoomSentinel.set_mode("armed")
        with patch.object(RoomSentinel, "_describe_visitor_frame", return_value="Intruder"), \
             patch.object(RoomSentinel, "_save_alert_snapshot", return_value="a.jpg"):
            RoomSentinel.process_frame(
                f_outside, now_ts=605.0, owner_checker=lambda: False,
                person_detector=lambda _roi: (40, 10, 50, 60), speak_fn=lambda _: None,
            )
            ev2 = RoomSentinel.process_frame(
                f_inside, now_ts=606.0, owner_checker=lambda: False,
                person_detector=lambda _roi: (40, 120, 50, 80), speak_fn=lambda _: None,
            )
        self.assertIsNotNone(ev2)
        self.assertEqual(ev2["action"], "security_alert")

    def test_candidate_rtsp_urls_and_remote_failover_selection(self):
        """LAN host is ordered first, remote DDNS/VPN second, and failover picks first TCP-reachable endpoint."""
        urls = build_candidate_rtsp_urls(
            config={
                "rtsp_host": "192.168.31.64",
                "rtsp_port": 554,
                "remote_rtsp_host": "home.myddns.org",
                "remote_rtsp_port": 1554,
                "username": "admin",
                "password": "B@1",
                "channel": 2,
                "sub_stream_subtype": 1,
            }
        )
        self.assertEqual(len(urls), 2)
        self.assertIn("@192.168.31.64:554/", urls[0])
        self.assertIn("@home.myddns.org:1554/", urls[1])
        with patch(
            "paigen.senses.room_sentinel._probe_rtsp_tcp",
            side_effect=lambda u, timeout_sec=1.2: "home.myddns.org" in u,
        ):
            picked = _select_reachable_rtsp_url(urls)
        self.assertIn("home.myddns.org:1554", picked)

    def test_configure_remote_persists_without_leaking_password(self):
        """RoomSentinel.configure_remote updates remote fallback host safely without returning secrets."""
        import json
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cctv_config.json"
            cfg_path.write_text(json.dumps({"rtsp_host": "192.168.31.64", "password": "SuperSecretPassword"}), encoding="utf-8")
            res = RoomSentinel.configure_remote(remote_host="100.88.12.5", remote_port=554, config_path=cfg_path)
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["remote_rtsp_host"], "100.88.12.5")
            self.assertNotIn("SuperSecretPassword", json.dumps(res))
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["remote_rtsp_host"], "100.88.12.5")
            self.assertEqual(saved["password"], "SuperSecretPassword")


if __name__ == "__main__":
    unittest.main()

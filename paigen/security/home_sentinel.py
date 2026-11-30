"""
PaiGen AI: Autonomous Home Security Sentinel (J.A.R.V.I.S. Home Sentry)
Architect: Arjun Singh

Turns the Home Laptop into an intelligent, autonomous physical security node:
1. Bluetooth Geofencing:
   - Auto-Disarmed when Arjun's phone (vivo V29) or CH headset is present.
   - Auto-Armed when Arjun departs (Bluetooth link severed for > grace period).
2. Optical Perimeter Vision (OpenCV):
   - Ultra-low-CPU background frame differencing.
   - Triggers on human-sized motion contours (> threshold area).
   - Captures & timestamps high-resolution forensic intruder snapshots.
3. Multi-Tier Deterrence Protocols:
   - Tier 1: Spoken voice deterrence via VoiceEngine (bilingual English + Hindi).
   - Tier 2: Audible warble alarm siren.
   - Tier 3: Workstation lockdown via Win32 LockWorkStation().
4. Remote Cloud & Mobile Telemetry:
   - Event callbacks for WebSocket alerts to mobile phone.
   - REST API status & snapshot retrieval.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Any, Tuple

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = REPO_ROOT / "data" / "security_snapshots"
CONFIG_PATH = REPO_ROOT / "data" / "node_config.json"

logger = logging.getLogger("PaiGen.Security.HomeSentinel")

# Optional imports
try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

try:
    import numpy as np
    NUMPY_OK = True
except ImportError:
    NUMPY_OK = False

try:
    import pygame
    PYGAME_OK = True
except ImportError:
    PYGAME_OK = False

from paigen.senses.bluetooth_sentry import BluetoothScanner
from paigen.senses.voice_engine import VoiceEngine


class SentinelState(Enum):
    DISARMED = "DISARMED"          # Owner present; sentry idle/welcoming
    ARMING = "ARMING"              # Grace countdown before full arm
    ARMED = "ARMED"                # Active silent surveillance
    BREACH_ALERT = "BREACH_ALERT"  # Intrusion detected; deterrence active


@dataclass
class SecurityEvent:
    timestamp: str
    event_type: str               # "MOTION_BREACH", "ACOUSTIC_BREACH", "ARMED", "DISARMED"
    details: str
    snapshot_path: Optional[str] = None
    confidence: float = 1.0


class HomeSentinel:
    """Autonomous physical security coordinator for PaiGen Home Sentinel node."""

    _instance: Optional["HomeSentinel"] = None
    _lock = threading.Lock()

    def __init__(self, config_path: Path = CONFIG_PATH):
        self.config_path = config_path
        self.config = self._load_config()

        self.state = SentinelState.DISARMED
        self.is_running = False
        self._thread: Optional[threading.Thread] = None

        # Senses
        self.scanner = BluetoothScanner()
        self.voice = VoiceEngine.get_instance()

        # Motion & Camera configuration
        sec_cfg = self.config.get("home_security", {})
        self.camera_index = int(sec_cfg.get("camera_index", 0))
        self.min_contour_area = int(sec_cfg.get("motion_min_area_pixels", 2500))
        self.auto_arm_enabled = bool(sec_cfg.get("auto_arm_on_bluetooth_departure", True))
        self.departure_grace_seconds = float(sec_cfg.get("departure_grace_seconds", 30))
        self.deterrence_voice = bool(sec_cfg.get("deterrence_voice_warning", True))
        self.deterrence_siren = bool(sec_cfg.get("deterrence_siren_enabled", True))
        self.lockdown_on_breach = bool(sec_cfg.get("lockdown_workstation_on_breach", True))
        self.max_snapshots = int(sec_cfg.get("max_stored_snapshots", 100))

        # Target MAC addresses for owner proximity
        bt_cfg = self.config.get("bluetooth_sentry", {})
        self.owner_macs: List[str] = []
        primary = bt_cfg.get("primary_proximity_device", {}).get("mac")
        if primary:
            self.owner_macs.append(primary.lower().replace(":", "").replace("-", ""))
        for dev in bt_cfg.get("paired_devices", []):
            m = dev.get("mac")
            if m:
                self.owner_macs.append(m.lower().replace(":", "").replace("-", ""))

        # State tracking
        self._last_owner_seen_ts = time.time()
        self._last_breach_ts = 0.0
        self._breach_cooldown_seconds = 10.0
        self._event_history: List[SecurityEvent] = []
        self._event_callbacks: List[Callable[[SecurityEvent], None]] = []

        # Background reference frame for OpenCV differencing
        self._bg_frame = None

        # Ensure snapshot storage exists
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_instance(cls) -> "HomeSentinel":
        with cls._lock:
            if cls._instance is None:
                cls._instance = HomeSentinel()
            return cls._instance

    def _load_config(self) -> dict:
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load config: {e}")
        return {}

    def register_callback(self, cb: Callable[[SecurityEvent], None]):
        """Registers a listener for real-time security events (e.g., mobile WebSocket broadcast)."""
        self._event_callbacks.append(cb)

    def _emit_event(self, event: SecurityEvent):
        self._event_history.append(event)
        if len(self._event_history) > 200:
            self._event_history.pop(0)
        logger.warning(f"SECURITY EVENT [{event.event_type}]: {event.details}")
        for cb in self._event_callbacks:
            try:
                cb(event)
            except Exception as e:
                logger.debug(f"Event callback exception: {e}")

    # ------------------------------------------------------------------ #
    #  Arming & Disarming API                                            #
    # ------------------------------------------------------------------ #

    def arm(self, reason: str = "Manual user command"):
        """Transitions sentinel to ARMED state."""
        self._bg_frame = None  # Reset background model to adapt to current scene
        self.state = SentinelState.ARMED
        ev = SecurityEvent(
            timestamp=datetime.now().isoformat(),
            event_type="ARMED",
            details=f"PaiGen Home Sentinel ARMED. ({reason})",
        )
        self._emit_event(ev)
        if self.deterrence_voice:
            try:
                self.voice.speak("Security sentinel armed. Optical motion perimeter active.")
            except Exception:
                pass

    def disarm(self, reason: str = "Owner authenticated / proximity detected"):
        """Transitions sentinel to DISARMED state."""
        self.state = SentinelState.DISARMED
        ev = SecurityEvent(
            timestamp=datetime.now().isoformat(),
            event_type="DISARMED",
            details=f"PaiGen Home Sentinel DISARMED. ({reason})",
        )
        self._emit_event(ev)
        if self.deterrence_voice:
            try:
                self.voice.speak("Sentinel disarmed. Welcome back, Arjun.")
            except Exception:
                pass

    def get_status(self) -> Dict[str, Any]:
        """Provides full operational telemetry for REST and mobile status checks."""
        snapshots = self.list_snapshots(limit=5)
        return {
            "state": self.state.value,
            "is_running": self.is_running,
            "auto_arm_enabled": self.auto_arm_enabled,
            "camera_available": CV2_OK,
            "total_snapshots": len(list(SNAPSHOT_DIR.glob("*.jpg"))),
            "recent_snapshots": snapshots,
            "recent_events": [
                {
                    "timestamp": ev.timestamp,
                    "event_type": ev.event_type,
                    "details": ev.details,
                    "snapshot": ev.snapshot_path,
                }
                for ev in self._event_history[-10:]
            ],
            "last_owner_seen_seconds_ago": int(time.time() - self._last_owner_seen_ts),
        }

    # ------------------------------------------------------------------ #
    #  Camera & Motion Perception Engine                                 #
    # ------------------------------------------------------------------ #

    def capture_snapshot(self, prefix: str = "snapshot") -> Optional[str]:
        """Captures a single forensic JPEG frame from the webcam and saves it to disk."""
        if not CV2_OK:
            return None
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            return None
        try:
            ret, frame = cap.read()
            if not ret or frame is None:
                return None
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{prefix}_{ts}.jpg"
            dest_path = SNAPSHOT_DIR / filename
            cv2.imwrite(str(dest_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            self._cleanup_old_snapshots()
            return str(dest_path)
        finally:
            cap.release()

    def _cleanup_old_snapshots(self):
        """Keeps snapshot directory under the configured max limit."""
        try:
            files = sorted(SNAPSHOT_DIR.glob("*.jpg"), key=os.path.getmtime)
            while len(files) > self.max_snapshots:
                oldest = files.pop(0)
                oldest.unlink(missing_ok=True)
        except Exception as e:
            logger.debug(f"Snapshot cleanup error: {e}")

    def list_snapshots(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Lists latest security snapshots sorted by date."""
        try:
            files = sorted(SNAPSHOT_DIR.glob("*.jpg"), key=os.path.getmtime, reverse=True)
            result = []
            for f in files[:limit]:
                result.append({
                    "filename": f.name,
                    "path": str(f),
                    "size_bytes": f.stat().st_size,
                    "timestamp": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                })
            return result
        except Exception:
            return []

    def _check_motion_in_frame(self, frame) -> Tuple[bool, float, Optional[Any]]:
        """
        Lightweight frame differencing against running background:
        - Downscales for microsecond calculation.
        - Returns (motion_detected, motion_area, processed_frame).
        """
        if frame is None or not CV2_OK:
            return False, 0.0, None

        # Downscale to 480x270 for negligible CPU footprint
        small = cv2.resize(frame, (480, 270))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self._bg_frame is None:
            self._bg_frame = gray.astype("float")
            return False, 0.0, None

        # Accumulate weighted background (adapts to gradual lighting shifts)
        cv2.accumulateWeighted(gray, self._bg_frame, 0.05)
        frame_delta = cv2.absdiff(gray, cv2.convertScaleAbs(self._bg_frame))
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total_motion_area = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area > 100:
                total_motion_area += area

        motion_detected = total_motion_area >= self.min_contour_area
        return motion_detected, total_motion_area, small

    # ------------------------------------------------------------------ #
    #  Active Deterrence Protocols                                        #
    # ------------------------------------------------------------------ #

    def execute_deterrence_protocol(self, snapshot_path: Optional[str] = None):
        """Executes active deterrent sequence when an intruder is confirmed."""
        now = time.time()
        if now - self._last_breach_ts < self._breach_cooldown_seconds:
            return
        self._last_breach_ts = now
        self.state = SentinelState.BREACH_ALERT

        ev = SecurityEvent(
            timestamp=datetime.now().isoformat(),
            event_type="MOTION_BREACH",
            details="Perimeter motion detected while armed! Intrusion deterrence initiated.",
            snapshot_path=snapshot_path,
        )
        self._emit_event(ev)

        # 1. Lock Workstation to protect laptop screen & session
        if self.lockdown_on_breach:
            try:
                import ctypes
                ctypes.windll.user32.LockWorkStation()
                logger.info("Workstation locked securely via LockWorkStation().")
            except Exception as e:
                logger.debug(f"LockWorkStation error: {e}")

        # 2. Audible deterrence (background thread so detection continues)
        def _deterrence_audio():
            # Voice Warning (Bilingual)
            if self.deterrence_voice:
                try:
                    warning_en = (
                        "Security Alert. Unauthorized presence detected at Arjun's workstation. "
                        "Security snapshot has been recorded and transmitted to the owner. Identify yourself."
                    )
                    self.voice.speak(warning_en)
                    
                    warning_hi = "सुरक्षा चेतावनी। अनधिकृत हलचल का पता चला है। आपकी फ़ोटो अर्जुन के फ़ोन पर भेज दी गई है।"
                    self.voice.speak(warning_hi)
                except Exception as e:
                    logger.debug(f"Voice warning error: {e}")

            # Warble Siren Tone
            if self.deterrence_siren:
                self.sound_siren(duration_seconds=4)

        threading.Thread(target=_deterrence_audio, daemon=True).start()

    def sound_siren(self, duration_seconds: int = 4):
        """Generates an aggressive alternating alarm tone."""
        try:
            import winsound
            end_t = time.time() + duration_seconds
            while time.time() < end_t:
                winsound.Beep(1200, 180)
                winsound.Beep(850, 180)
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    #  Main Sentinel Loop (Bluetooth Geofencing + Optical Watch)         #
    # ------------------------------------------------------------------ #

    def _sentinel_cycle(self, cap):
        """Executes one scan & vision cycle."""
        # 1. Bluetooth Presence Verification
        owner_present = False
        try:
            devs = self.scanner.query_connected_devices()
            for mac in self.owner_macs:
                st = devs.get(mac)
                if st and st.get("connected"):
                    owner_present = True
                    break
        except Exception:
            pass

        now = time.time()
        if owner_present:
            self._last_owner_seen_ts = now
            if self.state in (SentinelState.ARMED, SentinelState.ARMING, SentinelState.BREACH_ALERT):
                self.disarm(reason="Owner Bluetooth device detected in proximity")
        else:
            # Auto-arm logic if owner has departed
            if self.auto_arm_enabled and self.state == SentinelState.DISARMED:
                elapsed = now - self._last_owner_seen_ts
                if elapsed > self.departure_grace_seconds:
                    self.arm(reason=f"Owner departed (no Bluetooth device seen for {int(elapsed)}s)")

        # 2. Optical Perimeter Check (only active when ARMED)
        if self.state == SentinelState.ARMED and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                motion, area, _ = self._check_motion_in_frame(frame)
                if motion:
                    logger.warning(f"Motion contour breach: area={area}px (threshold={self.min_contour_area})")
                    # Capture full-res forensic snapshot
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = SNAPSHOT_DIR / f"intruder_{ts}.jpg"
                    cv2.imwrite(str(snap_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    self.execute_deterrence_protocol(snapshot_path=str(snap_path))

    def run_sentinel_loop(self, poll_interval: float = 1.0):
        """Main loop executed in background daemon thread or standalone script."""
        self.is_running = True
        logger.info(f"PaiGen Home Sentinel active. Camera Index: {self.camera_index}")

        cap = cv2.VideoCapture(self.camera_index) if CV2_OK else None
        try:
            while self.is_running:
                self._sentinel_cycle(cap)
                time.sleep(poll_interval)
        finally:
            if cap and cap.isOpened():
                cap.release()
            self.is_running = False
            logger.info("Home Sentinel stopped.")

    def start_background(self, poll_interval: float = 1.0):
        """Starts the sentinel in a background daemon thread."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self.run_sentinel_loop,
                args=(poll_interval,),
                name="HomeSentinelThread",
                daemon=True,
            )
            self._thread.start()

    def stop(self):
        """Stops the running sentinel thread."""
        self.is_running = False
        if self._thread:
            self._thread.join(timeout=3.0)


def main():
    print("=" * 65)
    print("      PaiGen AI: Autonomous Home Security Sentinel")
    print("      Architect: Arjun Singh")
    print("=" * 65)
    sentinel = HomeSentinel.get_instance()
    print("\nInitial State:", sentinel.state.value)
    print("Auto-Arm on Bluetooth Departure:", sentinel.auto_arm_enabled)
    print("Target Owner Devices:", sentinel.owner_macs)
    print("\nStarting live sentinel loop... Press Ctrl+C to terminate.")
    try:
        sentinel.run_sentinel_loop()
    except KeyboardInterrupt:
        print("\nTerminating sentinel gracefully...")
        sentinel.stop()


if __name__ == "__main__":
    main()

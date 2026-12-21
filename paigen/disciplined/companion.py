"""
PaiGen AI v8.0: Continuous Opt-In Windows Companion Service
Architect: Arjun Singh

Design invariants (enforced in code, never just documented):
1. Camera and microphone start OFF by default on every boot.
2. No random sensing and NO autonomous mouse movement are permitted.
3. Clear live indicators expose exact mic/camera/recording/processing states.
4. Immediate kill switch cuts mic, camera, wake detection, recording, and
   processing instantaneously and blocks re-enable until explicitly reset.
5. On-device wake-word listening runs locally ONLY when BOTH mic_enabled and
   wake_enabled are True and kill_switch_engaged is False.
6. Windows login startup registration is strictly opt-in and easily removable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass
class WakeEvent:
    wake_word: str
    transcript: str
    backend: str
    confidence: float
    detected_at: str = field(default_factory=_utc_now)


class OnDeviceWakeDetector:
    """
    Strictly local wake-word detector. Zero cloud audio upload.

    Supports:
    - Exact/fuzzy local transcript match (fast deterministic path & tests).
    - Optional local `vosk` streaming recognizer when a model directory exists.
    Never starts automatically; caller must explicitly enable mic + wake.
    """

    def __init__(self, wake_word: str = "hey paigen", vosk_model_dir: Optional[Path] = None):
        self.wake_word = re.sub(r"\s+", " ", (wake_word or "hey paigen").strip().lower())
        self.vosk_model_dir = Path(vosk_model_dir) if vosk_model_dir else None
        self._recognizer = None
        self._backend = "local_transcript"

    @property
    def backend(self) -> str:
        return self._backend

    def load_local_vosk_if_available(self) -> bool:
        """Attempts to load an already-downloaded on-device Vosk model (no network)."""
        if not self.vosk_model_dir or not self.vosk_model_dir.is_dir():
            return False
        try:
            import vosk  # type: ignore

            model = vosk.Model(str(self.vosk_model_dir))
            self._recognizer = vosk.KaldiRecognizer(model, 16000)
            self._backend = "vosk_local"
            return True
        except Exception:
            self._recognizer = None
            self._backend = "local_transcript"
            return False

    def match_transcript(self, text: str) -> Optional[WakeEvent]:
        """Checks a locally produced transcript snippet for the wake phrase."""
        norm = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        if not norm or not self.wake_word:
            return None

        aliases = {
            self.wake_word,
            self.wake_word.replace("paigen", "pie gen"),
            self.wake_word.replace("paigen", "pai gen"),
            self.wake_word.replace("paigen", "by gen"),
        }
        for phrase in aliases:
            if re.search(rf"(?:^|\s){re.escape(phrase)}(?:\s|$)", norm):
                return WakeEvent(
                    wake_word=self.wake_word,
                    transcript=norm,
                    backend=self._backend,
                    confidence=0.95 if phrase == self.wake_word else 0.85,
                )
        return None

    def process_pcm_frame(self, pcm16_mono_16k: bytes) -> Optional[WakeEvent]:
        """Processes raw 16kHz mono PCM locally via Vosk when loaded."""
        if not self._recognizer or not pcm16_mono_16k:
            return None
        try:
            if self._recognizer.AcceptWaveform(pcm16_mono_16k):
                res = json.loads(self._recognizer.Result() or "{}")
                return self.match_transcript(res.get("text", ""))
            part = json.loads(self._recognizer.PartialResult() or "{}")
            return self.match_transcript(part.get("partial", ""))
        except Exception:
            return None


class CompanionService:
    """
    Small, privacy-first Windows companion state & hardware-gate controller.

    Guarantees:
    - Camera and microphone start OFF.
    - `random_sensing_allowed` and `auto_mouse_movement_allowed` are locked False.
    - Kill switch immediately halts every sensing/processing path.
    - Clear indicator snapshot for tray/HUD/web/mobile UI.
    """

    STARTUP_SCRIPT_NAME = "PaiGenCompanion.bat"

    def __init__(
        self,
        state_path: Optional[Path] = None,
        wake_word: str = "hey paigen",
        on_wake: Optional[Callable[[WakeEvent], None]] = None,
        on_kill_switch: Optional[Callable[[str], None]] = None,
    ):
        root = Path(__file__).resolve().parents[2]
        self.state_path = Path(state_path) if state_path else root / "data" / "companion_state.json"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._on_wake = on_wake
        self._on_kill_switch = on_kill_switch
        self.wake_detector = OnDeviceWakeDetector(wake_word=wake_word)

        # Hard defaults: camera & mic visibly OFF until explicitly enabled.
        self._mic_enabled: bool = False
        self._camera_enabled: bool = False
        self._wake_enabled: bool = False
        self._recording_active: bool = False
        self._processing_active: bool = False
        self._kill_switch_engaged: bool = False
        self._last_kill_reason: str = ""
        self._last_kill_ts: Optional[str] = None
        self._last_wake_ts: Optional[str] = None
        self._last_user_activity_ts: float = time.time()
        self._away_threshold_sec: float = 300.0
        self._event_log: List[Dict[str, Any]] = []

        self._load_safe_preferences()

    # ── Hard Non-Negotiable Privacy Invariants ────────────────────────────────
    @property
    def random_sensing_allowed(self) -> bool:
        return False

    @property
    def auto_mouse_movement_allowed(self) -> bool:
        return False

    def _load_safe_preferences(self) -> None:
        """Loads non-sensor preferences ONLY (never auto-enables camera/mic on boot)."""
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            ww = str(data.get("wake_word", "")).strip().lower()
            if ww:
                self.wake_detector.wake_word = ww
            if "away_threshold_sec" in data:
                self._away_threshold_sec = max(30.0, float(data["away_threshold_sec"]))
        except Exception:
            pass

    def _persist_safe_preferences(self) -> None:
        payload = {
            "wake_word": self.wake_detector.wake_word,
            "away_threshold_sec": self._away_threshold_sec,
            "camera_default_on_boot": False,
            "mic_default_on_boot": False,
            "random_sensing_allowed": False,
            "auto_mouse_movement_allowed": False,
            "updated_at": _utc_now(),
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _record_event(self, event: str, detail: str = "") -> None:
        self._event_log.append({"event": event, "detail": detail, "ts": _utc_now()})
        if len(self._event_log) > 100:
            self._event_log = self._event_log[-100:]

    # ── Explicit Sensor Controls ──────────────────────────────────────────────
    def set_microphone(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            if enabled and self._kill_switch_engaged:
                return {
                    "ok": False,
                    "error": "Kill switch is engaged. Reset the kill switch explicitly before enabling the microphone.",
                    "status": self.get_indicators(),
                }
            self._mic_enabled = bool(enabled)
            if not self._mic_enabled:
                self._wake_enabled = False
                self._recording_active = False
            self._record_event("mic_set", "ON" if self._mic_enabled else "OFF")
            return {"ok": True, "status": self.get_indicators()}

    def set_camera(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            if enabled and self._kill_switch_engaged:
                return {
                    "ok": False,
                    "error": "Kill switch is engaged. Reset the kill switch explicitly before enabling the camera.",
                    "status": self.get_indicators(),
                }
            self._camera_enabled = bool(enabled)
            self._record_event("camera_set", "ON" if self._camera_enabled else "OFF")
            return {"ok": True, "status": self.get_indicators()}

    def set_wake_listening(self, enabled: bool, wake_word: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if wake_word:
                self.wake_detector.wake_word = re.sub(r"\s+", " ", wake_word.strip().lower())
                self._persist_safe_preferences()
            if enabled:
                if self._kill_switch_engaged:
                    return {
                        "ok": False,
                        "error": "Kill switch is engaged. Reset it first.",
                        "status": self.get_indicators(),
                    }
                if not self._mic_enabled:
                    return {
                        "ok": False,
                        "error": "Microphone is OFF. Enable microphone explicitly before arming wake word.",
                        "status": self.get_indicators(),
                    }
            self._wake_enabled = bool(enabled)
            self._record_event("wake_set", f"{'ARMED' if enabled else 'OFF'} ({self.wake_detector.wake_word})")
            return {"ok": True, "status": self.get_indicators()}

    def set_processing(self, active: bool, recording: bool = False) -> Dict[str, Any]:
        with self._lock:
            if (active or recording) and self._kill_switch_engaged:
                return {
                    "ok": False,
                    "error": "Kill switch is engaged.",
                    "status": self.get_indicators(),
                }
            if recording and not self._mic_enabled:
                return {
                    "ok": False,
                    "error": "Cannot mark recording active while microphone is OFF.",
                    "status": self.get_indicators(),
                }
            self._processing_active = bool(active)
            self._recording_active = bool(recording) if self._mic_enabled else False
            return {"ok": True, "status": self.get_indicators()}

    def engage_kill_switch(self, reason: str = "manual_user_switch") -> Dict[str, Any]:
        """Immediate hardware/software privacy cutoff."""
        with self._lock:
            self._kill_switch_engaged = True
            self._mic_enabled = False
            self._camera_enabled = False
            self._wake_enabled = False
            self._recording_active = False
            self._processing_active = False
            self._last_kill_reason = str(reason or "manual_user_switch")
            self._last_kill_ts = _utc_now()
            self._record_event("kill_switch_engaged", self._last_kill_reason)
            cb = self._on_kill_switch
            status = self.get_indicators()
        if cb:
            try:
                cb(self._last_kill_reason)
            except Exception:
                pass
        return {"ok": True, "status": status}

    def reset_kill_switch(self) -> Dict[str, Any]:
        """Disengages kill switch WITHOUT turning camera or mic back on automatically."""
        with self._lock:
            self._kill_switch_engaged = False
            self._mic_enabled = False
            self._camera_enabled = False
            self._wake_enabled = False
            self._recording_active = False
            self._processing_active = False
            self._record_event("kill_switch_reset", "sensors_remain_off")
            return {"ok": True, "status": self.get_indicators()}

    def feed_local_transcript(self, text: str) -> Optional[WakeEvent]:
        """Evaluates a local transcript against the on-device wake detector if armed."""
        with self._lock:
            if self._kill_switch_engaged or not self._mic_enabled or not self._wake_enabled:
                return None
            ev = self.wake_detector.match_transcript(text)
            if ev is not None:
                self._last_wake_ts = ev.detected_at
                self._processing_active = True
                self._record_event("wake_detected", ev.wake_word)
                cb = self._on_wake
            else:
                return None
        if cb:
            try:
                cb(ev)
            except Exception:
                pass
        return ev

    def assert_no_random_sensing_or_mouse(self, requested_action: str) -> Dict[str, Any]:
        """Blocks autonomous mouse drift or unrequested background capture."""
        low = (requested_action or "").lower()
        forbidden = ("random_sense", "auto_hover_mouse", "background_webcam", "silent_mic", "mouse_drift")
        if any(tok in low for tok in forbidden):
            return {
                "allowed": False,
                "reason": "Blocked by CompanionService policy: random sensing and autonomous mouse movement are disabled.",
            }
        return {"allowed": True, "reason": "Explicit user-controlled action."}

    # ── Explicit Indicators ───────────────────────────────────────────────────
    def get_indicators(self) -> Dict[str, Any]:
        with self._lock:
            if self._kill_switch_engaged:
                mic_state = "KILLED"
                cam_state = "KILLED"
                badge = "KILL SWITCH ACTIVE · ALL SENSORS OFF"
            else:
                if not self._mic_enabled:
                    mic_state = "OFF"
                elif self._recording_active:
                    mic_state = "RECORDING"
                elif self._processing_active:
                    mic_state = "PROCESSING"
                elif self._wake_enabled:
                    mic_state = "WAKE_ARMED"
                else:
                    mic_state = "ON_IDLE"

                cam_state = "ACTIVE" if self._camera_enabled else "OFF"
                parts = [f"MIC:{mic_state}", f"CAM:{cam_state}"]
                if self._processing_active:
                    parts.append("PROCESSING")
                badge = " · ".join(parts)

            return {
                "status_badge": badge,
                "kill_switch_engaged": self._kill_switch_engaged,
                "last_kill_reason": self._last_kill_reason,
                "last_kill_ts": self._last_kill_ts,
                "mic_enabled": self._mic_enabled,
                "mic_state": mic_state,
                "camera_enabled": self._camera_enabled,
                "camera_state": cam_state,
                "wake_enabled": self._wake_enabled,
                "wake_word": self.wake_detector.wake_word,
                "wake_backend": self.wake_detector.backend,
                "recording_active": self._recording_active,
                "processing_active": self._processing_active,
                "random_sensing_allowed": False,
                "auto_mouse_movement_allowed": False,
                "last_wake_ts": self._last_wake_ts,
                "recent_events": list(self._event_log[-10:]),
            }

    # ── Windows Login Startup Helper (Strictly Opt-In) ────────────────────────
    @classmethod
    def get_startup_dir(cls) -> Path:
        appdata = os.getenv("APPDATA", "")
        if appdata:
            return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        return Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"

    @classmethod
    def get_startup_command(cls, repo_root: Optional[Path] = None, port: int = 8765) -> str:
        root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        py_exe = sys.executable or "python"
        entry = root / "paigen_companion.py"
        return f'"{py_exe}" "{entry}" --port {int(port)} --sensors-off'

    @classmethod
    def startup_script_content(cls, repo_root: Optional[Path] = None, port: int = 8765) -> str:
        root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        cmd = cls.get_startup_command(repo_root=root, port=port)
        return (
            "@echo off\n"
            "REM PaiGen AI Opt-In Login Companion (cam & mic start OFF; zero mouse drift)\n"
            f'cd /d "{root}"\n'
            f"start \"PaiGen Companion\" /min {cmd}\n"
        )

    @classmethod
    def configure_windows_startup(
        cls,
        enable: bool,
        repo_root: Optional[Path] = None,
        startup_dir: Optional[Path] = None,
        port: int = 8765,
    ) -> Dict[str, Any]:
        """Explicitly installs or removes the Windows Startup launcher script."""
        target_dir = Path(startup_dir) if startup_dir else cls.get_startup_dir()
        script_path = target_dir / cls.STARTUP_SCRIPT_NAME
        if enable:
            target_dir.mkdir(parents=True, exist_ok=True)
            script_path.write_text(cls.startup_script_content(repo_root=repo_root, port=port), encoding="utf-8")
            return {"ok": True, "installed": True, "script_path": str(script_path)}
        if script_path.exists():
            script_path.unlink()
            return {"ok": True, "installed": False, "removed": str(script_path)}
        return {"ok": True, "installed": False, "removed": None}

    @classmethod
    def is_windows_startup_installed(cls, startup_dir: Optional[Path] = None) -> bool:
        target_dir = Path(startup_dir) if startup_dir else cls.get_startup_dir()
        return (target_dir / cls.STARTUP_SCRIPT_NAME).exists()

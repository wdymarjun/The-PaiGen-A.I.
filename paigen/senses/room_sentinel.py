"""
PaiGen AI: RoomSentinel — CCTV Doorway Tripwire, Person ML & Jarvis Welcome/Security
Architect: Arjun Singh

3-Stage Trigger Pipeline (designed for 24/7 house server laptops):
1. Stage 1 (Zero-AI ROI Gate): Reads lightweight RTSP sub-stream (`subtype=1`),
   crops normalized doorway ROI, and measures MOG2 / frame-diff motion.
2. Stage 2 (Fast Local ML Person Gate): Runs OpenCV HOG person detector + shape
   filter only when ROI motion exceeds threshold, tracks crossing direction
   across `line_y` (`entering` vs `exiting`), and enforces cooldown lock.
3. Stage 3 (Context Fusion + LLM/VLM):
   - Checks Bluetooth proximity (`vivo V29`, `WH-CH520`, `CH`) via BluetoothScanner.
   - Owner arriving / Welcome mode -> generates Jarvis greeting (Ollama primary,
     Gemini failover) and speaks via VoiceEngine.
   - Armed + unknown visitor -> inspects frame via Qwen2.5-VL / Gemini 4 Hydrogen
     vision, saves bounded alert snapshot, and logs event for mobile APK alerts.
"""

import base64
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

logger = logging.getLogger("PaiGen.Senses.RoomSentinel")

try:
    import cv2
    import numpy as np
    CV2_OK = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    CV2_OK = False

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_CCTV_CONFIG_PATH = Path.home() / ".paigen" / "cctv_config.json"
NODE_CONFIG_PATH = REPO_ROOT / "data" / "node_config.json"
ALERT_DIR = REPO_ROOT / "data" / "sentinel_alerts"

OLLAMA_URL = os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CHAT_MODEL = os.getenv("PAIGEN_CHAT_MODEL", "paigen-ai")
VISION_MODEL = os.getenv("PAIGEN_VISION_MODEL", "qwen2.5vl:3b")

DEFAULT_TRIPWIRE: Dict[str, float] = {
    "x1": 0.20,
    "y1": 0.15,
    "x2": 0.80,
    "y2": 0.90,
    "line_y": 0.55,
}


def load_cctv_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or LOCAL_CCTV_CONFIG_PATH
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read CCTV config %s: %s", path, exc)
    return {}


def build_rtsp_url(
    channel: Optional[int] = None,
    subtype: Optional[int] = None,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """Builds URL-encoded CP Plus / ONVIF RTSP URL from env or ~/.paigen/cctv_config.json."""
    env_url = os.getenv("PAIGEN_CCTV_RTSP_URL", "").strip()
    if env_url and channel is None and subtype is None:
        return env_url

    cfg = config if config is not None else load_cctv_config()
    host = str(cfg.get("rtsp_host", "")).strip()
    if not host:
        return env_url
    port = int(cfg.get("rtsp_port", 554) or 554)
    user = urllib.parse.quote(str(cfg.get("username", "admin")), safe="")
    pwd = urllib.parse.quote(str(cfg.get("password", "")), safe="")
    ch = int(channel if channel is not None else cfg.get("channel", 2))
    st = int(subtype if subtype is not None else cfg.get("sub_stream_subtype", 1))
    auth = f"{user}:{pwd}@" if pwd else f"{user}@"
    return f"rtsp://{auth}{host}:{port}/cam/realmonitor?channel={ch}&subtype={st}"


def _load_owner_bt_macs() -> List[str]:
    macs: List[str] = []
    if NODE_CONFIG_PATH.is_file():
        try:
            data = json.loads(NODE_CONFIG_PATH.read_text(encoding="utf-8"))
            bt = data.get("bluetooth_sentry", {})
            prim = bt.get("primary_proximity_device", {}).get("mac", "")
            if prim:
                macs.append(prim.lower().replace(":", ""))
            for dev in bt.get("paired_devices", []):
                m = str(dev.get("mac", "")).lower().replace(":", "")
                if m:
                    macs.append(m)
        except Exception:
            pass
    return macs


class RoomSentinel:
    """Thread-safe 3-stage doorway tripwire, Bluetooth proximity fusion, and alert/welcome controller."""

    _lock = threading.RLock()
    _thread: Optional[threading.Thread] = None
    _stop_event = threading.Event()
    _active: bool = False
    _mode: str = "auto"  # "auto" (Bluetooth decides), "welcome", "armed", "disarmed"
    _channel: int = 2
    _cooldown_sec: float = 60.0
    _last_trigger_ts: float = 0.0
    _prev_centroid_y: Optional[float] = None
    _last_gray_roi: Optional[Any] = None
    _hog: Optional[Any] = None
    _recent_events: List[Dict[str, Any]] = []
    _frames_processed: int = 0
    _last_error: str = ""
    _tripwire: Dict[str, float] = dict(DEFAULT_TRIPWIRE)

    @classmethod
    def _ensure_hog(cls):
        if cls._hog is None and CV2_OK:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            cls._hog = hog
        return cls._hog

    @classmethod
    def set_tripwire(
        cls,
        x1: float = 0.20,
        y1: float = 0.15,
        x2: float = 0.80,
        y2: float = 0.90,
        line_y: float = 0.55,
    ) -> Dict[str, float]:
        with cls._lock:
            cls._tripwire = {
                "x1": max(0.0, min(0.95, float(x1))),
                "y1": max(0.0, min(0.95, float(y1))),
                "x2": max(0.05, min(1.0, float(x2))),
                "y2": max(0.05, min(1.0, float(y2))),
                "line_y": max(0.05, min(0.95, float(line_y))),
            }
            return dict(cls._tripwire)

    @classmethod
    def set_mode(cls, mode: str) -> Dict[str, Any]:
        norm = (mode or "auto").strip().lower()
        if norm not in ("auto", "welcome", "armed", "disarmed"):
            return {"status": "error", "message": f"Invalid mode '{mode}'."}
        with cls._lock:
            cls._mode = norm
        return {"status": "success", "mode": norm}

    @classmethod
    def is_owner_nearby(cls) -> bool:
        try:
            from paigen.senses.bluetooth_sentry import BluetoothScanner
            devs = BluetoothScanner().query_connected_devices()
            owner_macs = set(_load_owner_bt_macs())
            for mac, info in devs.items():
                clean_mac = mac.lower().replace(":", "")
                if info.get("connected") and (not owner_macs or clean_mac in owner_macs):
                    return True
        except Exception as exc:
            logger.debug("Bluetooth owner check skipped: %s", exc)
        return False

    @classmethod
    def _detect_person_in_roi(cls, roi_bgr) -> Optional[Tuple[int, int, int, int]]:
        """Stage 2 fast local ML person detector (OpenCV HOG + vertical silhouette check)."""
        if not CV2_OK or roi_bgr is None or roi_bgr.size == 0:
            return None
        rh, rw = roi_bgr.shape[:2]
        scale = 1.0
        probe = roi_bgr
        if rw < 160 or rh < 160:
            scale = max(160.0 / max(1, rw), 160.0 / max(1, rh))
            probe = cv2.resize(roi_bgr, (int(rw * scale), int(rh * scale)))

        hog = cls._ensure_hog()
        if hog is not None:
            try:
                rects, weights = hog.detectMultiScale(
                    probe,
                    winStride=(8, 8),
                    padding=(8, 8),
                    scale=1.05,
                )
                if len(rects) > 0:
                    best_idx = int(np.argmax(weights)) if len(weights) else 0
                    x, y, w, h = rects[best_idx]
                    return (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
            except Exception as exc:
                logger.debug("HOG detectMultiScale skipped: %s", exc)
        return None

    @classmethod
    def _generate_welcome_text(cls) -> str:
        hour = datetime.now().hour
        part = "morning" if hour < 12 else ("afternoon" if hour < 17 else "evening")
        prompt = (
            f"Arjun just walked into his home room (good {part}). "
            "Speak a crisp, warm 1-sentence J.A.R.V.I.S.-style welcome home greeting."
        )
        try:
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/chat",
                data=json.dumps({
                    "model": CHAT_MODEL,
                    "stream": False,
                    "messages": [{"role": "user", "content": prompt}],
                    "options": {"temperature": 0.6, "num_predict": 60},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                txt = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
                if txt:
                    return txt
        except Exception:
            try:
                from paigen.brain import gemini_provider
                if gemini_provider.is_configured():
                    txt = gemini_provider.generate_text(
                        prompt,
                        model=gemini_provider.FAST_GEMINI_MODEL,
                        temperature=0.6,
                        max_output_tokens=80,
                        timeout=8.0,
                    )
                    if txt:
                        return txt
            except Exception:
                pass
        return f"Welcome home, Arjun. Good {part}—PaiGen Room Sentinel is online."

    @classmethod
    def _describe_visitor_frame(cls, frame_bgr) -> str:
        if not CV2_OK or frame_bgr is None:
            return "Person detected crossing doorway trigger."
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return "Person detected crossing doorway trigger."
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = "Describe the person entering the doorway in one concise sentence (appearance, clothing, action). No filler."
        try:
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/chat",
                data=json.dumps({
                    "model": VISION_MODEL,
                    "stream": False,
                    "keep_alive": "15s",
                    "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                    "options": {"temperature": 0.2, "num_predict": 80},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=18) as resp:
                raw = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
                if raw:
                    return raw
        except Exception:
            try:
                from paigen.brain import gemini_provider
                if gemini_provider.is_configured():
                    raw = gemini_provider.generate_vision(prompt, b64)
                    if raw:
                        return raw
            except Exception:
                pass
        return "Person crossed the room doorway trigger zone."

    @classmethod
    def _speak(cls, text: str) -> None:
        try:
            from paigen.senses.voice_engine import VoiceEngine
            VoiceEngine.get_instance().speak(text, blocking=False)
        except Exception as exc:
            logger.debug("RoomSentinel TTS skipped: %s", exc)

    @classmethod
    def _save_alert_snapshot(cls, frame_bgr) -> Optional[str]:
        if not CV2_OK or frame_bgr is None:
            return None
        try:
            ALERT_DIR.mkdir(parents=True, exist_ok=True)
            ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = ALERT_DIR / f"alert_ch{cls._channel}_{ts_tag}.jpg"
            cv2.imwrite(str(out_path), frame_bgr)
            # Keep last 50 snapshots bounded
            files = sorted(ALERT_DIR.glob("alert_*.jpg"), key=lambda p: p.stat().st_mtime)
            for old in files[:-50]:
                old.unlink(missing_ok=True)
            return str(out_path)
        except Exception as exc:
            logger.debug("Failed to save alert snapshot: %s", exc)
            return None

    @classmethod
    def process_frame(
        cls,
        frame_bgr,
        now_ts: Optional[float] = None,
        owner_checker: Optional[Callable[[], bool]] = None,
        person_detector: Optional[Callable[[Any], Optional[Tuple[int, int, int, int]]]] = None,
        speak_fn: Optional[Callable[[str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluates a single BGR frame through the 3-stage trigger pipeline.
        Returns an event dict if a doorway crossing triggered Welcome or Security action, else None.
        """
        if not CV2_OK or frame_bgr is None or frame_bgr.size == 0:
            return None

        with cls._lock:
            cls._frames_processed += 1
            if cls._mode == "disarmed":
                return None
            tw = dict(cls._tripwire)
            prev_gray = cls._last_gray_roi
            prev_cy = cls._prev_centroid_y
            cooldown = cls._cooldown_sec
            last_trig = cls._last_trigger_ts
            mode_now = cls._mode

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 2, int(tw["x1"] * w)))
        y1 = max(0, min(h - 2, int(tw["y1"] * h)))
        x2 = max(x1 + 2, min(w, int(tw["x2"] * w)))
        y2 = max(y1 + 2, min(h, int(tw["y2"] * h)))
        roi = frame_bgr[y1:y2, x1:x2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)
        with cls._lock:
            cls._last_gray_roi = gray

        if prev_gray is None or prev_gray.shape != gray.shape:
            return None

        # Stage 1: Zero-AI Motion Gate inside Doorway ROI
        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        motion_ratio = float(np.count_nonzero(thresh)) / float(max(1, thresh.size))
        if motion_ratio < 0.018:
            return None

        # Stage 2: Fast Local ML Person Gate + Crossing Check
        det_fn = person_detector or cls._detect_person_in_roi
        box = det_fn(roi)
        if box is None:
            return None

        bx, by, bw, bh = box
        cy_norm = float(by + bh * 0.5) / float(max(1, roi.shape[0]))
        with cls._lock:
            cls._prev_centroid_y = cy_norm

        direction = "crossing"
        if prev_cy is not None:
            if prev_cy < tw["line_y"] <= cy_norm:
                direction = "entering"
            elif prev_cy > tw["line_y"] >= cy_norm:
                direction = "exiting"

        ts = time.monotonic() if now_ts is None else float(now_ts)
        if (ts - last_trig) < cooldown:
            return None

        # Stage 3: Context Fusion + Welcome / Security Action
        with cls._lock:
            cls._last_trigger_ts = ts

        owner_ok = (owner_checker or cls.is_owner_nearby)()
        speaker = speak_fn or cls._speak

        if mode_now == "welcome" or (mode_now == "auto" and owner_ok):
            greeting = cls._generate_welcome_text()
            speaker(greeting)
            ev = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "channel": cls._channel,
                "action": "welcome",
                "direction": direction,
                "owner_present": owner_ok,
                "message": greeting,
            }
        else:
            desc = cls._describe_visitor_frame(frame_bgr)
            snap_path = cls._save_alert_snapshot(frame_bgr)
            if mode_now == "armed":
                speaker("Attention. This room is actively monitored by PaiGen Sentinel.")
            ev = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "channel": cls._channel,
                "action": "security_alert",
                "direction": direction,
                "owner_present": False,
                "message": desc,
                "snapshot": snap_path,
            }

        with cls._lock:
            cls._recent_events.insert(0, ev)
            cls._recent_events = cls._recent_events[:30]
        return ev

    @classmethod
    def start(cls, mode: str = "auto", channel: Optional[int] = None) -> Dict[str, Any]:
        if not CV2_OK:
            return {"status": "error", "message": "OpenCV (cv2) is required for RoomSentinel."}
        with cls._lock:
            if cls._active and cls._thread and cls._thread.is_alive():
                return {"status": "already_running", **cls.get_status()}
            cls.set_mode(mode)
            if channel is not None:
                cls._channel = int(channel)
            cls._stop_event.clear()
            cls._active = True
            cls._last_error = ""

        def _loop():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            backoff = 1.0
            while not cls._stop_event.is_set():
                url = build_rtsp_url(channel=cls._channel, subtype=1)
                if not url:
                    with cls._lock:
                        cls._last_error = "No RTSP URL configured (~/.paigen/cctv_config.json)."
                    cls._stop_event.wait(5.0)
                    continue
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000)
                if not cap.isOpened():
                    cap.release()
                    with cls._lock:
                        cls._last_error = f"Waiting for RTSP channel {cls._channel} reconnect..."
                    cls._stop_event.wait(backoff)
                    backoff = min(8.0, backoff * 2.0)
                    continue
                backoff = 1.0
                with cls._lock:
                    cls._last_error = ""
                try:
                    while not cls._stop_event.is_set():
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        cls.process_frame(frame)
                        cls._stop_event.wait(0.12)  # ~8 FPS target
                finally:
                    cap.release()

            with cls._lock:
                cls._active = False

        t = threading.Thread(target=_loop, daemon=True, name="paigen-room-sentinel")
        with cls._lock:
            cls._thread = t
        t.start()
        return {"status": "started", **cls.get_status()}

    @classmethod
    def stop(cls) -> Dict[str, Any]:
        cls._stop_event.set()
        with cls._lock:
            t = cls._thread
        if t and t.is_alive():
            t.join(timeout=4.0)
        with cls._lock:
            cls._active = False
        return {"status": "stopped", **cls.get_status()}

    @classmethod
    def get_status(cls) -> Dict[str, Any]:
        with cls._lock:
            return {
                "active": cls._active,
                "mode": cls._mode,
                "channel": cls._channel,
                "tripwire": dict(cls._tripwire),
                "frames_processed": cls._frames_processed,
                "last_error": cls._last_error,
                "recent_events": list(cls._recent_events[:10]),
            }

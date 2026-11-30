"""
PaiGen AI: RoomSentinel — Hardened Doorway Tripwire, Person ML & Security/Welcome Engine
Architect: Arjun Singh

3-Stage Trigger Pipeline (multi-camera ready via DoorwayTracker):
1. Stage 1 (Zero-AI ROI Gate + IR/Light-Switch Flicker Rejection):
   Reads lightweight RTSP sub-stream (`subtype=1`), crops normalized doorway ROI,
   computes mean-normalized luminance diff so uniform room light switches or
   IR-cut clicks never wake ML/VLM on an empty doorway.
2. Stage 2 (Fast Local ML Person Gate + Hysteresis Crossing):
   Runs OpenCV HOG person detector only on real structural motion, tracks
   centroid across a deadband hysteresis zone (`line_y - 0.04` -> `line_y + 0.04`)
   to distinguish true INWARD entry from exits/pauses, with per-action cooldowns.
3. Stage 3 (Bluetooth Presence Cache + Snapshot-First Fail-Safe Alerts):
   90s Bluetooth grace-period cache prevents BLE flapping alerts; armed alerts
   save the evidence JPEG first and fail safe even if Ollama/TTS errors out.
"""

import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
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

_RTSP_CRED_RE = re.compile(r"(rtsp://)([^/@:\s]+(?::[^/@\s]*)?)@", re.IGNORECASE)


def redact_rtsp_url(url: str) -> str:
    """Masks username/password credentials in RTSP URLs before logging."""
    if not url:
        return ""
    return _RTSP_CRED_RE.sub(r"\1***:***@", url)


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
    """Builds RFC-3986 URL-encoded RTSP URL from env or ~/.paigen/cctv_config.json."""
    if config is None:
        env_url = os.getenv("PAIGEN_CCTV_RTSP_URL", "").strip()
        if env_url and channel is None and subtype is None:
            return env_url
        cfg = load_cctv_config()
    else:
        cfg = config

    host = str(cfg.get("rtsp_host", "")).strip()
    if not host:
        raise ValueError("Missing or empty 'rtsp_host' in CCTV configuration.")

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


class DoorwayTracker:
    """Thread-safe per-camera doorway tripwire, hysteresis tracker, and presence cache."""

    def __init__(self, channel: int = 2, cooldown_sec: float = 60.0, hysteresis: float = 0.04):
        self._lock = threading.RLock()
        self.channel = int(channel)
        self.mode = "auto"
        self.cooldown_sec = float(cooldown_sec)
        self.hysteresis = float(hysteresis)
        self.tripwire: Dict[str, float] = dict(DEFAULT_TRIPWIRE)
        self._last_trigger_by_action: Dict[str, float] = {}
        self._prev_centroid_y: Optional[float] = None
        self._last_gray_roi: Optional[Any] = None
        self._last_frame_bgr: Optional[Any] = None
        self._last_frame_ts: float = 0.0
        self._recent_events: Deque[Dict[str, Any]] = deque(maxlen=200)
        self._frames_processed: int = 0
        self._last_error: str = ""
        self._bt_last_seen_ts: float = 0.0
        self._bt_last_scan_ts: float = 0.0
        self._bt_cached_present: bool = False
        self._bt_grace_sec: float = 90.0
        self._hog: Optional[Any] = None

    def reset(self) -> None:
        with self._lock:
            self.mode = "auto"
            self.channel = 2
            self.cooldown_sec = 60.0
            self.tripwire = dict(DEFAULT_TRIPWIRE)
            self._last_trigger_by_action.clear()
            self._prev_centroid_y = None
            self._last_gray_roi = None
            self._last_frame_bgr = None
            self._last_frame_ts = 0.0
            self._recent_events.clear()
            self._frames_processed = 0
            self._last_error = ""
            self._bt_last_seen_ts = 0.0
            self._bt_last_scan_ts = 0.0
            self._bt_cached_present = False


class RoomSentinel:
    """Thread-safe facade over DoorwayTracker for CAM2 doorway monitoring."""

    _tracker = DoorwayTracker(channel=2)
    _thread: Optional[threading.Thread] = None
    _stop_event = threading.Event()
    _active: bool = False
    _worker_pool: Optional[ThreadPoolExecutor] = None

    @classmethod
    def reset_state(cls) -> None:
        cls._stop_event.set()
        cls._active = False
        cls._tracker.reset()

    @classmethod
    def _ensure_hog(cls):
        with cls._tracker._lock:
            if cls._tracker._hog is None and CV2_OK:
                hog = cv2.HOGDescriptor()
                hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                cls._tracker._hog = hog
            return cls._tracker._hog

    @classmethod
    def set_tripwire(
        cls,
        x1: float = 0.20,
        y1: float = 0.15,
        x2: float = 0.80,
        y2: float = 0.90,
        line_y: float = 0.55,
    ) -> Dict[str, float]:
        nx1 = max(0.0, min(0.95, float(x1)))
        ny1 = max(0.0, min(0.95, float(y1)))
        nx2 = max(nx1 + 0.05, min(1.0, float(x2)))
        ny2 = max(ny1 + 0.05, min(1.0, float(y2)))
        nly = max(0.05, min(0.95, float(line_y)))
        with cls._tracker._lock:
            cls._tracker.tripwire = {"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2, "line_y": nly}
            return dict(cls._tracker.tripwire)

    @classmethod
    def set_mode(cls, mode: str) -> Dict[str, Any]:
        norm = (mode or "auto").strip().lower()
        if norm not in ("auto", "welcome", "armed", "disarmed"):
            return {"status": "error", "message": f"Invalid mode '{mode}'."}
        with cls._tracker._lock:
            cls._tracker.mode = norm
        return {"status": "success", "mode": norm}

    @classmethod
    def is_owner_nearby(cls, now_ts: Optional[float] = None) -> bool:
        """Checks Bluetooth proximity with a 5s scan cache and 90s grace hold against BLE flapping."""
        now = time.monotonic() if now_ts is None else float(now_ts)
        with cls._tracker._lock:
            if (now - cls._tracker._bt_last_scan_ts) < 5.0:
                return cls._tracker._bt_cached_present
        present_now = False
        try:
            from paigen.senses.bluetooth_sentry import BluetoothScanner
            devs = BluetoothScanner().query_connected_devices()
            owner_macs = set(_load_owner_bt_macs())
            for mac, info in devs.items():
                clean_mac = mac.lower().replace(":", "")
                if info.get("connected") and (not owner_macs or clean_mac in owner_macs):
                    present_now = True
                    break
        except Exception as exc:
            logger.debug("Bluetooth owner check failed: %s", exc)
            present_now = False

        with cls._tracker._lock:
            cls._tracker._bt_last_scan_ts = now
            if present_now:
                cls._tracker._bt_last_seen_ts = now
                cls._tracker._bt_cached_present = True
            elif cls._tracker._bt_last_seen_ts > 0 and (now - cls._tracker._bt_last_seen_ts) < cls._tracker._bt_grace_sec:
                cls._tracker._bt_cached_present = True
            else:
                cls._tracker._bt_cached_present = False
            return cls._tracker._bt_cached_present

    @classmethod
    def _detect_person_in_roi(cls, roi_bgr) -> Optional[Tuple[int, int, int, int]]:
        """Stage 2 fast local ML person detector (OpenCV HOG)."""
        if not CV2_OK or roi_bgr is None or roi_bgr.size == 0:
            return None
        probe = roi_bgr
        if probe.ndim == 2:
            probe = cv2.cvtColor(probe, cv2.COLOR_GRAY2BGR)
        rh, rw = probe.shape[:2]
        scale = 1.0
        if rw < 160 or rh < 160:
            scale = max(160.0 / max(1, rw), 160.0 / max(1, rh))
            probe = cv2.resize(probe, (int(rw * scale), int(rh * scale)))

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
        if not CV2_OK or frame_bgr is None or frame_bgr.size == 0:
            return "Unidentified person entered doorway."
        enc_src = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR) if frame_bgr.ndim == 2 else frame_bgr
        ok, buf = cv2.imencode(".jpg", enc_src, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return "Unidentified person entered doorway."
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
        return "Unidentified person entered doorway (vision offline)."

    @classmethod
    def _speak(cls, text: str) -> None:
        try:
            from paigen.senses.voice_engine import VoiceEngine
            VoiceEngine.get_instance().speak(text, blocking=False)
        except Exception as exc:
            logger.debug("RoomSentinel TTS skipped: %s", exc)

    @classmethod
    def _save_alert_snapshot(cls, frame_bgr, max_age_days: int = 7) -> Optional[str]:
        if not CV2_OK or frame_bgr is None or frame_bgr.size == 0:
            return None
        try:
            ALERT_DIR.mkdir(parents=True, exist_ok=True)
            ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = ALERT_DIR / f"alert_ch{cls._tracker.channel}_{ts_tag}.jpg"
            img_to_save = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR) if frame_bgr.ndim == 2 else frame_bgr
            cv2.imwrite(str(out_path), img_to_save)
            # Prune snapshots older than max_age_days and cap at 50 files
            cutoff = time.time() - (max_age_days * 86400)
            files = sorted(ALERT_DIR.glob("alert_*.jpg"), key=lambda p: p.stat().st_mtime)
            for f in files[:-50]:
                f.unlink(missing_ok=True)
            for f in files[-50:]:
                if f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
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
        Evaluates a single frame through the hardened 3-stage pipeline:
        1. Validates frame shape & runs mean-normalized motion + global flicker rejection.
        2. Runs person detector & enforces hysteresis directional crossing (`outside -> inside`).
        3. Applies per-action cooldowns, snapshot-first security alerts, and fail-safe TTS.
        """
        if not CV2_OK or frame_bgr is None or not hasattr(frame_bgr, "ndim") or frame_bgr.ndim < 2 or frame_bgr.size == 0:
            return None

        tr = cls._tracker
        with tr._lock:
            tr._frames_processed += 1
            tr._last_frame_bgr = frame_bgr
            tr._last_frame_ts = time.monotonic()
            if tr.mode == "disarmed":
                return None
            tw = dict(tr.tripwire)
            prev_gray = tr._last_gray_roi
            prev_cy = tr._prev_centroid_y
            cooldown = tr.cooldown_sec
            hyst = tr.hysteresis
            mode_now = tr.mode
            ch_now = tr.channel

        h, w = frame_bgr.shape[:2]
        if h < 8 or w < 8:
            return None
        x1 = max(0, min(w - 2, int(tw["x1"] * w)))
        y1 = max(0, min(h - 2, int(tw["y1"] * h)))
        x2 = max(x1 + 2, min(w, int(tw["x2"] * w)))
        y2 = max(y1 + 2, min(h, int(tw["y2"] * h)))
        roi = frame_bgr[y1:y2, x1:x2]

        gray_raw = roi if roi.ndim == 2 else cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray_raw, (9, 9), 0)

        with tr._lock:
            tr._last_gray_roi = gray

        if prev_gray is None or prev_gray.shape != gray.shape:
            return None

        # Stage 1: Raw change + Global Illumination / IR-Cut Flicker Rejection
        raw_diff = cv2.absdiff(prev_gray, gray)
        _, raw_thresh = cv2.threshold(raw_diff, 22, 255, cv2.THRESH_BINARY)
        raw_ratio = float(np.count_nonzero(raw_thresh)) / float(max(1, raw_thresh.size))
        if raw_ratio < 0.018:
            return None

        cur_norm = np.clip(gray.astype(np.float32) - float(np.mean(gray)) + 128.0, 0, 255).astype(np.uint8)
        prev_norm = np.clip(prev_gray.astype(np.float32) - float(np.mean(prev_gray)) + 128.0, 0, 255).astype(np.uint8)
        struct_diff = cv2.absdiff(prev_norm, cur_norm)
        _, struct_thresh = cv2.threshold(struct_diff, 22, 255, cv2.THRESH_BINARY)
        struct_ratio = float(np.count_nonzero(struct_thresh)) / float(max(1, struct_thresh.size))

        # Uniform light switch / IR-cut click changes >85% pixels with near-zero structural change
        if struct_ratio < 0.018:
            return None

        # Stage 2: Fast Local ML Person Gate + Hysteresis Directional Crossing
        det_fn = person_detector or cls._detect_person_in_roi
        try:
            box = det_fn(roi)
        except Exception as exc:
            logger.debug("Person detector failed: %s", exc)
            return None
        if box is None:
            return None

        bx, by, bw, bh = box
        cy_norm = float(by + bh * 0.5) / float(max(1, roi.shape[0]))
        outside_lim = tw["line_y"] - hyst
        inside_lim = tw["line_y"] + hyst

        with tr._lock:
            tr._prev_centroid_y = cy_norm

        # Never trigger on very first detection or non-entry movements (exit/pause)
        if prev_cy is None:
            return None
        is_entry = (prev_cy <= outside_lim) and (cy_norm >= inside_lim)
        if not is_entry:
            return None

        # Stage 3: Context Fusion + Per-Action Cooldown + Snapshot-First Resilience
        ts = time.monotonic() if now_ts is None else float(now_ts)
        try:
            owner_ok = bool((owner_checker or cls.is_owner_nearby)())
        except Exception as exc:
            logger.warning("Owner checker error (failing closed): %s", exc)
            owner_ok = False

        action_type = "welcome" if (mode_now == "welcome" or (mode_now == "auto" and owner_ok)) else "security_alert"

        with tr._lock:
            last_act_ts = tr._last_trigger_by_action.get(action_type, -1e9)
            if (ts - last_act_ts) < cooldown:
                return None
            tr._last_trigger_by_action[action_type] = ts

        speaker = speak_fn or cls._speak

        if action_type == "welcome":
            try:
                greeting = cls._generate_welcome_text()
            except Exception:
                greeting = "Welcome home, Arjun."
            try:
                speaker(greeting)
            except Exception as exc:
                logger.debug("Welcome speak failed: %s", exc)
            ev = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "channel": ch_now,
                "action": "welcome",
                "direction": "entering",
                "owner_present": owner_ok,
                "message": greeting,
            }
        else:
            snap_path = cls._save_alert_snapshot(frame_bgr)
            try:
                desc = cls._describe_visitor_frame(frame_bgr)
            except Exception as exc:
                logger.warning("Visitor description failed (%s); emitting fallback alert.", exc)
                desc = "Unidentified person entered doorway (vision offline)."
            try:
                speaker("Attention. This room is actively monitored by PaiGen Sentinel.")
            except Exception as exc:
                logger.debug("Security alert speak failed: %s", exc)
            ev = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "channel": ch_now,
                "action": "security_alert",
                "direction": "entering",
                "owner_present": False,
                "message": desc,
                "snapshot": snap_path,
            }

        with tr._lock:
            tr._recent_events.appendleft(ev)
        return ev

    @classmethod
    def start(cls, mode: str = "auto", channel: Optional[int] = None) -> Dict[str, Any]:
        if not CV2_OK:
            return {"status": "error", "message": "OpenCV (cv2) is required for RoomSentinel."}
        with cls._tracker._lock:
            if cls._active and cls._thread and cls._thread.is_alive():
                return {"status": "already_running", **cls.get_status()}
            cls.set_mode(mode)
            if channel is not None:
                cls._tracker.channel = int(channel)
            cls._stop_event.clear()
            cls._active = True
            cls._tracker._last_error = ""
            if cls._worker_pool is None:
                cls._worker_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sentinel-worker")

        def _loop():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            backoff = 1.0
            pending_future = None
            while not cls._stop_event.is_set():
                url: Any = None
                try:
                    url = build_rtsp_url(channel=cls._tracker.channel, subtype=1)
                except ValueError as exc:
                    cfg = load_cctv_config()
                    if cfg.get("use_webcam_fallback", True):
                        url = int(cfg.get("webcam_index", 0))
                    else:
                        with cls._tracker._lock:
                            cls._tracker._last_error = str(exc)
                        cls._stop_event.wait(5.0)
                        continue

                if isinstance(url, int):
                    cap = cv2.VideoCapture(url)
                else:
                    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000)

                if cap is None or not cap.isOpened():
                    if cap:
                        cap.release()
                    cfg = load_cctv_config()
                    if cfg.get("use_webcam_fallback", True) and not isinstance(url, int):
                        cap = cv2.VideoCapture(int(cfg.get("webcam_index", 0)))

                    if cap is None or not cap.isOpened():
                        if cap:
                            cap.release()
                        with cls._tracker._lock:
                            cls._tracker._last_error = f"Waiting for camera {redact_rtsp_url(str(url))} reconnect..."
                        cls._stop_event.wait(backoff)
                        backoff = min(8.0, backoff * 2.0)
                        continue
                backoff = 1.0
                with cls._tracker._lock:
                    cls._tracker._last_error = ""
                try:
                    while not cls._stop_event.is_set():
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        if pending_future is None or pending_future.done():
                            if cls._worker_pool is not None:
                                pending_future = cls._worker_pool.submit(cls.process_frame, frame.copy())
                        cls._stop_event.wait(0.12)
                finally:
                    cap.release()

            cls._active = False

        t = threading.Thread(target=_loop, daemon=True, name="paigen-room-sentinel")
        cls._thread = t
        t.start()
        return {"status": "started", **cls.get_status()}

    @classmethod
    def stop(cls) -> Dict[str, Any]:
        cls._stop_event.set()
        if cls._thread and cls._thread.is_alive():
            cls._thread.join(timeout=4.0)
        cls._active = False
        return {"status": "stopped", **cls.get_status()}

    @classmethod
    def get_status(cls) -> Dict[str, Any]:
        with cls._tracker._lock:
            return {
                "active": cls._active,
                "mode": cls._tracker.mode,
                "channel": cls._tracker.channel,
                "tripwire": dict(cls._tracker.tripwire),
                "frames_processed": cls._tracker._frames_processed,
                "last_error": cls._tracker._last_error,
                "recent_events": list(cls._tracker._recent_events)[:10],
            }

    @classmethod
    def get_latest_jpeg(cls, channel: Optional[int] = None, draw_tripwire: bool = True) -> Optional[bytes]:
        """Returns latest CAM frame (or grabs a fresh RTSP snapshot) with optional tripwire overlay."""
        if not CV2_OK:
            return None
        tr = cls._tracker
        with tr._lock:
            ch = int(channel if channel is not None else tr.channel)
            tw = dict(tr.tripwire)
            mode_now = tr.mode
            cached = tr._last_frame_bgr if (ch == tr.channel and (time.monotonic() - tr._last_frame_ts) < 4.0) else None

        frame = cached.copy() if cached is not None else None
        if frame is None:
            try:
                url: Any = None
                try:
                    url = build_rtsp_url(channel=ch, subtype=1)
                except ValueError:
                    cfg = load_cctv_config()
                    if cfg.get("use_webcam_fallback", True):
                        url = int(cfg.get("webcam_index", 0))

                if isinstance(url, int):
                    cap = cv2.VideoCapture(url)
                elif url:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
                    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3500)
                else:
                    cap = None

                if cap and cap.isOpened():
                    ok, grabbed = cap.read()
                    cap.release()
                    if ok and grabbed is not None and grabbed.size > 0:
                        frame = grabbed
            except Exception as exc:
                logger.debug("Snapshot grab failed: %s", exc)
                return None

        if frame is None or frame.size == 0:
            return None

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        if draw_tripwire:
            h, w = frame.shape[:2]
            x1 = max(0, min(w - 1, int(tw["x1"] * w)))
            y1 = max(0, min(h - 1, int(tw["y1"] * h)))
            x2 = max(x1 + 1, min(w - 1, int(tw["x2"] * w)))
            y2 = max(y1 + 1, min(h - 1, int(tw["y2"] * h)))
            ly = max(y1, min(y2, y1 + int(tw["line_y"] * (y2 - y1))))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 1)
            cv2.line(frame, (x1, ly), (x2, ly), (0, 140, 255), 2)
            cv2.putText(frame, f"CAM{ch} [{mode_now.upper()}]", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv2.LINE_AA)

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return buf.tobytes() if ok else None

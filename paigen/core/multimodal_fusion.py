"""
PaiGen AI: Real-Time Multimodal Camera + Mic Affective Fusion Engine
Architect: Arjun Singh

Unifies visual facial/posture telemetry (Camera + VLM / FACS Action Units +
EmotionTracker EMA) with spoken acoustic prosody & ML psycholinguistics
(Mic + PsychologyMLClassifier) into a single thread-safe adaptive state for
CognitiveBrain and NeonFace.
"""

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from paigen.core.emotion_tracker import EmotionFrame, EmotionTracker


_VISUAL_EMOTION_MAP: Dict[str, Tuple[str, float, float, List[str]]] = {
    "happy": ("happy", 0.78, 0.62, ["AU6", "AU12"]),
    "smiling": ("happy", 0.74, 0.56, ["AU6", "AU12"]),
    "excited": ("happy", 0.88, 0.85, ["AU6", "AU12", "AU2"]),
    "sad": ("sad", -0.58, 0.25, ["AU1", "AU15"]),
    "tired": ("sad", -0.35, 0.16, ["AU45", "AU1"]),
    "exhausted": ("sad", -0.45, 0.12, ["AU45", "AU1", "AU15"]),
    "focused": ("neutral", 0.30, 0.55, ["AU4", "AU24"]),
    "thinking": ("neutral", 0.25, 0.52, ["AU4"]),
    "surprised": ("surprised", 0.20, 0.82, ["AU1", "AU2"]),
    "confused": ("neutral", -0.15, 0.52, ["AU4"]),
    "angry": ("angry", -0.68, 0.82, ["AU4", "AU24"]),
    "neutral": ("neutral", 0.05, 0.45, []),
}

_SENSORY_PATTERNS = (
    ("eye_strain", ("eye", "eyes", "rubbing", "squint", "au45", "droop", "tired", "sleepy")),
    ("slouched_posture", ("slouch", "hunch", "slumped", "droop", "tired", "exhausted")),
    ("sustained_deep_focus", ("focused", "concentrat", "reading", "coding", "still", "au4")),
    ("duchenne_engagement", ("smile", "smiling", "happy", "laugh", "au6", "au12")),
)


@dataclass
class VoiceSignal:
    """Acoustic + verbal prosody snapshot extracted from one microphone turn."""

    text: str
    duration_sec: float = 0.0
    rms_energy: float = 0.0  # Normalized 0.0 .. 1.0
    peak_rms: float = 0.0
    words_per_min: float = 0.0
    psych_prediction: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class VisualSignal:
    """Visual perception snapshot extracted from live webcam + VLM/FACS + Face Identity."""

    expression: str = "neutral"
    scene_summary: str = ""
    face_detected: bool = False
    motion_score: float = 0.0
    aus: List[str] = field(default_factory=list)
    person_name: str = ""
    identity_confidence: float = 0.0
    bond_score: float = 15.0
    noticed_details: List[str] = field(default_factory=list)
    active_habits: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class MultimodalSnapshot:
    """Fused Camera + Mic telemetry aligned for CognitiveBrain & NeonFace."""

    smoothed_valence: float
    smoothed_arousal: float
    inferred_fatigue: float
    is_deep_focus: bool
    telemetry_confidence: float
    recent_delta: float
    perception_signals: List[str]
    dominant_user_emotion: str
    recommended_face_emotion: str
    voice_psych_state: str
    detected_language: str
    prompt_context: str
    recognized_person: str = ""
    identity_confidence: float = 0.0
    bond_score: float = 15.0
    noticed_details: List[str] = field(default_factory=list)
    active_habits: List[str] = field(default_factory=list)


def extract_acoustic_features(raw_pcm_16le: bytes, sample_rate: int = 16000, transcript: str = "") -> Dict[str, float]:
    """Computes normalized RMS, peak energy, duration, and speaking rate (WPM) from 16-bit mono PCM."""
    if not raw_pcm_16le or sample_rate <= 0:
        return {"duration_sec": 0.0, "rms_energy": 0.0, "peak_rms": 0.0, "words_per_min": 0.0}
    try:
        import numpy as np

        samples = np.frombuffer(raw_pcm_16le, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return {"duration_sec": 0.0, "rms_energy": 0.0, "peak_rms": 0.0, "words_per_min": 0.0}
        duration_sec = float(samples.size) / float(sample_rate)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))
        # Scale typical speech RMS (~0.01 - 0.25) cleanly into [0, 1]
        norm_rms = min(1.0, max(0.0, rms / 0.18))
        n_words = len((transcript or "").split())
        wpm = (n_words / max(duration_sec, 0.4)) * 60.0 if n_words > 0 else 0.0
        return {
            "duration_sec": round(duration_sec, 3),
            "rms_energy": round(norm_rms, 3),
            "peak_rms": round(min(1.0, peak), 3),
            "words_per_min": round(wpm, 1),
        }
    except Exception:
        return {"duration_sec": 0.0, "rms_energy": 0.0, "peak_rms": 0.0, "words_per_min": 0.0}


class MultimodalAffectFusion:
    """
    Thread-safe Camera + Mic multimodal fusion over `EmotionTracker` and `PsychologyMLClassifier`.
    Replaces raw unsmoothed single-frame emotion flags and prevents stuck `is_deep_focus` state.
    """

    def __init__(self, ema_alpha: float = 0.35, window_size: int = 30):
        self._lock = threading.RLock()
        self.tracker = EmotionTracker(ema_alpha=ema_alpha, window_size=window_size)
        self.last_visual: Optional[VisualSignal] = None
        self.last_voice: Optional[VoiceSignal] = None
        self._inferred_fatigue: float = 0.1
        self._is_deep_focus: bool = False
        self._telemetry_confidence: float = 0.55

    @staticmethod
    def _infer_sensory_cues(expression: str, scene_summary: str) -> Tuple[List[str], List[str]]:
        low = f"{expression} {scene_summary}".lower()
        _, _, _, default_aus = _VISUAL_EMOTION_MAP.get(expression.lower(), ("neutral", 0.0, 0.45, []))
        aus = list(default_aus)
        for au in re.findall(r"\bau\d+\b", low):
            up = au.upper()
            if up not in aus:
                aus.append(up)
        signals: List[str] = []
        for cue_name, keywords in _SENSORY_PATTERNS:
            if any(k in low for k in keywords):
                signals.append(cue_name)
        return aus, signals

    def ingest_visual(
        self,
        expression: str,
        scene_summary: str = "",
        face_detected: bool = True,
        motion_score: float = 0.0,
        person_name: str = "",
        identity_confidence: float = 0.0,
        bond_score: Optional[float] = None,
        noticed_details: Optional[List[str]] = None,
        active_habits: Optional[List[str]] = None,
    ) -> MultimodalSnapshot:
        """Ingests one webcam/VLM/face-identity observation into the EMA EmotionTracker."""
        expr = (expression or "neutral").strip().lower()
        primary, val, aro, _ = _VISUAL_EMOTION_MAP.get(expr, ("neutral", 0.0, 0.45, []))
        aus, signals = self._infer_sensory_cues(expr, scene_summary)
        conf = 0.85 if face_detected else 0.45

        with self._lock:
            self.tracker.ingest_frame(
                EmotionFrame(
                    primary_emotion=primary,
                    valence=val,
                    arousal=aro,
                    confidence=conf,
                )
            )
            prev_person = self.last_visual.person_name if self.last_visual else ""
            prev_id_conf = self.last_visual.identity_confidence if self.last_visual else 0.0
            prev_bond = self.last_visual.bond_score if self.last_visual else 15.0
            prev_details = list(self.last_visual.noticed_details) if self.last_visual else []
            prev_habits = list(self.last_visual.active_habits) if self.last_visual else []

            self.last_visual = VisualSignal(
                expression=expr,
                scene_summary=(scene_summary or "").strip(),
                face_detected=face_detected,
                motion_score=float(motion_score),
                aus=aus,
                person_name=(person_name or prev_person).strip(),
                identity_confidence=float(identity_confidence) if identity_confidence > 0 else prev_id_conf,
                bond_score=float(bond_score) if bond_score is not None else prev_bond,
                noticed_details=list(noticed_details) if noticed_details is not None else prev_details,
                active_habits=list(active_habits) if active_habits is not None else prev_habits,
            )
            if expr in ("tired", "exhausted", "sad") or "eye_strain" in signals or "slouched_posture" in signals:
                self._inferred_fatigue = min(1.0, max(self._inferred_fatigue * 0.5 + 0.42, 0.65 if expr != "sad" else 0.55))
                self._is_deep_focus = False
            elif expr in ("focused", "thinking") or "sustained_deep_focus" in signals:
                self._is_deep_focus = True
                self._inferred_fatigue = max(0.05, self._inferred_fatigue * 0.75)
            else:
                self._is_deep_focus = False
                self._inferred_fatigue = max(0.05, self._inferred_fatigue * 0.8)
            self._telemetry_confidence = max(0.60, conf)
            return self.get_snapshot()

    def ingest_voice(
        self,
        text: str,
        duration_sec: float = 0.0,
        rms_energy: float = 0.0,
        peak_rms: float = 0.0,
        words_per_min: float = 0.0,
        psych_prediction: Optional[Dict[str, Any]] = None,
    ) -> MultimodalSnapshot:
        """Ingests one spoken/typed turn plus optional acoustic prosody metrics."""
        pred = dict(psych_prediction or {})
        if not pred and (text or "").strip():
            try:
                from paigen.brain.psychology_ml import PsychologyMLClassifier

                pred = PsychologyMLClassifier.load_or_train().predict(text)
            except Exception:
                pred = {}

        base_val = float(pred.get("valence", 0.0))
        base_aro = float(pred.get("arousal", 0.45))

        # Acoustic prosody modulation: quiet slow speech -> lower arousal & higher fatigue
        if duration_sec >= 0.8:
            if words_per_min > 0 and words_per_min < 95 and rms_energy < 0.25:
                base_aro = max(0.05, base_aro - 0.18)
                fatigue_bump = 0.25
            elif words_per_min > 155 or rms_energy >= 0.65:
                base_aro = min(1.0, base_aro + 0.15)
                fatigue_bump = -0.10
            else:
                fatigue_bump = 0.0
        else:
            fatigue_bump = 0.0

        st = str(pred.get("psych_state", "CALM_NEUTRAL"))
        prim_map = {
            "URGENT_PANIC": "surprised",
            "STRESSED_ANXIOUS": "angry",
            "FRUSTRATED_DEFENSIVE": "angry",
            "WARM_TRUSTING": "happy",
            "FATIGUED_LOW_ENERGY": "sad",
        }
        prim = prim_map.get(st, "neutral")

        with self._lock:
            self.tracker.ingest_frame(
                EmotionFrame(
                    primary_emotion=prim,
                    valence=max(-1.0, min(1.0, base_val)),
                    arousal=max(0.0, min(1.0, base_aro)),
                    confidence=max(0.5, float(pred.get("state_confidence", 0.7))),
                )
            )
            self.last_voice = VoiceSignal(
                text=(text or "").strip(),
                duration_sec=float(duration_sec),
                rms_energy=float(rms_energy),
                peak_rms=float(peak_rms),
                words_per_min=float(words_per_min),
                psych_prediction=pred,
            )
            if st == "FATIGUED_LOW_ENERGY":
                self._inferred_fatigue = min(1.0, max(self._inferred_fatigue, 0.72 + max(0.0, fatigue_bump)))
                self._is_deep_focus = False
            elif st == "CURIOUS_ANALYTICAL":
                self._is_deep_focus = True
                self._inferred_fatigue = max(0.05, self._inferred_fatigue + fatigue_bump)
            elif st in ("WARM_TRUSTING", "URGENT_PANIC", "FRUSTRATED_DEFENSIVE"):
                self._is_deep_focus = False
                self._inferred_fatigue = max(0.05, min(1.0, self._inferred_fatigue + fatigue_bump))
            else:
                self._inferred_fatigue = max(0.05, min(1.0, self._inferred_fatigue * 0.9 + fatigue_bump))

            self._telemetry_confidence = max(0.65, float(pred.get("state_confidence", 0.7)))
            return self.get_snapshot()

    def get_snapshot(self, max_visual_age_sec: float = 90.0) -> MultimodalSnapshot:
        """Returns consolidated live Camera + Mic telemetry without stale visual poisoning."""
        now = time.time()
        with self._lock:
            sv = float(max(-1.0, min(1.0, self.tracker.smoothed_valence)))
            sa = float(max(0.0, min(1.0, self.tracker.smoothed_arousal)))
            delta = float(self.tracker.compute_valence_delta())
            fatigue = float(max(0.0, min(1.0, self._inferred_fatigue)))
            if self.tracker.is_user_fatigued():
                fatigue = max(fatigue, 0.70)

            signals: List[str] = []
            vis_expr = "neutral"
            scene_line = ""
            rec_person = ""
            rec_conf = 0.0
            bond_val = 15.0
            rec_details: List[str] = []
            rec_habits: List[str] = []
            if self.last_visual is not None and (now - self.last_visual.timestamp) <= max_visual_age_sec:
                vis_expr = self.last_visual.expression
                _, cues = self._infer_sensory_cues(self.last_visual.expression, self.last_visual.scene_summary)
                signals.extend(cues)
                rec_person = self.last_visual.person_name
                rec_conf = self.last_visual.identity_confidence
                bond_val = self.last_visual.bond_score
                rec_details = list(self.last_visual.noticed_details)
                rec_habits = list(self.last_visual.active_habits)
                id_tag = f", person={rec_person} ({rec_conf:.0%}, bond={bond_val:.0f}/100)" if rec_person else ""
                detail_tag = f" | Details: {'; '.join(rec_details[:2])}" if rec_details else ""
                habit_tag = f" | Habits: {'; '.join(rec_habits[:2])}" if rec_habits else ""
                scene_line = (
                    f"Camera: face={'yes' if self.last_visual.face_detected else 'no'}{id_tag}, "
                    f"expr={self.last_visual.expression}"
                    + (f" ({','.join(self.last_visual.aus)})" if self.last_visual.aus else "")
                    + (f" | {self.last_visual.scene_summary[:140]}" if self.last_visual.scene_summary else "")
                    + detail_tag
                    + habit_tag
                )

            if self._is_deep_focus and "sustained_deep_focus" not in signals:
                signals.append("sustained_deep_focus")
            if fatigue >= 0.65 and "eye_strain" not in signals:
                signals.append("eye_strain")

            voice_state = "CALM_NEUTRAL"
            lang = "bilingual"
            mic_line = ""
            if self.last_voice is not None and (now - self.last_voice.timestamp) <= 120.0:
                vp = self.last_voice.psych_prediction or {}
                voice_state = str(vp.get("psych_state", "CALM_NEUTRAL"))
                lang = str(vp.get("detected_language", "bilingual"))
                if self.last_voice.duration_sec > 0:
                    mic_line = (
                        f"Mic: rms={self.last_voice.rms_energy:.2f}, "
                        f"wpm={self.last_voice.words_per_min:.0f}, state={voice_state}"
                    )

            face_rec = "IDLE"
            if voice_state in ("URGENT_PANIC",) or vis_expr == "surprised":
                face_rec = "SURPRISED"
            elif fatigue >= 0.68 or sv < -0.35 or vis_expr in ("sad", "tired", "exhausted"):
                face_rec = "SAD"
            elif self._is_deep_focus or voice_state == "CURIOUS_ANALYTICAL" or vis_expr in ("focused", "thinking"):
                face_rec = "THINKING"
            elif sv >= 0.45 or vis_expr in ("happy", "smiling", "excited"):
                face_rec = "EXCITED" if sa >= 0.72 else "HAPPY"

            parts = [
                f"[LIVE CAMERA & MIC TELEMETRY] EMA Valence={sv:+.2f} (Δv={delta:+.2f}), "
                f"Arousal={sa:.2f}, Fatigue={fatigue:.2f}, DeepFocus={self._is_deep_focus}"
            ]
            if scene_line:
                parts.append(scene_line)
            if mic_line:
                parts.append(mic_line)

            return MultimodalSnapshot(
                smoothed_valence=round(sv, 3),
                smoothed_arousal=round(sa, 3),
                inferred_fatigue=round(fatigue, 3),
                is_deep_focus=self._is_deep_focus,
                telemetry_confidence=round(self._telemetry_confidence, 3),
                recent_delta=round(delta, 3),
                perception_signals=signals,
                dominant_user_emotion=vis_expr,
                recommended_face_emotion=face_rec,
                voice_psych_state=voice_state,
                detected_language=lang,
                prompt_context=" | ".join(parts),
                recognized_person=rec_person,
                identity_confidence=round(rec_conf, 3),
                bond_score=round(bond_val, 1),
                noticed_details=rec_details,
                active_habits=rec_habits,
            )

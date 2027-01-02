"""
PaiGen AI: High-Fidelity Neural Male J.A.R.V.I.S. Voice Engine
Architect: Arjun Singh

Provides triple-tier fast & fluent speech synthesis:
1. Primary: Microsoft Edge Neural TTS (`edge-tts`) — crisp British MALE
   `en-GB-RyanNeural` at brisk fluent speed (`+18%`, pitch `-3Hz`) for English
   (or fluent MALE `hi-IN-MadhurNeural` only when text is Devanagari Hindi).
   Zero API keys required. Smooth full-sentence prosody played from RAM.
2. Secondary: gTTS (if Edge TTS is unavailable).
3. Offline Fallback: Windows SAPI5 (`pyttsx3`) selecting a male voice (David /
   George / Mark) at fast fluent speed (`205` WPM).
4. Mobile Streamer: Exposes volatile MP3 bytes via `/api/audio/tts` so the
   Android APK speaks in the exact same J.A.R.V.I.S. male neural voice.
"""

import asyncio
from collections import OrderedDict
import io
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("PaiGen.Senses.VoiceEngine")

# Unified v13.1 Natural J.A.R.V.I.S. Voice Profile:
# Crisp fast British male (`en-GB-RyanNeural`) for English & natural male (`hi-IN-MadhurNeural`)
# for Devanagari Hindi, at clean normal speed (+0%) and natural pitch (+0Hz).
DEFAULT_EN_VOICE = os.getenv("PAIGEN_TTS_VOICE", "en-GB-RyanNeural").strip() or "en-GB-RyanNeural"
DEFAULT_HI_VOICE = os.getenv("PAIGEN_TTS_HI_VOICE", "hi-IN-MadhurNeural").strip() or "hi-IN-MadhurNeural"
DEFAULT_RATE = os.getenv("PAIGEN_TTS_RATE", "+0%").strip() or "+0%"
DEFAULT_PITCH = os.getenv("PAIGEN_TTS_PITCH", "+0Hz").strip() or "+0Hz"
DEFAULT_SAPI_RATE = int(os.getenv("PAIGEN_SAPI_RATE", "185") or "185")
ENABLE_JARVIS_DSP = os.getenv("PAIGEN_JARVIS_DSP", "1") == "1"
MULTILINGUAL_MALE_FALLBACKS = ("en-US-GuyNeural", "en-IN-PrabhatNeural", "en-US-BrianMultilingualNeural")

# Subtle studio broadcast filter modeled on J.A.R.V.I.S. acoustics:
# - Clean low rumble cut (85Hz)
# - Warm grounded baritone chest shelf (175Hz +2.2dB)
# - Forward crisp articulation presence (3.3kHz +1.8dB)
# - Narrow calm dynamic range via gentle compression (no loud spikes or panic!)
_JARVIS_DSP_FILTER = (
    "highpass=f=85,"
    "equalizer=f=175:width_type=o:width=1.2:g=2.2,"
    "equalizer=f=3300:width_type=o:width=1.4:g=1.8,"
    "acompressor=threshold=-20dB:ratio=2.8:attack=12:release=140:makeup=2,"
    "alimiter=limit=0.95"
)


def apply_jarvis_cinema_polish(mp3_bytes: bytes) -> bytes:
    """Applies subtle warm baritone + narrow-dynamic-range studio polish to MP3 bytes locally."""
    if not mp3_bytes or not ENABLE_JARVIS_DSP:
        return mp3_bytes
    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-af", _JARVIS_DSP_FILTER,
                "-f", "mp3", "-b:a", "96k", "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except Exception:
        pass
    return mp3_bytes

try:
    import edge_tts
    EDGE_TTS_OK = True
except ImportError:
    EDGE_TTS_OK = False

try:
    import pygame
    PYGAME_OK = True
except ImportError:
    PYGAME_OK = False

try:
    from gtts import gTTS
    GTTS_OK = True
except ImportError:
    GTTS_OK = False

try:
    import pyttsx3
    PYTTSX3_OK = True
except ImportError:
    PYTTSX3_OK = False


def clean_text_for_speech(raw_text: str) -> str:
    """
    Strips XML call telemetry tags (<meta ... />, <say>), code blocks, markdown symbols,
    raw URLs, and emojis so speech flows naturally with zero TTS bleed.
    """
    if not raw_text:
        return ""

    say_match = re.search(r"<say>([\s\S]*?)</say>", raw_text)
    if say_match:
        text = say_match.group(1)
    else:
        text = re.sub(r"<meta\b[^>]*/?>", " ", raw_text)
        text = re.sub(r"</?say>", " ", text)

    text = re.sub(r"```[\s\S]*?```", " Code omitted. ", text)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"[#*_~>]+", " ", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_devanagari(text: str) -> bool:
    """Checks if text contains Devanagari Hindi characters."""
    return any("\u0900" <= ch <= "\u097F" for ch in text)


def _run_edge_tts_sync(text: str, voice: str, rate: str, pitch: str, timeout: float = 10.0) -> bytes:
    """Runs async edge-tts Communicate cleanly in a dedicated event loop with fast timeout."""
    async def _collect() -> bytes:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if data:
                    buf.extend(data)
        return bytes(buf)

    return asyncio.run(asyncio.wait_for(_collect(), timeout=timeout))


class VoiceEngine:
    """Singleton fast & fluent MALE J.A.R.V.I.S. speech synthesizer for PaiGen AI."""

    _instance: Optional["VoiceEngine"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._is_speaking = False
        self._mixer_initialized = False
        self._sapi_engine = None
        self._audio_cache: "OrderedDict[str, bytes]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._inflight: Dict[str, threading.Event] = {}
        self._interrupt_event = threading.Event()
        self._voice_mode = os.getenv("PAIGEN_VOICE_MODE", "auto").strip().lower()
        self.en_voice = DEFAULT_EN_VOICE
        self.hi_voice = DEFAULT_HI_VOICE
        self.rate = DEFAULT_RATE
        self.pitch = DEFAULT_PITCH
        self.sapi_voice_name = ""

        if PYGAME_OK:
            try:
                pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=2048)
                pygame.mixer.init()
                pygame.mixer.music.set_volume(1.0)
                self._mixer_initialized = True
            except Exception as e:
                logger.debug(f"pygame.mixer init failed: {e}")

        if PYTTSX3_OK:
            try:
                self._sapi_engine = pyttsx3.init()
                self._sapi_engine.setProperty("rate", DEFAULT_SAPI_RATE)
                self._sapi_engine.setProperty("volume", 0.98)
                voices = self._sapi_engine.getProperty("voices") or []
                for preferred in ("george", "daniel", "ryan", "david", "mark", "guy", "male"):
                    hit = next((v for v in voices if preferred in (v.name or "").lower()), None)
                    if hit is not None:
                        self._sapi_engine.setProperty("voice", hit.id)
                        self.sapi_voice_name = hit.name
                        break
            except Exception as e:
                logger.debug(f"pyttsx3 engine init failed: {e}")

    @classmethod
    def get_instance(cls) -> "VoiceEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = VoiceEngine()
            return cls._instance

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def get_voice_profile(self) -> Dict[str, Any]:
        return {
            "engine": "edge-tts" if EDGE_TTS_OK else ("gtts" if GTTS_OK else "pyttsx3"),
            "en_voice": self.en_voice,
            "hi_voice": self.hi_voice,
            "rate": self.rate,
            "pitch": self.pitch,
            "sapi_fallback": self.sapi_voice_name or "default",
            "sapi_rate": DEFAULT_SAPI_RATE,
            "gender": "male",
            "unified_bilingual": self.en_voice == self.hi_voice,
            "dsp_polish": ENABLE_JARVIS_DSP,
            "style": "jarvis_cinema_en_hi_unified",
        }

    def select_voice(self, text: str, voice_override: Optional[str] = None) -> str:
        if voice_override:
            ov = voice_override.strip().lower()
            if ov in ("hi", "hindi", "madhur", "devanagari"):
                return self.hi_voice
            if ov in ("auto", "default"):
                return self.hi_voice if is_devanagari(text) else self.en_voice
            if ov in ("jarvis", "male", "en", "gb", "ryan", "william"):
                # Respect Devanagari pronunciation accuracy even when jarvis/male is requested
                return self.hi_voice if is_devanagari(text) else self.en_voice
            return voice_override.strip()
        # Route Devanagari text to natural Hindi male voice; English/Hinglish to crisp British male voice
        return self.hi_voice if is_devanagari(text) else self.en_voice

    def interrupt(self) -> None:
        """Stops currently playing audio and signals streaming playback to yield immediately."""
        self._interrupt_event.set()
        if self._mixer_initialized:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

    def clear_interrupt(self) -> None:
        self._interrupt_event.clear()

    def get_cached_mp3(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
    ) -> Optional[bytes]:
        clean = clean_text_for_speech(text)
        if not clean:
            return None
        target_voice = self.select_voice(clean, voice_override=voice)
        cache_key = f"{target_voice}|{(rate or self.rate).strip()}|{(pitch or self.pitch).strip()}|{clean}"
        with self._cache_lock:
            cached = self._audio_cache.get(cache_key)
            if cached is not None:
                self._audio_cache.move_to_end(cache_key)
            return cached

    async def stream_edge_mp3(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
    ):
        """
        Async generator yielding raw MP3 frames live as Edge TTS generates them
        so HTTP endpoints (`/api/audio/tts`) begin playing within ~250-450ms.
        Also populates the RAM LRU cache once complete.
        """
        clean = clean_text_for_speech(text)
        if not clean or not EDGE_TTS_OK:
            return
        target_voice = self.select_voice(clean, voice_override=voice)
        target_rate = (rate or self.rate).strip()
        target_pitch = (pitch or self.pitch).strip()
        cache_key = f"{target_voice}|{target_rate}|{target_pitch}|{clean}"

        with self._cache_lock:
            cached = self._audio_cache.get(cache_key)
            if cached is not None:
                self._audio_cache.move_to_end(cache_key)
                yield cached
                return

        is_hi = is_devanagari(clean)
        fallback_list = ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural") if is_hi else MULTILINGUAL_MALE_FALLBACKS
        candidates = [target_voice]
        for alt in fallback_list:
            if alt not in candidates:
                candidates.append(alt)

        for cand in candidates:
            buf = bytearray()
            try:
                comm = edge_tts.Communicate(text=clean, voice=cand, rate=target_rate, pitch=target_pitch)
                async for chunk in comm.stream():
                    if chunk.get("type") == "audio":
                        data = chunk.get("data")
                        if data:
                            buf.extend(data)
                            yield data
                if buf:
                    with self._cache_lock:
                        self._audio_cache[cache_key] = bytes(buf)
                        if len(self._audio_cache) > 128:
                            self._audio_cache.popitem(last=False)
                    return
            except Exception as e:
                logger.warning(f"stream_edge_mp3 ({cand}) failed: {e}")
                if buf:
                    return

    def synthesize_mp3_bytes(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
    ) -> Optional[bytes]:
        """
        Synthesizes speech into an in-memory MP3 buffer with inflight deduplication
        so simultaneous prefetch() + speak() share ONE single Edge TTS call.
        """
        clean = clean_text_for_speech(text)
        if not clean:
            return None

        target_voice = self.select_voice(clean, voice_override=voice)
        target_rate = (rate or self.rate).strip()
        target_pitch = (pitch or self.pitch).strip()
        cache_key = f"{target_voice}|{target_rate}|{target_pitch}|{clean}"

        wait_evt: Optional[threading.Event] = None
        is_owner = False
        with self._cache_lock:
            cached = self._audio_cache.get(cache_key)
            if cached is not None:
                self._audio_cache.move_to_end(cache_key)
                return cached
            existing_evt = self._inflight.get(cache_key)
            if existing_evt is not None:
                wait_evt = existing_evt
            else:
                wait_evt = threading.Event()
                self._inflight[cache_key] = wait_evt
                is_owner = True

        if not is_owner:
            # Share the inflight synthesis result instead of launching a duplicate WebSocket
            wait_evt.wait(timeout=22.0)
            with self._cache_lock:
                cached = self._audio_cache.get(cache_key)
                if cached is not None:
                    self._audio_cache.move_to_end(cache_key)
                return cached

        raw: Optional[bytes] = None
        try:
            # 1. Primary: Microsoft Edge Neural Voice (fluent, fast, zero-key; Hindi-safe fallback chain)
            if EDGE_TTS_OK and self._voice_mode != "offline":
                fallback_list = ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural") if is_devanagari(clean) else MULTILINGUAL_MALE_FALLBACKS
                candidates = [target_voice]
                for alt in fallback_list:
                    if alt not in candidates:
                        candidates.append(alt)
                for cand in candidates:
                    try:
                        raw = _run_edge_tts_sync(clean, cand, target_rate, target_pitch)
                        if raw:
                            raw = apply_jarvis_cinema_polish(raw)
                            break
                    except Exception as e:
                        logger.warning(f"edge-tts ({cand}) synthesis failed: {e}")

            # 2. Offline MALE Fallback: Windows SAPI5 (Microsoft David Desktop) -> MP3 bytes
            if not raw and self._sapi_engine and not is_devanagari(clean):
                raw = self._synthesize_sapi_mp3_bytes(clean)

            # 3. Last-resort Hindi-only fallback if Devanagari and Edge TTS failed
            if not raw and GTTS_OK and is_devanagari(clean) and self._voice_mode != "offline":
                try:
                    tts = gTTS(text=clean, lang="hi", tld="co.in")
                    fp = io.BytesIO()
                    tts.write_to_fp(fp)
                    raw = fp.getvalue()
                except Exception as e:
                    logger.debug(f"gTTS Hindi fallback exception: {e}")

            if raw:
                with self._cache_lock:
                    self._audio_cache[cache_key] = raw
                    if len(self._audio_cache) > 128:
                        self._audio_cache.popitem(last=False)
            return raw
        finally:
            with self._cache_lock:
                self._inflight.pop(cache_key, None)
            wait_evt.set()

    def _synthesize_sapi_mp3_bytes(self, clean: str) -> Optional[bytes]:
        """Renders offline MALE Windows SAPI5 speech to MP3 bytes via bundled ffmpeg."""
        if not self._sapi_engine:
            return None
        import subprocess
        import tempfile
        wav_path = ""
        try:
            import imageio_ffmpeg
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                wav_path = tf.name
            with self._lock:
                self._sapi_engine.save_to_file(clean, wav_path)
                self._sapi_engine.runAndWait()
            if not os.path.exists(wav_path) or os.path.getsize(wav_path) < 100:
                return None
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            proc = subprocess.run(
                [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-i", wav_path, "-f", "mp3", "-b:a", "96k", "pipe:1"],
                capture_output=True,
                timeout=15,
            )
            return proc.stdout if proc.returncode == 0 and proc.stdout else None
        except Exception as e:
            logger.debug(f"Offline SAPI5 MP3 fallback failed: {e}")
            return None
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

    def prefetch(self, text: str) -> None:
        """Pre-synthesizes a queued sentence in a background thread to eliminate voice gaps."""
        clean = clean_text_for_speech(text)
        if not clean or (not EDGE_TTS_OK and not GTTS_OK) or self._voice_mode == "fast":
            return
        threading.Thread(target=self.synthesize_mp3_bytes, args=(clean,), daemon=True).start()

    def decode_mp3_to_pcm(
        self,
        mp3_bytes: bytes,
        target_rate: int = 16000,
        target_channels: int = 1,
    ) -> Optional[Any]:
        """Decodes in-memory MP3 bytes to float32 NumPy PCM via bundled ffmpeg."""
        if not mp3_bytes:
            return None
        try:
            import subprocess
            import numpy as np
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-f", "f32le", "-acodec", "pcm_f32le",
                "-ar", str(int(target_rate)),
                "-ac", str(int(target_channels)),
                "pipe:1",
            ]
            proc = subprocess.run(cmd, input=mp3_bytes, capture_output=True, timeout=15)
            if proc.returncode != 0 or not proc.stdout:
                return None
            pcm = np.frombuffer(proc.stdout, dtype=np.float32)
            if target_channels > 1:
                pcm = pcm.reshape(-1, target_channels)
            return pcm
        except Exception as e:
            logger.debug(f"FFmpeg in-memory MP3 decode error: {e}")
            return None

    def speak_to_device(
        self,
        text: str,
        device_index: Optional[int] = None,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Plays synthesized J.A.R.V.I.S. speech directly into a specific Windows output device."""
        clean = clean_text_for_speech(text)
        if not clean:
            return False

        if device_index is None:
            self.speak(clean, on_start=on_start, on_end=on_end)
            return True

        with self._lock:
            self._is_speaking = True
            if on_start:
                try:
                    on_start()
                except Exception:
                    pass

            ok = False
            try:
                import sounddevice as sd

                dev_info = sd.query_devices(int(device_index))
                out_ch = max(1, min(2, int(dev_info.get("max_output_channels", 1))))
                target_sr = int(dev_info.get("default_samplerate", 16000) or 16000)

                mp3_bytes = self.synthesize_mp3_bytes(clean)
                if mp3_bytes:
                    pcm = self.decode_mp3_to_pcm(mp3_bytes, target_rate=target_sr, target_channels=out_ch)
                    if pcm is not None and len(pcm) > 0:
                        sd.play(pcm, samplerate=target_sr, device=int(device_index), blocking=True)
                        ok = True
            except Exception as e:
                logger.warning(f"speak_to_device({device_index}) failed: {e}")

            self._is_speaking = False
            if on_end:
                try:
                    on_end()
                except Exception:
                    pass
            return ok

    @staticmethod
    def _split_into_chunks(text: str) -> list:
        """Splits overly long paragraphs at sentence boundaries for fallback TTS."""
        parts = re.split(r'(?<=[।.!?])\s+', text)
        chunks = [p.strip() for p in parts if p.strip()]
        return chunks if chunks else [text]

    def _play_mp3_bytes(self, mp3_bytes: bytes) -> None:
        """Plays a raw MP3 buffer through pygame.mixer with brisk 20ms flush and barge-in support."""
        if self._interrupt_event.is_set():
            return
        fp = io.BytesIO(mp3_bytes)
        pygame.mixer.music.load(fp)
        pygame.mixer.music.set_volume(1.0)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if self._interrupt_event.is_set():
                pygame.mixer.music.stop()
                return
            time.sleep(0.01)
        time.sleep(0.02)

    def speak(
        self,
        text: str,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
        blocking: bool = True,
        **kwargs: Any,
    ):
        """Speaks text in fast, fluent male British J.A.R.V.I.S. voice."""
        if not blocking:
            threading.Thread(
                target=self._speak_internal,
                args=(text, on_start, on_end),
                daemon=True,
            ).start()
            return
        self._speak_internal(text, on_start, on_end)

    def _speak_internal(
        self,
        text: str,
        on_start: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
    ):
        clean = clean_text_for_speech(text)
        if not clean:
            return

        with self._lock:
            self._is_speaking = True
            if on_start:
                try:
                    on_start()
                except Exception:
                    pass

            spoke_successfully = False

            # 1. Primary: Continuous fluent Edge Neural MALE Audio (smooth prosody, no gaps)
            if self._voice_mode not in ("fast", "offline") and (EDGE_TTS_OK or GTTS_OK) and self._mixer_initialized:
                try:
                    if EDGE_TTS_OK and len(clean) <= 1200:
                        raw = self.synthesize_mp3_bytes(clean)
                        if raw:
                            self._play_mp3_bytes(raw)
                            spoke_successfully = True
                    else:
                        chunks = self._split_into_chunks(clean)
                        segs = [r for c in chunks if (r := self.synthesize_mp3_bytes(c))]
                        if segs:
                            for seg in segs:
                                self._play_mp3_bytes(seg)
                            spoke_successfully = True
                except Exception as e:
                    logger.debug(f"Neural playback failed ({e}), falling back to offline SAPI5.")

            # 2. Offline Fallback: Fast Male Windows SAPI5 via pyttsx3
            if not spoke_successfully and self._sapi_engine:
                try:
                    self._sapi_engine.say(clean)
                    self._sapi_engine.runAndWait()
                    spoke_successfully = True
                except Exception as e:
                    logger.debug(f"pyttsx3 playback failed: {e}")

            self._is_speaking = False
            if on_end:
                try:
                    on_end()
                except Exception:
                    pass

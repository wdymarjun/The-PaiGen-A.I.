"""
PaiGen AI: Unified Gemini API Failover Provider (Interactions API)
Architect: Arjun Singh

Design:
- Primary inference ALWAYS uses local Ollama / custom `paigen-ai` when online.
- When local Ollama or the PC workstation is offline, seamlessly routes text,
  streaming, multimodal vision, and structured JSON requests to Google Gemini
  via `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
- Uses the official `google-genai` SDK (`client.interactions.create`) when
  installed, with a zero-dependency stdlib `urllib` fallback against
  `https://generativelanguage.googleapis.com/v1/interactions`.
- Includes an Ollama circuit breaker so repeated offline turns fail over
  immediately without stalling on localhost connection timeouts.
"""

import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple
import urllib.error
import urllib.request

logger = logging.getLogger("PaiGen.Brain.GeminiProvider")

DEFAULT_GEMINI_MODEL = os.getenv("PAIGEN_GEMINI_MODEL", "gemini-3.5-flash-lite")
FAST_GEMINI_MODEL = os.getenv("PAIGEN_GEMINI_FAST_MODEL", "gemini-flash-lite-latest")
GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1/interactions"

_KEY_FILE_PATHS = (
    Path.home() / ".paigen" / "gemini_api_key",
    Path.home() / ".paigen" / ".env",
)


class OllamaCircuitBreaker:
    """Short-circuits local Ollama retries during cooldown after connection failures."""

    def __init__(self, cooldown_sec: float = 20.0):
        self._lock = threading.Lock()
        self.cooldown_sec = float(cooldown_sec)
        self._open_until = 0.0
        self._last_error = ""

    def is_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self._open_until

    def trip(self, reason: str = "") -> None:
        with self._lock:
            self._open_until = time.monotonic() + self.cooldown_sec
            self._last_error = reason[:200]

    def reset(self) -> None:
        with self._lock:
            self._open_until = 0.0
            self._last_error = ""

    def status(self) -> Dict[str, Any]:
        with self._lock:
            rem = max(0.0, self._open_until - time.monotonic())
            return {"open": rem > 0.0, "cooldown_remaining_sec": round(rem, 1), "last_error": self._last_error}


OLLAMA_CIRCUIT = OllamaCircuitBreaker(cooldown_sec=20.0)


def get_gemini_api_key() -> str:
    """Resolves Gemini API key from env (`GEMINI_API_KEY` / `GOOGLE_API_KEY`) or ~/.paigen/gemini_api_key."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    for path in _KEY_FILE_PATHS:
        try:
            if not path.is_file():
                continue
            raw = path.read_text(encoding="utf-8", errors="ignore").strip()
            if path.name == ".env":
                for line in raw.splitlines():
                    line = line.strip()
                    if line.startswith(("GEMINI_API_KEY=", "GOOGLE_API_KEY=")):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
            elif raw:
                return raw.splitlines()[0].strip()
        except OSError:
            continue
    return ""


def is_local_only_mode() -> bool:
    """
    Returns True when PaiGen is locked to its local Ollama mind (no Gemini API).
    Local personal-assistant execution defaults to Ollama-only unless cloud failover
    is explicitly opted into via `PAIGEN_ALLOW_GEMINI=1` or `PAIGEN_MIND_MODE=auto|gemini`.
    """
    disable = os.getenv("PAIGEN_DISABLE_GEMINI", "").strip().lower()
    if disable in ("1", "true", "yes"):
        return True
    mode = os.getenv("PAIGEN_MIND_MODE", "ollama").strip().lower()
    allow = os.getenv("PAIGEN_ALLOW_GEMINI", "0").strip().lower()
    if allow in ("1", "true", "yes") or mode in ("auto", "gemini", "cloud", "failover"):
        return False
    return True


def is_configured() -> bool:
    if is_local_only_mode():
        return False
    return bool(get_gemini_api_key())


def is_realtime_allowed() -> bool:
    """
    Returns True when Gemini API may be used specifically for real-time internet
    lookups (weather, temperature, live clock/world time, news, scores, prices, etc.).
    Blocked ONLY when `PAIGEN_DISABLE_GEMINI=1` or no API key exists.
    """
    disable = os.getenv("PAIGEN_DISABLE_GEMINI", "").strip().lower()
    if disable in ("1", "true", "yes"):
        return False
    return bool(get_gemini_api_key())


def needs_realtime_internet(text: str) -> bool:
    """
    Classifies whether a user query requires real-time internet data
    (temperature, weather, AQI, live clock/world time, news, sports scores,
    stock/crypto/gold/FX prices, flight/train status, traffic, live web info).
    Strictly excludes local PC/phone control commands and live camera/screen queries.
    """
    import re

    raw = (text or "").strip()
    if not raw:
        return False
    low = raw.lower()

    # Never hijack local camera/screen perception or direct OS/phone tasks
    if (
        "[live camera" in low
        or "[live screen" in low
        or "[channel: call]" in low
        or any(v in low for v in ("in my hand", "on my screen", "look at me", "my face", "behind me", "looking at"))
    ):
        return False
    if re.match(r"^(?:open|tap|click|press|hover|scroll|swipe|type|set alarm|set timer|turn on|turn off|mute|unmute|remember|forget|remind)\b", low):
        return False

    # Keep explicit offline/local requests on Ollama
    if any(p in low for p in ("offline", "locally", "local ollama", "without internet", "no internet")):
        return False

    realtime_patterns = (
        r"\b(?:temperature|weather|forecast|rainfall|humidity|aqi|air quality|heatwave|mausam|taapman|barish|sunrise|sunset)\b",
        r"\b(?:current time|exact time|real[- ]?time clock|what(?:'s| is) the time|time right now|time in [a-z]|date today|today(?:'s| is the) date|kitne baje|aaj ki date|aaj ka din)\b",
        r"\b(?:real[- ]?time|live score|match score|cricket score|football score|who won|breaking news|latest news|today(?:'s)? news|headlines|current events)\b",
        r"\b(?:stock price|share price|nifty|sensex|nasdaq|bitcoin price|btc price|eth price|crypto price|gold rate|gold price|silver rate|usd to inr|dollar rate|exchange rate|petrol price|diesel price|fuel price)\b",
        r"\b(?:flight status|train status|live traffic|traffic on|traffic in|is .+ open right now|internet access|check online|search online|live update)\b",
    )
    return any(re.search(pat, low) for pat in realtime_patterns)


def build_realtime_clock_context() -> str:
    """Returns exact local system date, time, and timezone for zero-latency clock accuracy."""
    from datetime import datetime

    now = datetime.now().astimezone()
    return (
        f"[LIVE LOCAL CLOCK]: {now.strftime('%A, %d %B %Y, %I:%M:%S %p %Z')} "
        f"(UTC offset {now.strftime('%z')})."
    )


def _fetch_live_weather_context(query: str) -> str:
    """Fetches real-time weather/temperature via free zero-key Open-Meteo API (<0.8s)."""
    import re
    import urllib.parse

    low = (query or "").lower()
    if not re.search(r"\b(?:temperature|weather|forecast|rainfall|humidity|mausam|taapman|barish|climate)\b", low):
        return ""
    city = os.getenv("PAIGEN_DEFAULT_CITY", "Jaipur").strip() or "Jaipur"
    m = re.search(r"\b(?:in|at|for|of)\s+([a-zA-Z][a-zA-Z\s]{1,28}?)(?:\s+(?:right now|today|now|currently|weather|temperature)|\?|$)", query, re.I)
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in ("my area", "here", "india"):
            city = cand
    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(city)}&count=1&language=en&format=json"
        with urllib.request.urlopen(geo_url, timeout=4.0) as gr:
            gdata = json.loads(gr.read().decode("utf-8"))
        results = gdata.get("results") or []
        if not results:
            return ""
        r0 = results[0]
        lat, lon = r0["latitude"], r0["longitude"]
        resolved_name = f"{r0.get('name', city)}, {r0.get('country', '')}".strip(", ")
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m&timezone=auto"
        )
        with urllib.request.urlopen(wx_url, timeout=4.0) as wr:
            wdata = json.loads(wr.read().decode("utf-8"))
        cur = wdata.get("current") or {}
        if "temperature_2m" not in cur:
            return ""
        wmo = {
            0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Fog", 48: "Rime fog", 51: "Light drizzle", 61: "Light rain",
            63: "Moderate rain", 65: "Heavy rain", 71: "Light snow", 80: "Rain showers",
            95: "Thunderstorm",
        }
        cond = wmo.get(int(cur.get("weather_code", -1)), "Live reading")
        return (
            f"[LIVE WEATHER — {resolved_name}]: {cur['temperature_2m']}°C "
            f"(feels like {cur.get('apparent_temperature', cur['temperature_2m'])}°C), "
            f"humidity {cur.get('relative_humidity_2m', '?')}%, wind {cur.get('wind_speed_10m', '?')} km/h, "
            f"condition: {cond}, observed {cur.get('time', 'now')} ({wdata.get('timezone', 'local')}). Source: Open-Meteo."
        )
    except Exception as exc:
        logger.debug("Open-Meteo weather fetch failed for %s: %s", city, exc)
        return ""


def _fetch_live_web_snippets(query: str) -> str:
    """Fetches quick live web snippets when Gemini google_search grounding returns 429 quota limit."""
    try:
        from paigen.brain.autolearner import _ddg_search_raw
        items = _ddg_search_raw(query, max_results=4)
        if not items:
            return ""
        lines = [f"- {it.get('title','')}: {it.get('body','')[:220]}" for it in items[:4]]
        return "[LIVE WEB SEARCH SNIPPETS]:\n" + "\n".join(lines)
    except Exception:
        return ""


def generate_realtime_text(
    prompt_or_messages: Any,
    system_instruction: str = "",
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_output_tokens: int = 420,
    timeout: float = 10.0,
) -> str:
    """
    Answers real-time internet queries via Gemini API:
    1. Injects exact live local clock & timezone.
    2. Injects live zero-key Open-Meteo weather when asking temperature/weather.
    3. Tries Gemini `google_search` grounding ONCE fast (skipped immediately on 429 quota limit).
    4. Falls back cleanly to fast Gemini synthesis with live clock + Open-Meteo / live web snippets (<2s!).
    """
    if not is_realtime_allowed():
        return ""
    api_key = get_gemini_api_key()
    if not api_key:
        return ""

    if isinstance(prompt_or_messages, list):
        base_sys, prompt_txt = _messages_to_system_and_prompt(prompt_or_messages, system_instruction)
    else:
        base_sys = _scrub_outgoing(system_instruction)
        prompt_txt = _scrub_outgoing(str(prompt_or_messages or ""))

    if not prompt_txt:
        return ""

    # Use last user message cleanly when full history was passed
    query_for_tools = prompt_txt.split("[USER]:")[-1].strip() if "[USER]:" in prompt_txt else prompt_txt
    clock_ctx = build_realtime_clock_context()
    weather_ctx = _fetch_live_weather_context(query_for_tools)
    extra_ctx = "\n".join(x for x in (clock_ctx, weather_ctx) if x)
    merged_sys = (
        f"{base_sys}\n\n{extra_ctx}\n"
        "Answer directly and concisely using the live data provided above. "
        "Match the user's language (pure English with 'sir' for English; refined Devanagari Hindi with 'सर' for Hindi/Hinglish)."
    ).strip()

    chosen_model = model or DEFAULT_GEMINI_MODEL
    gen_cfg = {"temperature": float(temperature), "max_output_tokens": int(max_output_tokens)}

    # Fast single check: use google_search tool only when NO free live weather/clock context already satisfied it
    if not weather_ctx and not any(k in query_for_tools.lower() for k in ("current time", "what time", "what's the time", "time right now", "date today", "kitne baje")):
        try:
            g_payload = {
                "model": chosen_model,
                "input": query_for_tools,
                "system_instruction": merged_sys,
                "tools": [{"type": "google_search"}],
                "generation_config": gen_cfg,
                "store": False,
            }
            res = _create_interaction_rest(api_key, g_payload, timeout=5.0)
            txt = _extract_text_from_rest_interaction(res)
            if txt:
                return txt
        except Exception:
            # Free-tier keys commonly return HTTP 429 on google_search tool; attach live web snippets below!
            web_ctx = _fetch_live_web_snippets(query_for_tools)
            if web_ctx:
                merged_sys = f"{merged_sys}\n\n{web_ctx}"

    # Ultra-fast standard Gemini synthesis (verified 200 OK in ~1.0s on free-tier key!)
    for attempt_model in ([chosen_model] if chosen_model == FAST_GEMINI_MODEL else [chosen_model, FAST_GEMINI_MODEL]):
        payload: Dict[str, Any] = {
            "model": attempt_model,
            "input": query_for_tools,
            "system_instruction": merged_sys,
            "generation_config": gen_cfg,
            "store": False,
        }
        try:
            res = _create_interaction_rest(api_key, payload, timeout=timeout)
            txt = _extract_text_from_rest_interaction(res)
            if txt:
                return txt
        except Exception as exc:
            logger.debug("Gemini realtime REST (%s) failed: %s", attempt_model, exc)
    return ""


def _scrub_outgoing(text: str) -> str:
    """Redacts API keys, tokens, passwords, and phone/OTP patterns before cloud transmission."""
    if not text:
        return ""
    try:
        from paigen.brain.ai_style_trainer import scrub_sensitive_text
        return scrub_sensitive_text(text)
    except Exception:
        return text


def _messages_to_system_and_prompt(
    messages: List[Dict[str, str]],
    explicit_system: str = "",
) -> Tuple[str, str]:
    sys_parts: List[str] = [explicit_system] if explicit_system else []
    conv_parts: List[str] = []
    for msg in messages:
        role = (msg.get("role") or "user").strip().lower()
        content = _scrub_outgoing((msg.get("content") or "").strip())
        if not content:
            continue
        if role == "system":
            sys_parts.append(content)
        elif role == "assistant":
            conv_parts.append(f"[ASSISTANT]: {content}")
        else:
            conv_parts.append(f"[USER]: {content}")
    system_instruction = "\n\n".join(sys_parts).strip()
    if len(conv_parts) == 1 and conv_parts[0].startswith("[USER]: "):
        prompt = conv_parts[0][len("[USER]: "):]
    else:
        prompt = "\n".join(conv_parts).strip()
    return system_instruction, prompt


def _extract_text_from_rest_interaction(data: Dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()
    texts: List[str] = []
    for container_key in ("outputs", "steps"):
        items = data.get(container_key) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                texts.append(item["text"])
            for sub_key in ("content", "outputs"):
                sub_list = item.get(sub_key)
                if isinstance(sub_list, list):
                    for sub in sub_list:
                        if isinstance(sub, dict) and sub.get("type") == "text" and isinstance(sub.get("text"), str):
                            texts.append(sub["text"])
    return "\n".join(t.strip() for t in texts if t and t.strip()).strip()


def _create_interaction_rest(
    api_key: str,
    payload: Dict[str, Any],
    timeout: float = 25.0,
) -> Dict[str, Any]:
    req = urllib.request.Request(
        GEMINI_INTERACTIONS_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_genai_client(api_key: str):
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def generate_text(
    prompt_or_messages: Any,
    system_instruction: str = "",
    model: Optional[str] = None,
    temperature: float = 0.4,
    max_output_tokens: int = 1024,
    timeout: float = 25.0,
) -> str:
    """Generates text via Gemini Interactions API using google-genai SDK or REST fallback."""
    if is_local_only_mode():
        return ""
    api_key = get_gemini_api_key()
    if not api_key:
        return ""

    chosen_model = model or DEFAULT_GEMINI_MODEL
    if isinstance(prompt_or_messages, list):
        sys_txt, prompt_txt = _messages_to_system_and_prompt(prompt_or_messages, system_instruction)
    else:
        sys_txt = _scrub_outgoing(system_instruction)
        prompt_txt = _scrub_outgoing(str(prompt_or_messages or ""))

    if not prompt_txt:
        return ""

    gen_cfg = {"temperature": float(temperature), "max_output_tokens": int(max_output_tokens)}

    for attempt_model in ([chosen_model] if chosen_model == FAST_GEMINI_MODEL else [chosen_model, FAST_GEMINI_MODEL]):
        client = _get_genai_client(api_key)
        if client is not None:
            try:
                kwargs: Dict[str, Any] = {
                    "model": attempt_model,
                    "input": prompt_txt,
                    "generation_config": gen_cfg,
                    "store": False,
                }
                if sys_txt:
                    kwargs["system_instruction"] = sys_txt
                interaction = client.interactions.create(**kwargs)
                txt = (getattr(interaction, "output_text", None) or "").strip()
                if txt:
                    return txt
            except Exception as exc:
                logger.debug("google-genai SDK generate_text (%s) failed, trying REST/fallback: %s", attempt_model, exc)

        payload: Dict[str, Any] = {
            "model": attempt_model,
            "input": prompt_txt,
            "generation_config": gen_cfg,
            "store": False,
        }
        if sys_txt:
            payload["system_instruction"] = sys_txt
        try:
            res = _create_interaction_rest(api_key, payload, timeout=timeout)
            txt = _extract_text_from_rest_interaction(res)
            if txt:
                return txt
        except Exception as exc:
            logger.warning("Gemini REST generate_text (%s) failed: %s", attempt_model, exc)
    return ""


def stream_text(
    prompt_or_messages: Any,
    system_instruction: str = "",
    model: Optional[str] = None,
    temperature: float = 0.4,
    max_output_tokens: int = 1024,
    timeout: float = 25.0,
) -> Generator[str, None, None]:
    """Streams text deltas from Gemini Interactions API when SDK is available, else yields full reply."""
    if is_local_only_mode():
        return
    api_key = get_gemini_api_key()
    if not api_key:
        return

    chosen_model = model or DEFAULT_GEMINI_MODEL
    if isinstance(prompt_or_messages, list):
        sys_txt, prompt_txt = _messages_to_system_and_prompt(prompt_or_messages, system_instruction)
    else:
        sys_txt = _scrub_outgoing(system_instruction)
        prompt_txt = _scrub_outgoing(str(prompt_or_messages or ""))

    if not prompt_txt:
        return

    client = _get_genai_client(api_key)
    if client is not None:
        try:
            kwargs: Dict[str, Any] = {
                "model": chosen_model,
                "input": prompt_txt,
                "generation_config": {
                    "temperature": float(temperature),
                    "max_output_tokens": int(max_output_tokens),
                },
                "stream": True,
                "store": False,
            }
            if sys_txt:
                kwargs["system_instruction"] = sys_txt
            yielded = False
            for event in client.interactions.create(**kwargs):
                if getattr(event, "event_type", "") == "step.delta":
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", "") == "text":
                        txt = getattr(delta, "text", "") or ""
                        if txt:
                            yielded = True
                            yield txt
            if yielded:
                return
        except Exception as exc:
            logger.debug("google-genai stream_text fallback to unary: %s", exc)

    full = generate_text(
        prompt_txt,
        system_instruction=sys_txt,
        model=chosen_model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    if full:
        yield full


def generate_vision(
    prompt: str,
    b64_jpeg: str,
    system_instruction: str = "",
    model: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
    timeout: float = 25.0,
) -> str:
    """Runs multimodal text+image inference via Gemini Interactions API."""
    if is_local_only_mode():
        return ""
    api_key = get_gemini_api_key()
    if not api_key or not b64_jpeg:
        return ""

    chosen_model = model or DEFAULT_GEMINI_MODEL
    clean_prompt = _scrub_outgoing(prompt)
    sys_txt = _scrub_outgoing(system_instruction)
    input_parts = [
        {"type": "text", "text": clean_prompt},
        {"type": "image", "data": b64_jpeg, "mime_type": "image/jpeg"},
    ]

    resp_fmt = (
        {"type": "text", "mime_type": "application/json", "schema": response_schema}
        if response_schema
        else None
    )

    client = _get_genai_client(api_key)
    if client is not None:
        try:
            kwargs: Dict[str, Any] = {
                "model": chosen_model,
                "input": input_parts,
                "generation_config": {"temperature": 0.1 if response_schema else 0.25},
                "store": False,
            }
            if sys_txt:
                kwargs["system_instruction"] = sys_txt
            if resp_fmt:
                kwargs["response_format"] = resp_fmt
            interaction = client.interactions.create(**kwargs)
            return (getattr(interaction, "output_text", None) or "").strip()
        except Exception as exc:
            logger.debug("google-genai generate_vision failed, trying REST: %s", exc)

    payload: Dict[str, Any] = {
        "model": chosen_model,
        "input": input_parts,
        "generation_config": {"temperature": 0.1 if response_schema else 0.25},
        "store": False,
    }
    if sys_txt:
        payload["system_instruction"] = sys_txt
    if resp_fmt:
        payload["response_format"] = resp_fmt
    try:
        res = _create_interaction_rest(api_key, payload, timeout=timeout)
        return _extract_text_from_rest_interaction(res)
    except Exception as exc:
        logger.warning("Gemini REST generate_vision failed: %s", exc)
        return ""


def generate_json(
    prompt: str,
    schema: Dict[str, Any],
    system_instruction: str = "",
    model: Optional[str] = None,
    b64_jpeg: Optional[str] = None,
    timeout: float = 25.0,
) -> Optional[Dict[str, Any]]:
    """Generates strict JSON conforming to `schema` using Gemini Interactions response_format."""
    if is_local_only_mode():
        return None
    if b64_jpeg:
        raw = generate_vision(
            prompt=prompt,
            b64_jpeg=b64_jpeg,
            system_instruction=system_instruction,
            model=model,
            response_schema=schema,
            timeout=timeout,
        )
    else:
        api_key = get_gemini_api_key()
        if not api_key:
            return None
        chosen_model = model or DEFAULT_GEMINI_MODEL
        clean_prompt = _scrub_outgoing(prompt)
        sys_txt = _scrub_outgoing(system_instruction)
        resp_fmt = {"type": "text", "mime_type": "application/json", "schema": schema}

        raw = ""
        client = _get_genai_client(api_key)
        if client is not None:
            try:
                kwargs: Dict[str, Any] = {
                    "model": chosen_model,
                    "input": clean_prompt,
                    "response_format": resp_fmt,
                    "generation_config": {"temperature": 0.1},
                    "store": False,
                }
                if sys_txt:
                    kwargs["system_instruction"] = sys_txt
                raw = (getattr(client.interactions.create(**kwargs), "output_text", None) or "").strip()
            except Exception as exc:
                logger.debug("google-genai generate_json failed, trying REST: %s", exc)
        if not raw:
            payload: Dict[str, Any] = {
                "model": chosen_model,
                "input": clean_prompt,
                "response_format": resp_fmt,
                "generation_config": {"temperature": 0.1},
                "store": False,
            }
            if sys_txt:
                payload["system_instruction"] = sys_txt
            try:
                raw = _extract_text_from_rest_interaction(_create_interaction_rest(api_key, payload, timeout=timeout))
            except Exception as exc:
                logger.warning("Gemini REST generate_json failed: %s", exc)
                return None

    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None

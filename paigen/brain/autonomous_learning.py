"""
Consent-gated autonomous research orchestration for PaiGen.

This controller may retrieve facts and quarantine provenance-backed samples.
It never opens camera/microphone hardware, moves the cursor, or applies model
upgrades by itself.
"""

from dataclasses import dataclass
import json
import logging
import os
import threading
import urllib.request
from typing import Dict, List, Optional

from paigen.brain.autolearner import memory_commit, wiki_fetch, web_search


logger = logging.getLogger("PaiGen.Brain.AutonomousLearning")


def _env_flag(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class LearningConsent:
    enabled: bool
    camera: bool
    microphone: bool
    desktop: bool
    external_ai: bool
    model_upgrade: bool

    @classmethod
    def from_environment(cls) -> "LearningConsent":
        return cls(
            enabled=_env_flag("PAIGEN_AUTONOMOUS_LEARNING"),
            camera=_env_flag("PAIGEN_AUTONOMOUS_CAMERA"),
            microphone=_env_flag("PAIGEN_AUTONOMOUS_MIC"),
            desktop=_env_flag("PAIGEN_AUTONOMOUS_DESKTOP"),
            external_ai=_env_flag("PAIGEN_AUTONOMOUS_EXTERNAL_AI"),
            model_upgrade=_env_flag("PAIGEN_AUTO_UPGRADE_APPROVED"),
        )

    def validate(self) -> Optional[str]:
        if not self.enabled:
            return "Autonomous learning is disabled. Set PAIGEN_AUTONOMOUS_LEARNING=1 to opt in."
        if self.camera and not _env_flag("PAIGEN_CAMERA_ENABLED"):
            return "Camera sensing requires PAIGEN_CAMERA_ENABLED=1."
        if self.microphone and not _env_flag("PAIGEN_MIC_ENABLED"):
            return "Microphone sensing requires PAIGEN_MIC_ENABLED=1."
        if self.model_upgrade:
            return "Automatic model upgrades are prohibited; generate and review patches only."
        return None


class AutonomousLearningController:
    """Runs bounded research cycles and records verified knowledge."""

    def __init__(self, consent: Optional[LearningConsent] = None):
        self.consent = consent or LearningConsent.from_environment()
        self._lock = threading.RLock()
        self._active = False
        self._stop_event = threading.Event()
        self._last_result: Dict[str, object] = {"status": "idle"}

    def status(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._last_result)

    def stop(self) -> Dict[str, object]:
        self._stop_event.set()
        self._active = False
        self._last_result = {"status": "stopped"}
        return dict(self._last_result)

    @staticmethod
    def _provider_answer(provider: str, prompt: str) -> str:
        if provider == "gemini":
            try:
                from paigen.brain.gemini_provider import generate_text

                return generate_text(prompt, system_instruction="Answer concisely and cite only known facts.", temperature=0.2)
            except Exception as exc:
                logger.debug("Gemini comparison failed: %s", exc)
        if provider == "openai":
            key = os.getenv("OPENAI_API_KEY", "").strip()
            if not key:
                return ""
            try:
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=json.dumps({
                        "model": os.getenv("PAIGEN_OPENAI_MODEL", "gpt-4o-mini"),
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                    }).encode("utf-8"),
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                logger.debug("OpenAI comparison failed: %s", exc)
        if provider == "anthropic":
            key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            if not key:
                return ""
            try:
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=json.dumps({
                        "model": os.getenv("PAIGEN_ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
                        "max_tokens": 500,
                        "messages": [{"role": "user", "content": prompt}],
                    }).encode("utf-8"),
                    headers={
                        "x-api-key": key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as response:
                    data = json.loads(response.read().decode("utf-8"))
                parts = [item.get("text", "") for item in data.get("content", []) if item.get("type") == "text"]
                return "\n".join(parts).strip()
            except Exception as exc:
                logger.debug("Anthropic comparison failed: %s", exc)
        return ""

    def research_once(self, topic: str) -> Dict[str, object]:
        problem = self.consent.validate()
        if problem:
            return {"status": "blocked", "reason": problem}

        clean_topic = (topic or "").strip()
        if not clean_topic:
            return {"status": "blocked", "reason": "A research topic is required."}

        prompt = (
            f"Explain the established facts, uncertainty, and verifiable caveats about: {clean_topic}. "
            "Do not invent citations."
        )
        canonical = wiki_fetch(clean_topic, sentences=5)
        live_results = web_search(clean_topic, max_results=4)

        answers: Dict[str, str] = {}
        if self.consent.external_ai:
            for provider in ("gemini", "openai", "anthropic"):
                answer = self._provider_answer(provider, prompt)
                if answer:
                    answers[provider] = answer

        agreement_terms = {
            token.lower()
            for answer in answers.values()
            for token in answer.replace("\n", " ").split()
            if len(token) > 5
        }
        canonical_lower = canonical.lower()
        supported_terms = sum(1 for term in agreement_terms if term in canonical_lower)
        denominator = max(1, len(agreement_terms))
        grounding_score = round(supported_terms / denominator, 3)

        result: Dict[str, object] = {
            "status": "researched",
            "topic": clean_topic,
            "canonical_wikipedia": canonical,
            "live_search": live_results,
            "provider_answers": answers,
            "grounding_score": grounding_score,
            "camera_observed": False,
            "microphone_observed": False,
            "desktop_observed": False,
            "model_upgrade_attempted": False,
        }

        if grounding_score >= 0.65 and canonical and not canonical.startswith("Wikipedia lookup error"):
            result["memory_commit"] = memory_commit(
                f"{clean_topic}: {canonical}",
                source="autonomous_consensus",
                domain="general",
            )
        else:
            result["memory_commit"] = "Not committed: evidence grounding threshold was not met."

        with self._lock:
            self._last_result = result
        return result

    def run_cycles(self, topics: List[str], interval_sec: float = 900.0) -> Dict[str, object]:
        problem = self.consent.validate()
        if problem:
            return {"status": "blocked", "reason": problem}
        if not topics:
            return {"status": "blocked", "reason": "No topics provided."}

        self._active = True
        self._stop_event.clear()
        results: List[Dict[str, object]] = []
        try:
            for topic in topics:
                if self._stop_event.is_set():
                    break
                results.append(self.research_once(topic))
                if self._stop_event.wait(max(1.0, interval_sec)):
                    break
        finally:
            self._active = False

        summary: Dict[str, object] = {"status": "completed", "active": False, "cycles": len(results), "results": results}
        with self._lock:
            self._last_result = summary
        return summary

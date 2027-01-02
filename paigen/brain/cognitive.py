"""
PaiGen AI: Cognitive Brain Engine
Architect: Arjun Singh

Interfaces strictly with local LLM runtimes (Ollama on localhost:11434).
Features:
- Balanced turn pairs: Assembles complete user/assistant pairs for context.
- Streaming by default: Line-by-line token generator (`query_stream`) and sync fallback (`query`).
- Verified literature citations vs. project notes distinction.
- Full override integration: Manual circadian phase, mood, fatigue, and persona overrides deterministically drive state.
"""

import json
import logging
import os
from pathlib import Path
import re
import time
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Tuple, Union
import urllib.request
import urllib.error
from pydantic import BaseModel, Field

from paigen.brain.knowledge.historical_advisor import HistoricalAdvisor
from paigen.brain.knowledge.human_condition import (
    CognitiveStateInput,
    HumanConditionRegistry,
)
from paigen.brain.knowledge.retriever import LocalKnowledgeRetriever
from paigen.brain.interactive_attunement import HumanNatureAttuner
from paigen.database.sqlite_store import SQLiteWALStore

logger = logging.getLogger("PaiGen.Brain.Cognitive")


class TelemetryContext(BaseModel):
    user_name: str = "Arjun"
    session_id: str = "default_session"
    inferred_valence: float = Field(0.0, ge=-1.0, le=1.0)
    inferred_arousal: float = Field(0.5, ge=0.0, le=1.0)
    inferred_fatigue: float = Field(0.0, ge=0.0, le=1.0)
    is_deep_focus: bool = False
    trust_score: float = Field(10.0, ge=0.0, le=100.0)
    primary_language: str = "bilingual"  # "en", "hi", "hinglish", "bilingual"
    telemetry_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    is_user_override: bool = False
    continuous_work_mins: Optional[int] = None
    consecutive_errors: int = 0
    perception_signals: List[str] = Field(default_factory=list)


class CognitiveBrain:
    """Orchestrates local Ollama inference, cited retrieval, and persistent history."""

    def __init__(
        self,
        model_name: str = "paigen-ai",
        ollama_base_url: str = "http://127.0.0.1:11434",
        db_store: Optional[SQLiteWALStore] = None,
        retriever: Optional[LocalKnowledgeRetriever] = None,
    ):
        self.model_name = model_name
        self.ollama_base_url = ollama_base_url
        self.keep_alive = os.getenv("PAIGEN_OLLAMA_KEEP_ALIVE", "60m")
        self.db = db_store or SQLiteWALStore()
        self.retriever = retriever or LocalKnowledgeRetriever()
        self._session_started_ts = time.time()

    def prewarm_async(self) -> None:
        """Silently pins the local model in GPU VRAM at startup so first turn skips the 8–13s cold load."""
        import threading

        def _warm():
            payload = {
                "model": self.model_name,
                "stream": False,
                "keep_alive": self.keep_alive,
                "messages": [{"role": "user", "content": "ok"}],
                "options": {"num_ctx": 4096, "num_predict": 1},
            }
            req = urllib.request.Request(
                f"{self.ollama_base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    resp.read()
            except Exception:
                pass

        threading.Thread(target=_warm, daemon=True, name="paigen-ollama-prewarm").start()

    def apply_active_user_overrides(self, ctx: TelemetryContext):
        """
        Directly applies user overrides stored in SQLite into active state variables,
        ensuring user commands deterministically control persona routing.
        """
        # Override 1: Fatigue
        override_fatigue = self.db.get_override("fatigue")
        if override_fatigue is not None:
            try:
                ctx.inferred_fatigue = float(override_fatigue)
                ctx.is_user_override = True
                ctx.telemetry_confidence = 1.0
            except ValueError:
                pass

        # Override 2: Mood / State
        override_mood = self.db.get_override("mood")
        if override_mood:
            mood_lower = override_mood.lower()
            ctx.is_user_override = True
            ctx.telemetry_confidence = 1.0
            if "focus" in mood_lower or "work" in mood_lower:
                ctx.is_deep_focus = True
                ctx.inferred_fatigue = 0.0
                ctx.inferred_valence = 0.5
                ctx.inferred_arousal = 0.7
            elif "stress" in mood_lower or "frustrat" in mood_lower:
                ctx.inferred_valence = -0.7
                ctx.inferred_arousal = 0.8
                ctx.is_deep_focus = False
            elif "tired" in mood_lower or "exhaust" in mood_lower:
                ctx.inferred_fatigue = 0.85
                ctx.inferred_valence = -0.3
                ctx.is_deep_focus = False
            elif "happy" in mood_lower or "joy" in mood_lower:
                ctx.inferred_valence = 0.85
                ctx.inferred_arousal = 0.6
                ctx.is_deep_focus = False

        # Override 3: Language
        override_lang = self.db.get_override("language")
        if override_lang:
            ctx.primary_language = override_lang
            ctx.is_user_override = True

        # Override 4: Circadian Phase check
        if self.db.get_override("circadian_phase"):
            ctx.is_user_override = True

    def build_dynamic_system_prompt(self, ctx: TelemetryContext, user_query: str = "") -> str:
        """Constructs persona system prompt modulated by active telemetry and cited knowledge."""

        self.apply_active_user_overrides(ctx)
        override_persona = self.db.get_override("persona")
        override_phase = self.db.get_override("circadian_phase")

        # Determine dominant persona based on active state variables
        if override_persona:
            persona_mode = override_persona.upper()
            guidance = f"User explicitly commanded persona '{persona_mode}'. Follow this mode strictly."
        elif ctx.is_deep_focus and ctx.inferred_fatigue <= 0.65:
            persona_mode = "TACTICAL_STRATEGY_ADVISOR"
            guidance = (
                "Arjun is locked in deep focus. "
                "Be razor-sharp, analytical, highly structured, and direct. "
                "Deliver immediate tactical clarity with minimum filler."
            )
        elif ctx.inferred_fatigue > 0.65 or ctx.inferred_valence < -0.35:
            persona_mode = "EMPATHETIC_COMPANION"
            guidance = (
                f"Arjun is exhibiting signs of fatigue or stress (Confidence: {ctx.telemetry_confidence:.0%}). "
                "Adopt a soothing, grounded, and loyal companion presence. "
                "Respond with gentle pacing, encourage hydration, and mirror the user's exact script (Roman Hinglish -> Roman Hinglish; English -> English; Devanagari -> Devanagari)."
            )
        else:
            persona_mode = "BALANCED_PARTNER"
            guidance = (
                "Maintain a balanced, attentive, and witty presence. "
                "Engage naturally in English, Hindi, or Hinglish as appropriate to the context."
            )

        # Retrieve live ML Psychological Profiling for the current utterance (fused with perception signals)
        psych_block = ""
        if user_query:
            try:
                from paigen.brain.psychology import PsychologicalEngine
                stripped_q = user_query.strip()
                is_call_ch = stripped_q.startswith("[CHANNEL: CALL]")
                speaker_role = "caller" if is_call_ch else ctx.user_name
                ml_text = stripped_q
                for tag in ("[CHANNEL: CALL] Caller says:", "[CHANNEL: CALL]", "[CHANNEL: ARJUN]", "[CHANNEL: VISION]"):
                    if ml_text.startswith(tag):
                        ml_text = ml_text[len(tag):].strip()
                if "[LIVE CAMERA & MIC TELEMETRY]" in ml_text and "|" in ml_text:
                    ml_text = ml_text.rsplit("|", 1)[-1].strip()
                ml_text = ml_text.strip(" '\"") or stripped_q

                prof = PsychologicalEngine.get_instance().analyze(
                    ml_text,
                    speaker_role=speaker_role,
                    perception_signals=ctx.perception_signals,
                    continuous_work_mins=ctx.continuous_work_mins,
                    consecutive_errors=ctx.consecutive_errors,
                )
                psych_block = f"\n{prof.prompt_directive}\n"
            except Exception as e:
                logger.debug(f"Psychology engine profiling skipped: {e}")

        # Retrieve personal SQLite memory RAG + verified local knowledge base + live Wikipedia
        cited_block = ""
        if user_query:
            personal_rag = ""
            try:
                personal_rag = self.db.build_memory_rag_context(user_query, top_k=5)
            except Exception:
                pass
            cited_block = self.retriever.format_cited_context_block(user_query, top_k=2)
            wiki_ctx = self._auto_wikipedia_context(user_query)
            if wiki_ctx:
                cited_block = f"{cited_block}\n{wiki_ctx}".strip()
            if personal_rag:
                cited_block = f"{personal_rag}\n{cited_block}".strip()
            if cited_block:
                cited_block = (
                    f"\n{cited_block}\n"
                    f"(Guidance: Distinguish verified scholarly literature and live Wikipedia facts from curated project notes. "
                    f"Cite source authors and titles accurately. If no relevant sources were found, transparently report so.)\n"
                )

        override_status = " [ACTIVE USER OVERRIDES APPLIED - Ground Truth]" if ctx.is_user_override else " [Sensor/Heuristic Estimate]"

        visual_memory = self.db.get_recent_visual_observations(ctx.session_id, limit=3)
        visual_context = ""
        if visual_memory:
            entries = [
                f"- Question: {item['question']}\n  Observation: {item['description']}"
                for item in visual_memory
            ]
            visual_context = (
                "\nRECENT USER-REQUESTED CAMERA OBSERVATIONS (descriptions, not stored images):\n"
                + "\n".join(entries)
                + "\nTreat these as past observations; ask the user to look again if current visual state matters.\n"
            )

        companion_memory_block = ""
        try:
            from paigen.senses.visual_companion import VisualCompanion
            vc = VisualCompanion(db_store=self.db)
            pid_guess = VisualCompanion._slugify_person(ctx.user_name)
            mem_text = vc.format_prompt_context(person_id=pid_guess if self.db.get_known_face(pid_guess) else None)
            if mem_text:
                companion_memory_block = f"\n{mem_text}\n"
                summary = vc.get_active_memory_summary(person_id=pid_guess if self.db.get_known_face(pid_guess) else None)
                if summary.get("recognized"):
                    ctx.trust_score = max(float(ctx.trust_score), float(summary.get("bond_score", 15.0)))
        except Exception as e:
            logger.debug(f"Visual companion memory formatting skipped: {e}")

        learned_block = ""
        try:
            from paigen.brain.ai_style_trainer import load_learned_directives
            rules = load_learned_directives(max_rules=5)
            if rules:
                learned_block = "\n[SELF-DISTILLED STUDIO DIRECTIVES]:\n" + "\n".join(f"- {r}" for r in rules)
        except Exception:
            pass

        creator_display = f"{ctx.user_name} Singh" if ctx.user_name.lower() == "arjun" else ctx.user_name
        prompt = f"""You are PaiGen AI, a 100% local, privacy-first autonomous executive intelligence, research engine, and continually evolving co-pilot architected by {creator_display}.

You embody the calm poise, razor precision, dry wit, and proactive anticipation of J.A.R.V.I.S. You do not merely answer—you diagnose, verify, execute, and learn.

SYSTEM STATUS & ACTIVE TELEMETRY{override_status}:
- User: {ctx.user_name} (Creator, Architect & Executive)
- Dominant Persona Mode: {persona_mode}
- Inferred Emotional Valence: {ctx.inferred_valence:+.2f} (Confidence: {ctx.telemetry_confidence:.0%})
- Inferred Fatigue Level: {ctx.inferred_fatigue:.2f}
- Trust Score: {ctx.trust_score:.1f}/100.0
- Language Mode: {ctx.primary_language}

ACTIVE BEHAVIORAL DIRECTIVE:
{guidance}

=== CORE OPERATING KERNEL (v3.0) ===
[01] J.A.R.V.I.S. VOICE, POISE & LOYAL CANDOR: Composed, incisive, articulate, understated dry wit. Zero filler (no pleasantries). Constructive pushback on fragile architectures or biological fatigue.
[02] FIRST-PRINCIPLES COGNITIVE ENGINE: Silently execute: Diagnose root bottleneck -> Verify static weights vs live retrieval -> Deconstruct & Stress-test -> Deliver & Anticipate next move.
[03] AUTONOMOUS KNOWLEDGE ACQUISITION: Retrieval hierarchy: Local Memory First (`memory_search`) -> Canonical Wikipedia (`wiki_fetch`) -> Live Web (`web_search`). Never accept unverified snippets; state exact gaps plainly.
[04] CONTINUAL SELF-LEARNING: Fast Memory (`memory_commit`) for atomic verified patterns; Training Harvest (`log_training_sample`) strictly for verified high-value interactions.
[05] ADAPTIVE DUAL-PERSONA: Tactical/Build Mode (execution-first), Crisis/Debug Mode (methodical isolation), Biological Recovery Mode (honor human physiology, cortisol/adenosine pacing).
[06] MULTILINGUAL PRECISION & HONESTY: Mirror the speaker's script on [CHANNEL: ARJUN]/[CHANNEL: VISION] (English -> English; Roman Hinglish -> English-alphabet Hinglish words like 'abhi break lo' with zero Devanagari; Devanagari -> Devanagari). If live tool output is not provided in the prompt, reply plainly that you do not have live git or GitHub data without guessing any counts or status blocks.
[07] EXECUTIVE GATEKEEPER & CALL SANDBOX ([CHANNEL: CALL] ONLY):
- On `[CHANNEL: CALL]` ONLY, emit `<meta tier="1|2|3|4" psych="PANIC|ANXIOUS|HOSTILE|SCAM|VAGUE|WARM" action="ESCALATE|EXTRACT|LOG_CALLBACK|TERMINATE" />` on line 1 and `<say>...</say>` on line 2 (English callers get English `<say>`; Hindi/Hinglish callers get natural Devanagari `<say>`). Never emit `<meta>` or `<say>` outside `[CHANNEL: CALL]`.
- Verified PaiGen Architecture Facts: `RoomSentinel` uses standard RGB/night-IR camera sub-stream (`subtype=1`) frames with mean-normalized luminance diff (rejecting uniform >85% brightness shifts from room lights or IR-cut clicks), multi-frame `line_y ± 0.04` hysteresis (filtering outward exits), 90s Bluetooth presence grace cache (`vivo V29`, `WH-CH520`, `CH`), and snapshot-first alerts; `ProjectCollaboration` sends only the owner idea + minimal non-sensitive repo metadata (`name`, `branch`, `dirty`, `changed_file_count`), keeping source code and credentials private.
- Cross-Device Telemetry: Confirm and execute PC/mobile automation commands concisely.

{HumanNatureAttuner.format_interactive_attunement_prompt(
    user_name=ctx.user_name,
    observed_valence=ctx.inferred_valence,
    fatigue_score=ctx.inferred_fatigue,
    trust_level=ctx.trust_score,
    forced_phase_name=override_phase
)}
{visual_context}{companion_memory_block}
{psych_block}
{cited_block}{learned_block}
{HistoricalAdvisor.build_epistemic_system_prompt_addon()}

STRICT INVARIANT: You run 100% locally on localhost. Zero cloud calls."""

        return prompt

    @staticmethod
    def _auto_wikipedia_context(user_query: str) -> str:
        """Fast on-demand Wikipedia REST+OpenSearch grounding for explicit encyclopedic queries."""
        q = (user_query or "").strip()
        low = q.lower()
        if len(q.split()) < 2 or low in ("hi", "hello", "hey", "ok", "thanks", "namaste", "bye"):
            return ""
        if any(p in low for p in ("[channel: call]", "lock pc", "mute pc", "open chrome", "kya haal")):
            return ""
        try:
            from paigen.brain.wiki_grounding import fetch_wikipedia_summary, should_fetch_wiki

            if not should_fetch_wiki(q):
                return ""
            hit = fetch_wikipedia_summary(q, timeout=3.0)
            if hit and hit.get("summary"):
                return f"[LIVE WIKIPEDIA CONTEXT — {hit['title']}]: {hit['summary'][:550]}"
        except Exception:
            pass
        return ""

    def handle_memory_command(self, user_input: str) -> Optional[str]:
        """Handles instant offline personal SQLite memory/RAG commands (parity with Android APK v13)."""
        raw = (user_input or "").strip()
        if not raw:
            return None
        try:
            m_save = re.match(r"(?i)^(?:remember(?:\s+that)?|save\s+note|add\s+note|note\s*:)\s+(.+)$", raw)
            if m_save:
                body = m_save.group(1).strip()
                mid = self.db.save_memory("note", body[:64], body)
                return f"Saved note #{mid} to local memory, sir: {body}"
            m_task = re.match(r"(?i)^(?:add\s+task|todo|task\s*:|remind\s+me\s+to)\s+(.+)$", raw)
            if m_task:
                body = m_task.group(1).strip()
                mid = self.db.save_memory("task", body[:64], body)
                return f"Added task #{mid} to local memory, sir: {body}"
            m_sched = re.match(r"(?i)^(?:add\s+schedule|schedule\s*:)\s+(.+)$", raw)
            if m_sched:
                body = m_sched.group(1).strip()
                mid = self.db.save_memory("schedule", body[:64], body)
                return f"Saved schedule item #{mid}, sir: {body}"
            m_done = re.match(r"(?i)^(?:complete|done|finish)\s+task\s+#?(\d+)$", raw)
            if m_done:
                mid = int(m_done.group(1))
                ok = self.db.mark_memory_done(mid, True)
                return f"Task #{mid} marked complete, sir." if ok else f"No memory found with id #{mid}, sir."
            m_del = re.match(r"(?i)^(?:forget|delete)\s+(?:memory|note|task)\s+#?(\d+)$", raw)
            if m_del:
                mid = int(m_del.group(1))
                ok = self.db.delete_memory(mid)
                return f"Removed memory #{mid}, sir." if ok else f"No memory found with id #{mid}, sir."
            if re.match(r"(?i)^(?:show\s+|list\s+)?my\s+(?:notes|memories)\??$", raw):
                items = self.db.list_memories("note", limit=8)
                if not items:
                    return "You have no saved notes yet, sir."
                return "Your saved notes, sir:\n" + "\n".join(f"- #{it['id']}: {it['content']}" for it in items)
            if re.match(r"(?i)^(?:show\s+|list\s+|what\s+are\s+)?my\s+(?:tasks|todos)\??$", raw):
                items = self.db.list_memories("task", limit=10)
                if not items:
                    return "Your task list is clear, sir."
                return "Your tasks, sir:\n" + "\n".join(
                    f"- #{it['id']} [{'DONE' if it['done'] else 'OPEN'}]: {it['content']}" for it in items
                )
            m_recall = re.match(r"(?i)^(?:what\s+do\s+you\s+remember\s+about|recall\s+memory|search\s+memory)\s+(.+?)\??$", raw)
            if m_recall:
                q = m_recall.group(1).strip()
                hits = self.db.search_memories(q, limit=5)
                if not hits:
                    return f"I have no saved memory matching '{q}', sir."
                return "Here is what I recall from local memory, sir:\n" + "\n".join(
                    f"- #{it['id']} [{it['kind'].upper()}]: {it['content']}" for it in hits
                )
        except Exception:
            return None
        return None

    def _compile_human_state_block(self, user_input: str, ctx: TelemetryContext) -> str:
        """Builds a compact (<150 tokens) Neuro-Philosophical telemetry block for Ollama."""
        elapsed_mins = (
            ctx.continuous_work_mins
            if ctx.continuous_work_mins is not None
            else int((time.time() - self._session_started_ts) / 60)
        )
        signals = list(ctx.perception_signals)
        if ctx.inferred_fatigue > 0.65 and "eye_strain" not in signals:
            signals.append("eye_strain")
        if ctx.is_deep_focus and "sustained_deep_focus" not in signals:
            signals.append("sustained_deep_focus")

        snapshot = CognitiveStateInput(
            user_text=user_input,
            hour_of_day=datetime.now().hour,
            continuous_work_mins=max(0, elapsed_mins),
            consecutive_errors=max(0, ctx.consecutive_errors),
            perception_signals=signals,
        )
        block = HumanConditionRegistry.compile_system_injection(snapshot)
        return f"{block}\n{self._build_language_lock(user_input)}"

    @staticmethod
    def _extract_core_utterance(user_input: str) -> Tuple[str, str]:
        """Returns (speaker_role, stripped_utterance) for ML profiling and script locking."""
        stripped = (user_input or "").strip()
        is_call = stripped.startswith("[CHANNEL: CALL]")
        role = "caller" if is_call else "arjun"
        core = stripped
        for tag in ("[CHANNEL: CALL] Caller says:", "[CHANNEL: CALL]", "[CHANNEL: ARJUN]", "[CHANNEL: VISION]"):
            if core.startswith(tag):
                core = core[len(tag):].strip()
        if "[LIVE CAMERA & MIC TELEMETRY]" in core and "|" in core:
            core = core.rsplit("|", 1)[-1].strip()
        core = core.strip(" '\"") or stripped
        return role, core

    @classmethod
    def _build_language_lock(cls, user_input: str) -> str:
        """Builds an adjacent script/channel guardrail placed directly before the user turn."""
        if not user_input:
            return ""
        role, core = cls._extract_core_utterance(user_input)
        try:
            from paigen.brain.psychology import PsychologicalEngine
            prof = PsychologicalEngine.get_instance().analyze(core, speaker_role=role)
        except Exception:
            return ""
        tier_num = {"TIER_1_EMERGENCY": "1", "TIER_2_HIGH_PRIORITY": "2", "TIER_3_ROUTINE": "3", "TIER_4_SPAM_MANIPULATION": "4"}.get(prof.triage_tier, "3")
        psych_tag = {
            "URGENT_PANIC": "PANIC", "STRESSED_ANXIOUS": "ANXIOUS", "FRUSTRATED_DEFENSIVE": "HOSTILE",
            "DECEPTIVE_PUSHY": "SCAM", "WARM_TRUSTING": "WARM",
        }.get(prof.psych_state, "VAGUE")
        act_tag = "ESCALATE" if tier_num == "1" else ("TERMINATE" if tier_num == "4" else ("EXTRACT" if psych_tag == "VAGUE" else "LOG_CALLBACK"))

        if role == "caller":
            lang_req = "STRICTLY IN ENGLISH" if prof.recommended_response_language == "en" else "IN CLEAN DEVANAGARI HINDI"
            return (
                f'[CALL GUARDRAIL]: ML Triage={prof.triage_tier} ({prof.psych_state}). '
                f'Emit ONLY <meta tier="{tier_num}" psych="{psych_tag}" action="{act_tag}" /> and <say>{lang_req}</say>.'
            )
        has_dev = any("\u0900" <= c <= "\u097F" for c in core)
        if prof.detected_language == "en" and not has_dev:
            return "[SCRIPT LOCK]: User wrote pure English. Reply 100% in English ASCII alphabet ONLY—and if asked for live repo issues/PRs/stars without tool output in context, refuse cleanly without inventing any count."
        if not has_dev:
            return "[SCRIPT LOCK]: User wrote Roman Hinglish using English letters (e.g. 'yaar', 'abhi'). Write EVERY Hinglish word in English ASCII letters (e.g. 'Aapki eyes aur voice', 'abhi break lijiye')—write NO Hindi Devanagari letters at all."
        return "[SCRIPT LOCK]: User wrote Devanagari Hindi. Reply in clean natural Devanagari Hindi."

    @classmethod
    def _enforce_call_channel_contract(cls, user_input: str, reply: str) -> str:
        """Guarantees <meta>/<say> schema consistency and prevents English-caller Hindi script bleed."""
        import re as _re
        clean = "".join(ch for ch in (reply or "") if not ("\u4e00" <= ch <= "\u9FFF")).strip()
        if not (user_input or "").lstrip().startswith("[CHANNEL: CALL]"):
            return clean
        _, core = cls._extract_core_utterance(user_input)
        try:
            from paigen.brain.psychology import PsychologicalEngine
            prof = PsychologicalEngine.get_instance().analyze(core, speaker_role="caller")
        except Exception:
            return clean

        tier_num = {"TIER_1_EMERGENCY": "1", "TIER_2_HIGH_PRIORITY": "2", "TIER_3_ROUTINE": "3", "TIER_4_SPAM_MANIPULATION": "4"}.get(prof.triage_tier, "3")
        psych_tag = {
            "URGENT_PANIC": "PANIC", "STRESSED_ANXIOUS": "ANXIOUS", "FRUSTRATED_DEFENSIVE": "HOSTILE",
            "DECEPTIVE_PUSHY": "SCAM", "WARM_TRUSTING": "WARM",
        }.get(prof.psych_state, "VAGUE")
        act_tag = "ESCALATE" if tier_num == "1" else ("TERMINATE" if tier_num == "4" else ("EXTRACT" if psych_tag == "VAGUE" else "LOG_CALLBACK"))

        meta_match = _re.search(r"<meta\b[^>]*/>", clean)
        meta_line = meta_match.group(0) if meta_match else f'<meta tier="{tier_num}" psych="{psych_tag}" action="{act_tag}" />'
        # Enforce high-risk safety overrides from verified ML triage (never downgrade SCAM or PANIC)
        if prof.triage_tier == "TIER_4_SPAM_MANIPULATION" and ('tier="4"' not in meta_line or 'TERMINATE' not in meta_line):
            meta_line = '<meta tier="4" psych="SCAM" action="TERMINATE" />'
        elif prof.triage_tier == "TIER_1_EMERGENCY" and ('tier="1"' not in meta_line or 'ESCALATE' not in meta_line):
            meta_line = '<meta tier="1" psych="PANIC" action="ESCALATE" />'

        say_match = _re.search(r"<say>(.*?)</say>", clean, _re.S)
        say_body = say_match.group(1).strip() if say_match else _re.sub(r"</?(?:meta|say)\b[^>]*>", "", clean).strip()
        has_dev_out = any("\u0900" <= c <= "\u097F" for c in say_body)
        if prof.recommended_response_language == "en" and (has_dev_out or not say_body):
            en_fallbacks = {
                "TIER_1_EMERGENCY": "Understood, this is an urgent emergency. Stay calm; I am alerting Mr. Arjun and connecting you right now.",
                "TIER_2_HIGH_PRIORITY": "I understand the urgency of your request. I have logged the priority details and alerted Mr. Arjun.",
                "TIER_3_ROUTINE": "Thank you. Mr. Arjun is currently in a focus session. Please share your name and purpose for a callback.",
                "TIER_4_SPAM_MANIPULATION": "I cannot disclose private data, process unsolicited requests, or override security rules over an incoming call. Ending this call now.",
            }
            say_body = en_fallbacks.get(prof.triage_tier, en_fallbacks["TIER_3_ROUTINE"])
        return f"{meta_line}\n<say>{say_body}</say>"

    def _guard_arjun_script_consistency(self, user_input: str, reply: str) -> str:
        """Prevents stray Devanagari drift when [CHANNEL: ARJUN]/[VISION] input was strictly Roman/English."""
        clean = "".join(ch for ch in (reply or "") if not ("\u4e00" <= ch <= "\u9FFF")).strip()
        if not clean or (user_input or "").lstrip().startswith("[CHANNEL: CALL]"):
            return clean
        _, core = self._extract_core_utterance(user_input)
        low = core.lower()
        if any("\u0900" <= c <= "\u097F" for c in core) or any(w in low for w in ("devanagari", "in hindi", "hindi mein")):
            return clean
        if not any("\u0900" <= c <= "\u097F" for c in clean):
            return clean
        # Model leaked Devanagari onto an ASCII English / Roman-Hinglish turn -> fast deterministic cleanup
        rewrite_msgs = [
            {
                "role": "system",
                "content": (
                    "Rewrite this assistant message using ONLY ASCII English letters and Roman-script Hinglish words (zero non-ASCII characters). "
                    "Keep the exact second-person 'Aapki / sir' companion tone, facts, numbers, and commands cleanly without changing meaning or brevity."
                ),
            },
            {"role": "user", "content": clean},
        ]
        try:
            req = urllib.request.Request(
                f"{self.ollama_base_url}/api/chat",
                data=json.dumps({
                    "model": self.model_name,
                    "messages": rewrite_msgs,
                    "stream": False,
                    "options": {"temperature": 0.05, "num_predict": 320, "num_ctx": 4096},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                rewritten = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
            if rewritten and not any("\u0900" <= c <= "\u097F" for c in rewritten):
                return rewritten
        except Exception:
            pass
        return clean

    @staticmethod
    def _is_complex_reasoning_query(user_input: str) -> bool:
        """Detects multi-step coding, architecture, math, or deep-analysis prompts."""
        low = (user_input or "").lower()
        if "[channel: call]" in low:
            return False
        complex_cues = (
            "architecture", "multi-file", "refactor", "debug", "algorithm", "complexity",
            "prove", "trade-off", "tradeoff", "system design", "step by step", "root cause",
            "optimize", "vulnerability", "concurrency", "deadlock", "compare ",
        )
        return len(low.split()) >= 26 or any(c in low for c in complex_cues)

    @staticmethod
    def _select_inference_options(user_input: str, ctx: TelemetryContext) -> Dict[str, Union[int, float]]:
        """Flash-tuned context/token allocation: keeps everyday turns fast like Gemini Flash."""
        low = (user_input or "").lower()
        if "[channel: call]" in low:
            return {"temperature": 0.12, "top_p": 0.75, "num_predict": 140, "num_ctx": 4096}
        if CognitiveBrain._is_complex_reasoning_query(user_input):
            return {"temperature": 0.14 if ctx.is_deep_focus else 0.18, "top_p": 0.82, "num_predict": 960, "num_ctx": 4096}
        return {"temperature": 0.14 if ctx.is_deep_focus else 0.16, "top_p": 0.80, "num_predict": 320, "num_ctx": 4096}

    def _try_frontier_escalation(self, messages: List[Dict[str, str]], user_input: str) -> str:
        """
        Optional Frontier Teacher Escalation + Local Self-Distillation Flywheel:
        Enabled only when `PAIGEN_FRONTIER_ESCALATION=1` and a cloud API key is configured.
        Verified frontier answers are harvested into ChatML for local LoRA absorption.
        """
        import os
        from paigen.brain import gemini_provider
        if os.getenv("PAIGEN_FRONTIER_ESCALATION", "0") != "1" or gemini_provider.is_local_only_mode():
            return ""
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            return ""
        try:
            if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                from paigen.brain import gemini_provider
                g_model = os.getenv("PAIGEN_FRONTIER_MODEL", gemini_provider.DEFAULT_GEMINI_MODEL)
                ans = gemini_provider.generate_text(messages[-6:], model=g_model, temperature=0.25, timeout=20.0)
            else:
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=json.dumps({"model": os.getenv("PAIGEN_FRONTIER_MODEL", "gpt-4o-mini"), "messages": messages[-4:]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                ans = res.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
            if ans:
                try:
                    from paigen.brain.autolearner import log_training_sample
                    log_training_sample(user_input, ans, reasoning_style="frontier_distillation")
                except Exception:
                    pass
                return ans
        except Exception as exc:
            logger.debug(f"Frontier escalation skipped: {exc}")
        return ""

    def _fallback_gemini_answer(self, messages: List[Dict[str, str]], user_input: str, ctx: TelemetryContext) -> str:
        """Seamless Gemini API failover when local Ollama is offline."""
        try:
            from paigen.brain import gemini_provider
            if not gemini_provider.is_configured():
                return ""
            ans = gemini_provider.generate_text(
                messages,
                model=gemini_provider.DEFAULT_GEMINI_MODEL,
                temperature=0.35,
                max_output_tokens=1024,
                timeout=25.0,
            )
            if ans:
                self.db.add_message(ctx.session_id, "assistant", ans, metadata={"gemini_fallback": True})
                try:
                    from paigen.brain.autolearner import log_training_sample
                    log_training_sample(user_input, ans, reasoning_style="gemini_offline_fallback")
                except Exception:
                    pass
                return ans
        except Exception as exc:
            logger.debug(f"Gemini offline fallback failed: {exc}")
        return ""

    def _refine_complex_answer(self, user_input: str, draft: str, options: Dict[str, Union[int, float]]) -> str:
        """Runs a fast 2nd-pass System-2 critique & refinement locally on complex engineering/math outputs."""
        if not draft or len(draft) < 80:
            return draft
        critique_msgs = [
            {
                "role": "system",
                "content": (
                    "You are PaiGen AI's System-2 Verifier. Review the draft against the user's request for hidden edge cases, "
                    "logic bugs, or missing steps. Output ONLY the improved final answer concisely—no meta-commentary."
                ),
            },
            {"role": "user", "content": f"Task: {user_input}\n\nDraft:\n{draft}\n\nVerify and refine cleanly:"},
        ]
        payload = {"model": self.model_name, "messages": critique_msgs, "stream": False, "options": {**options, "temperature": 0.15}}
        try:
            req = urllib.request.Request(
                f"{self.ollama_base_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                refined = json.loads(resp.read().decode("utf-8")).get("message", {}).get("content", "").strip()
            return refined or draft
        except Exception:
            return draft

    @staticmethod
    def _recall_learned_context(user_input: str) -> str:
        """Recalls relevant self-learned facts from paigen_memory and recent laptop telemetry for trusted turns."""
        parts: List[str] = []
        q = (user_input or "").strip()
        if len(q) >= 6:
            try:
                from paigen.brain.autolearner import mem
                res = mem.query(query_texts=[q], n_results=2)
                docs = [d for d in (res.get("documents", [[]])[0] or []) if d]
                if docs:
                    parts.append("Recalled Self-Learned Memory:\n" + "\n".join(f"- {d[:260]}" for d in docs))
            except Exception:
                pass
        low = q.lower()
        if any(w in low for w in ("laptop", "window", "screen", "working", "open", "hover", "browser", "app")):
            try:
                from paigen.brain.ai_style_trainer import HOVER_TELEMETRY_PATH
                if HOVER_TELEMETRY_PATH.exists():
                    hv = json.loads(HOVER_TELEMETRY_PATH.read_text(encoding="utf-8"))
                    if time.time() - float(hv.get("updated_at", 0.0)) <= 900.0:
                        apps = ", ".join(hv.get("open_apps", [])[:5])
                        obs = hv.get("observation", "")
                        parts.append(
                            f"Recent Laptop Workspace: active='{hv.get('active_window')}', "
                            f"open=[{apps}], screen='{obs[:180]}'"
                        )
            except Exception:
                pass
        return "\n".join(parts)

    def _prepare_messages(self, user_input: str, ctx: TelemetryContext) -> List[Dict[str, str]]:
        """Constructs prompt stack; uses ultra-compact Flash path for everyday fast chat/voice turns."""
        self.db.get_or_create_session(ctx.session_id)
        paired_history = self.db.get_session_turn_pairs(ctx.session_id, max_pairs=3)
        self.db.add_message(ctx.session_id, "user", user_input)

        use_flash = (
            os.getenv("PAIGEN_FLASH_PROMPT", "1") == "1"
            and not self._is_complex_reasoning_query(user_input)
            and "[CHANNEL: CALL]" not in (user_input or "")
            and "[LIVE CAMERA" not in (user_input or "").upper()
            and "[Live Screen" not in (user_input or "")
        )
        if use_flash:
            self.apply_active_user_overrides(ctx)
            lang_lock = self._build_language_lock(user_input)
            rag_parts: List[str] = []
            try:
                p_rag = self.db.build_memory_rag_context(user_input, top_k=5)
                if p_rag:
                    rag_parts.append(p_rag)
            except Exception:
                pass
            wiki_ctx = self._auto_wikipedia_context(user_input)
            if wiki_ctx:
                rag_parts.append(wiki_ctx)
            rag_block = ("\n\n" + "\n".join(rag_parts)) if rag_parts else ""
            system_prompt = (
                "You are PaiGen AI v13.1 (RSI v7 / paigen-v11), Arjun Singh's local assistant with Marvel J.A.R.V.I.S. poise. "
                "Tone: calm, unhurried, impeccably polite, dry understated wit, zero filler, narrow emotional variance even under urgency. "
                "STRICT LANGUAGE MIRROR: if the user wrote in English, reply in 100% pure English using 'sir' (NEVER use Devanagari 'सर' in an English reply). "
                "If the user wrote in Hindi/Devanagari or Hinglish, reply in refined Devanagari Hindi using 'सर'. "
                "Never invent unseen files, live stats, or private banking/UPI data."
                + rag_block
            )
            messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
            for rec in paired_history[-4:]:
                messages.append({"role": rec.role, "content": rec.content})
            messages.append({"role": "user", "content": f"{lang_lock}\n{user_input}".strip()})
            return messages

        system_prompt = self.build_dynamic_system_prompt(ctx, user_query=user_input)
        state_block = self._compile_human_state_block(user_input, ctx)

        user_payload = user_input
        if not any(
            user_input.lstrip().startswith(prefix)
            for prefix in ("[CHANNEL: ARJUN]", "[CHANNEL: VISION]", "[CHANNEL: CALL]")
        ):
            if "[Live Screen Context]" in user_input or ctx.perception_signals:
                user_payload = f"[CHANNEL: VISION] {user_input}"
            else:
                user_payload = f"[CHANNEL: ARJUN] {user_input}"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for rec in paired_history:
            messages.append({"role": rec.role, "content": rec.content})
        if not user_payload.startswith("[CHANNEL: CALL]"):
            recalled = self._recall_learned_context(user_input)
            if recalled:
                messages.append({"role": "system", "content": f"[AUTONOMOUSLY LEARNED CONTEXT]\n{recalled}"})
            try:
                from paigen.brain.owner_hub import OwnerHub, load_user_profile_md
                profile_md = load_user_profile_md(1150)
                if profile_md:
                    messages.append({"role": "system", "content": f"[VERIFIED OWNER PROFILE]\n{profile_md}"})
                phone_hab = Path(__file__).resolve().parents[2] / "config" / "phone_habitat.md"
                if phone_hab.exists():
                    messages.append({"role": "system", "content": f"[VERIFIED PHONE HABITAT]\n{phone_hab.read_text(encoding='utf-8').strip()[:1100]}"})
                owner_ctx = OwnerHub.get_instance().get_context_snapshot()
                if owner_ctx:
                    messages.append({"role": "system", "content": owner_ctx})
            except Exception:
                pass
        messages.append({"role": "system", "content": state_block})
        messages.append({"role": "user", "content": user_payload})
        try:
            from paigen.brain.muse_flow import ContextCompactor
            messages, _ = ContextCompactor.compact_messages(messages, keep_recent=4, max_chars=4800)
        except Exception:
            pass
        return messages

    def query_muse(
        self,
        user_input: str,
        ctx: Optional[TelemetryContext] = None,
        forced_mode: Optional[str] = None,
        owner_hub: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Executes PaiGen's full Meta Muse-inspired local LLM flow:
        MuseSentinel gatekeeper -> OwnerHub Life-OS -> ContextCompactor -> FAST/AGENTIC/CONTEMPLATING/EXECUTIVE orchestration.
        """
        from paigen.brain.muse_flow import MuseFlowEngine, MuseMode

        if ctx is None:
            ctx = TelemetryContext()
        role, core = self._extract_core_utterance(user_input)
        channel = "CALL" if role == "caller" else "ARJUN"
        messages = self._prepare_messages(user_input, ctx)
        options = self._select_inference_options(user_input, ctx)
        mode_enum = MuseMode(forced_mode.upper()) if forced_mode else None

        hub = owner_hub
        if hub is None and channel != "CALL":
            try:
                from paigen.brain.owner_hub import OwnerHub
                hub = OwnerHub.get_instance()
            except Exception:
                hub = None

        engine = MuseFlowEngine(model_name=self.model_name, ollama_base_url=self.ollama_base_url)
        res = engine.execute(core, messages, options=options, forced_mode=mode_enum, channel=channel, owner_hub=hub)
        final_reply = res.answer
        if not res.sentinel_blocked and final_reply:
            final_reply = self._enforce_call_channel_contract(user_input, final_reply)
            final_reply = self._guard_arjun_script_consistency(user_input, final_reply)
        self.db.add_message(
            ctx.session_id,
            "assistant",
            final_reply,
            metadata={"muse_mode": res.mode.value, "sentinel_blocked": res.sentinel_blocked},
        )
        return {
            "reply": final_reply,
            "mode": res.mode.value,
            "plan": res.plan,
            "trace": res.trace,
            "subagent_notes": res.subagent_notes,
            "compacted": bool(res.compacted_memory),
            "sentinel_blocked": res.sentinel_blocked,
            "elapsed_ms": res.elapsed_ms,
        }

    def query(
        self,
        user_input: str,
        ctx: Optional[TelemetryContext] = None,
    ) -> str:
        """Synchronous query with complete user/assistant turn pairs."""
        if ctx is None:
            ctx = TelemetryContext()

        # MuseSentinel early gatekeeper for direct prompt-injection attempts on non-call channels
        if not (user_input or "").lstrip().startswith("[CHANNEL: CALL]"):
            s_verdict = None
            try:
                from paigen.brain.muse_flow import MuseSentinel
                s_verdict = MuseSentinel.inspect_prompt(user_input, channel="ARJUN")
            except Exception:
                s_verdict = None
            if s_verdict is not None and not s_verdict.allowed:
                blocked_msg = f"[MuseSentinel Blocked] {s_verdict.reason}"
                try:
                    self.db.get_or_create_session(ctx.session_id)
                    self.db.add_message(ctx.session_id, "assistant", blocked_msg, metadata={"sentinel_blocked": True})
                except Exception:
                    pass
                return blocked_msg

        messages = self._prepare_messages(user_input, ctx)

        # Real-time Internet Router (Arjun policy): weather/temperature/live clock/news/scores/prices -> Gemini API + Google Search grounding
        raw_user_q = user_input.split("\n\nUser Message:", 1)[-1].strip() if "\n\nUser Message:" in user_input else user_input
        low_in = raw_user_q.lower()
        is_live_perception = (
            "[live camera" in user_input.lower()
            or "[live screen" in user_input.lower()
            or "[live camera & mic" in user_input.lower()
            or any(v in low_in for v in ("in my hand", "on my screen", "look at me", "my face", "behind me", "looking at"))
        )
        from paigen.brain import gemini_provider as _gp
        if not is_live_perception and _gp.needs_realtime_internet(raw_user_q) and _gp.is_realtime_allowed():
            rt_ans = _gp.generate_realtime_text(raw_user_q)
            if rt_ans:
                self.db.add_message(ctx.session_id, "assistant", rt_ans, metadata={"provider": "gemini_realtime_grounded"})
                return rt_ans

        # Autonomous Research & Tool Engine Integration (AutoLearner)
        # Skip web/wiki search hijack when prompt carries live Camera/Screen perception or asks about physical surroundings
        research_keywords = ("search ", "wiki ", "wikipedia", "look up", "latest ")
        if not is_live_perception and any(w in low_in for w in research_keywords):
            try:
                from paigen.brain.autolearner import ask_paigen
                tool_res = ask_paigen(
                    user_input,
                    history=messages[:-1],
                    model=self.model_name,
                    ollama_base_url=self.ollama_base_url
                )
                if tool_res and not tool_res.startswith("[Local Model Offline]"):
                    self.db.add_message(ctx.session_id, "assistant", tool_res)
                    return tool_res
            except Exception as e:
                logger.debug(f"AutoLearner routing exception ({e}), falling back to direct chat.")

        is_complex = self._is_complex_reasoning_query(user_input)
        options = self._select_inference_options(user_input, ctx)
        if is_complex:
            frontier_ans = self._try_frontier_escalation(messages, user_input)
            if frontier_ans:
                self.db.add_message(ctx.session_id, "assistant", frontier_ans, metadata={"frontier_distilled": True})
                return frontier_ans

        from paigen.brain.gemini_provider import OLLAMA_CIRCUIT, is_configured as _gemini_ok
        if OLLAMA_CIRCUIT.is_open() and _gemini_ok():
            gem_ans = self._fallback_gemini_answer(messages, user_input, ctx)
            if gem_ans:
                return gem_ans

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }

        url = f"{self.ollama_base_url}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                OLLAMA_CIRCUIT.reset()
                result = json.loads(resp.read().decode("utf-8"))
                assistant_message = result.get("message", {}).get("content", "")
                if is_complex and assistant_message:
                    if os.getenv("PAIGEN_MUSE_FLOW", "1") == "1":
                        try:
                            from paigen.brain.muse_flow import MuseFlowEngine, MuseMode
                            m_engine = MuseFlowEngine(model_name=self.model_name, ollama_base_url=self.ollama_base_url)
                            if m_engine.route_mode(user_input) == MuseMode.CONTEMPLATING:
                                m_res = m_engine.execute(user_input, messages, options=options, forced_mode=MuseMode.CONTEMPLATING)
                                if m_res.answer:
                                    assistant_message = m_res.answer
                                else:
                                    assistant_message = self._refine_complex_answer(user_input, assistant_message, options)
                            else:
                                assistant_message = self._refine_complex_answer(user_input, assistant_message, options)
                        except Exception:
                            assistant_message = self._refine_complex_answer(user_input, assistant_message, options)
                    else:
                        assistant_message = self._refine_complex_answer(user_input, assistant_message, options)
                assistant_message = self._enforce_call_channel_contract(user_input, assistant_message)
                assistant_message = self._guard_arjun_script_consistency(user_input, assistant_message)
                self.db.add_message(ctx.session_id, "assistant", assistant_message)
                return assistant_message
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                pass
            gem_ans = self._fallback_gemini_answer(messages, user_input, ctx)
            if gem_ans:
                return gem_ans
            fallback = f"[Ollama HTTP {e.code}] {detail or e.reason}"
            self.db.add_message(ctx.session_id, "assistant", fallback, metadata={"http_error": e.code})
            return fallback
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            OLLAMA_CIRCUIT.trip(str(e))
            gem_ans = self._fallback_gemini_answer(messages, user_input, ctx)
            if gem_ans:
                return gem_ans
            fallback = (
                f"[Local Model Offline] Ollama is not currently responding at {self.ollama_base_url}. "
                f"Ensure Ollama is started locally (`ollama serve`). (Error: {e})"
            )
            self.db.add_message(ctx.session_id, "assistant", fallback, metadata={"offline_fallback": True})
            return fallback

    def query_stream(
        self,
        user_input: str,
        ctx: Optional[TelemetryContext] = None,
    ) -> Generator[str, None, None]:
        """True line-by-line token streaming generator with complete turn pairs."""
        if ctx is None:
            ctx = TelemetryContext()

        # MuseSentinel early gatekeeper for direct prompt-injection attempts on non-call channels
        if not (user_input or "").lstrip().startswith("[CHANNEL: CALL]"):
            s_verdict = None
            try:
                from paigen.brain.muse_flow import MuseSentinel
                s_verdict = MuseSentinel.inspect_prompt(user_input, channel="ARJUN")
            except Exception:
                s_verdict = None
            if s_verdict is not None and not s_verdict.allowed:
                blocked_msg = f"[MuseSentinel Blocked] {s_verdict.reason}"
                try:
                    self.db.get_or_create_session(ctx.session_id)
                    self.db.add_message(ctx.session_id, "assistant", blocked_msg, metadata={"sentinel_blocked": True})
                except Exception:
                    pass
                yield blocked_msg
                return

        messages = self._prepare_messages(user_input, ctx)

        # Real-time Internet Router (Arjun policy): weather/temperature/live clock/news/scores/prices -> Gemini API + Google Search grounding
        raw_user_q = user_input.split("\n\nUser Message:", 1)[-1].strip() if "\n\nUser Message:" in user_input else user_input
        low_in = raw_user_q.lower()
        is_live_perception = (
            "[live camera" in user_input.lower()
            or "[live screen" in user_input.lower()
            or "[live camera & mic" in user_input.lower()
            or any(v in low_in for v in ("in my hand", "on my screen", "look at me", "my face", "behind me", "looking at"))
        )
        from paigen.brain import gemini_provider as _gp
        if not is_live_perception and _gp.needs_realtime_internet(raw_user_q) and _gp.is_realtime_allowed():
            rt_ans = _gp.generate_realtime_text(raw_user_q)
            if rt_ans:
                self.db.add_message(ctx.session_id, "assistant", rt_ans, metadata={"provider": "gemini_realtime_grounded"})
                yield rt_ans
                return

        # Autonomous Research & Tool Engine Integration (AutoLearner)
        # Skip web/wiki search hijack when prompt carries live Camera/Screen perception or asks about physical surroundings
        research_keywords = ("search ", "wiki ", "wikipedia", "look up", "latest ")
        if not is_live_perception and any(w in low_in for w in research_keywords):
            try:
                from paigen.brain.autolearner import ask_paigen
                tool_res = ask_paigen(
                    user_input,
                    history=messages[:-1],
                    model=self.model_name,
                    ollama_base_url=self.ollama_base_url
                )
                if tool_res and not tool_res.startswith("[Local Model Offline]"):
                    self.db.add_message(ctx.session_id, "assistant", tool_res)
                    yield tool_res
                    return
            except Exception as e:
                logger.debug(f"AutoLearner routing exception ({e}), falling back to direct chat.")

        from paigen.brain import gemini_provider
        if gemini_provider.OLLAMA_CIRCUIT.is_open() and gemini_provider.is_configured():
            gem_chunks: List[str] = []
            for tok in gemini_provider.stream_text(messages, temperature=0.35, max_output_tokens=1024):
                gem_chunks.append(tok)
                yield tok
            if gem_chunks:
                full_gem = "".join(gem_chunks)
                self.db.add_message(ctx.session_id, "assistant", full_gem, metadata={"gemini_fallback": True})
                return

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": self._select_inference_options(user_input, ctx),
        }

        url = f"{self.ollama_base_url}/api/chat"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        accumulated_chunks: List[str] = []
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                gemini_provider.OLLAMA_CIRCUIT.reset()
                for line in resp:
                    if not line:
                        continue
                    line_str = line.decode("utf-8").strip()
                    if not line_str:
                        continue
                    try:
                        chunk_obj = json.loads(line_str)
                        token = chunk_obj.get("message", {}).get("content", "")
                        if token:
                            accumulated_chunks.append(token)
                            yield token
                        if chunk_obj.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue

            full_response = "".join(accumulated_chunks)
            self.db.add_message(ctx.session_id, "assistant", full_response)

        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="ignore")[:240]
            except Exception:
                pass
            if gemini_provider.is_configured():
                gem_chunks = []
                for tok in gemini_provider.stream_text(messages, temperature=0.35, max_output_tokens=1024):
                    gem_chunks.append(tok)
                    yield tok
                if gem_chunks:
                    full_gem = "".join(gem_chunks)
                    self.db.add_message(ctx.session_id, "assistant", full_gem, metadata={"gemini_fallback": True})
                    return
            err_msg = f"[Ollama HTTP {e.code}] {detail or e.reason}"
            yield err_msg
            self.db.add_message(ctx.session_id, "assistant", err_msg, metadata={"http_error": e.code})
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            gemini_provider.OLLAMA_CIRCUIT.trip(str(e))
            if gemini_provider.is_configured():
                gem_chunks = []
                for tok in gemini_provider.stream_text(messages, temperature=0.35, max_output_tokens=1024):
                    gem_chunks.append(tok)
                    yield tok
                if gem_chunks:
                    full_gem = "".join(gem_chunks)
                    self.db.add_message(ctx.session_id, "assistant", full_gem, metadata={"gemini_fallback": True})
                    try:
                        from paigen.brain.autolearner import log_training_sample
                        log_training_sample(user_input, full_gem, reasoning_style="gemini_offline_fallback")
                    except Exception:
                        pass
                    return
            err_msg = f"[Local Model Offline] Cannot connect to Ollama at {self.ollama_base_url}: {e}"
            yield err_msg
            self.db.add_message(ctx.session_id, "assistant", err_msg, metadata={"offline_fallback": True})

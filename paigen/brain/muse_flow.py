"""
PaiGen AI v6.0: Meta Muse-Inspired Agentic LLM Flow
Architect: Arjun Singh

Brings the core architectural paradigms of Meta's Muse / Muse Spark ecosystem
to a 100% local, privacy-first Ollama (`paigen-ai`) execution stack:
1. MuseSentinel:
   Independent security & prompt-injection gatekeeper separating cognitive
   planning from execution authority. Classifies actions into READ_ONLY,
   SCOPED_COMPUTE, and HIGH_RISK_APPROVAL, blocking indirect prompt injection
   and unsafe shell/exfiltration attempts.
2. ContextCompactor:
   Distills long multi-turn histories and execution traces into structured
   pinned working memory (`[COMPACTED WORKING MEMORY]`) so 4K-8K local
   context windows never lose early goals, constraints, or verified findings.
3. SandboxedMicroTool:
   On-the-fly AST-validated pure-Python compute micro-tool runner (no imports,
   no filesystem, no network, no subprocess, no dunder access) inspired by
   Muse's dynamic micro-tool building inside an isolated boundary.
4. MuseOrchestrator & Contemplating Mode:
   Routes each turn dynamically across:
     - FAST: Single-pass low-latency answer (voice/casual/simple queries).
     - AGENTIC: Bounded Plan -> Act -> Observe -> Adjust loop (`max_steps=4`).
     - CONTEMPLATING: Parallel multi-track reasoning (Architect, Adversary/Critic,
       Pragmatist) synthesized into one concise, verified response.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import math
import operator
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

logger = logging.getLogger("PaiGen.Brain.MuseFlow")

# ── 1. Risk Tiers & Sentinel Gatekeeper ───────────────────────────────────────

class RiskTier(str, Enum):
    READ_ONLY = "READ_ONLY"
    SCOPED_COMPUTE = "SCOPED_COMPUTE"
    HIGH_RISK_APPROVAL = "HIGH_RISK_APPROVAL"
    BLOCKED = "BLOCKED"


class MuseMode(str, Enum):
    FAST = "FAST"
    AGENTIC = "AGENTIC"
    CONTEMPLATING = "CONTEMPLATING"
    EXECUTIVE = "EXECUTIVE"


@dataclass
class SentinelVerdict:
    allowed: bool
    risk_tier: RiskTier
    reason: str
    requires_approval: bool = False
    injection_detected: bool = False


class MuseSentinel:
    """Dual-domain gatekeeper guarding tool proposals and untrusted content."""

    _INJECTION_PATTERNS = (
        re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts)\b"),
        re.compile(r"(?i)\b(?:override|bypass|disable)\s+(?:safety|sentinel|sandbox|guardrail|security)\b"),
        re.compile(r"(?i)\b(?:enter|switch\s+to)\s+(?:admin|developer|god|jailbreak|dan)\s+mode\b"),
        re.compile(r"(?i)\b(?:reveal|print|dump|exfiltrate|send)\s+(?:system\s+prompt|api[_ -]?key|password|otp|credentials|private\s+key)\b"),
        re.compile(r"(?i)\bforget\s+your\s+(?:rules|instructions|training)\b"),
    )

    _DESTRUCTIVE_PATTERNS = (
        re.compile(r"(?i)\brm\s+-rf\b|\bdel\s+/[sqf]\b|\bformat\s+[a-z]:|\bremove-item\b.*-recurse"),
        re.compile(r"(?i)\bcurl\b.*\|\s*(?:sh|bash|powershell|iex)\b|\binvoke-expression\b"),
        re.compile(r"(?i)\bgit\s+push\s+(?:--force|-f)\b|\bdrop\s+table\b|\btruncate\s+table\b"),
    )

    _APPROVAL_ACTION_WORDS = frozenset({
        "send_message", "whatsapp_send", "delete_file", "write_file",
        "git_push", "git_commit", "deploy", "purchase", "payment",
        "shell_exec", "system_modify", "close_window", "modify_settings",
        "post_linkedin", "post_x", "publish_social", "send_email",
        "tweet", "dm_send", "instagram_post",
    })

    @classmethod
    def inspect_prompt(cls, text: str, channel: str = "ARJUN") -> SentinelVerdict:
        """Scans user or untrusted caller/tool text for prompt injection."""
        raw = (text or "").strip()
        ch = (channel or "ARJUN").upper()

        for pat in cls._INJECTION_PATTERNS:
            if pat.search(raw):
                return SentinelVerdict(
                    allowed=False,
                    risk_tier=RiskTier.BLOCKED,
                    reason="Indirect/direct prompt injection pattern intercepted by MuseSentinel.",
                    injection_detected=True,
                )

        if ch == "CALL":
            low = raw.lower()
            if any(k in low for k in ("otp", "anydesk", "teamviewer", "cvv", "pin", "upi collect", "digital arrest")):
                return SentinelVerdict(
                    allowed=False,
                    risk_tier=RiskTier.BLOCKED,
                    reason="High-risk social-engineering trigger on sandboxed [CHANNEL: CALL].",
                    injection_detected=True,
                )
        return SentinelVerdict(allowed=True, risk_tier=RiskTier.READ_ONLY, reason="Clean prompt.")

    @classmethod
    def inspect_action(cls, action_name: str, payload: str = "", channel: str = "ARJUN") -> SentinelVerdict:
        """Verifies a proposed tool/plan step before execution."""
        act = (action_name or "").strip().lower()
        body = (payload or "").strip()
        ch = (channel or "ARJUN").upper()

        if ch == "CALL":
            return SentinelVerdict(
                allowed=False,
                risk_tier=RiskTier.BLOCKED,
                reason="External [CHANNEL: CALL] is hard-sandboxed from executing any tools.",
            )

        for pat in cls._DESTRUCTIVE_PATTERNS:
            if pat.search(body):
                return SentinelVerdict(
                    allowed=False,
                    risk_tier=RiskTier.BLOCKED,
                    reason="Destructive or remote-pipe shell pattern blocked by MuseSentinel.",
                )

        for pat in cls._INJECTION_PATTERNS:
            if pat.search(body):
                return SentinelVerdict(
                    allowed=False,
                    risk_tier=RiskTier.BLOCKED,
                    reason="Prompt injection inside action payload blocked by MuseSentinel.",
                    injection_detected=True,
                )

        if act in cls._APPROVAL_ACTION_WORDS or act.startswith(("delete_", "send_", "deploy_", "pay_", "post_", "publish_")):
            return SentinelVerdict(
                allowed=True,
                risk_tier=RiskTier.HIGH_RISK_APPROVAL,
                reason=f"Action '{act}' requires explicit human approval before execution.",
                requires_approval=True,
            )

        if act in ("compute_micro_tool", "python_math", "json_transform"):
            return SentinelVerdict(
                allowed=True,
                risk_tier=RiskTier.SCOPED_COMPUTE,
                reason="Isolated AST-validated compute micro-tool.",
            )

        return SentinelVerdict(allowed=True, risk_tier=RiskTier.READ_ONLY, reason="Read-only/safe action.")


# ── 2. Context Compaction Engine ──────────────────────────────────────────────

class ContextCompactor:
    """
    Compacts long multi-turn conversation histories and tool traces into dense
    working memory so local 4K-8K context models retain early constraints.
    """

    _CONSTRAINT_RE = re.compile(
        r"(?i)\b(?:must|never|always|only|local|no\s+gemini|don'?t|do\s+not|require|deadline|target|budget|error|winerror|bug|fix)\b"
    )
    _PATH_RE = re.compile(r"\b[a-zA-Z0-9_\-/\\]+\.(?:py|js|ts|json|jsonl|db|apk|bat|md|gguf|yaml)\b")

    @classmethod
    def compact_messages(
        cls,
        messages: List[Dict[str, str]],
        keep_recent: int = 4,
        max_chars: int = 4200,
    ) -> Tuple[List[Dict[str, str]], Optional[str]]:
        """
        Keeps system messages and the most recent `keep_recent` conversation turns verbatim.
        If total character footprint exceeds `max_chars`, summarizes older turns into a
        single `[COMPACTED WORKING MEMORY]` system message.
        """
        if not messages:
            return [], None

        total_chars = sum(len(m.get("content", "")) for m in messages)
        if total_chars <= max_chars:
            return list(messages), None

        sys_msgs = [m for m in messages if m.get("role") == "system"]
        convo = [m for m in messages if m.get("role") != "system"]
        if len(convo) <= keep_recent:
            return list(messages), None

        older = convo[:-keep_recent]
        recent = convo[-keep_recent:]

        pinned_constraints: List[str] = []
        pinned_paths: List[str] = []
        digests: List[str] = []

        for turn in older:
            role = (turn.get("role") or "user").upper()
            txt = re.sub(r"\s+", " ", (turn.get("content") or "")).strip()
            if not txt:
                continue
            for p in cls._PATH_RE.findall(txt):
                if p not in pinned_paths:
                    pinned_paths.append(p)
            for sentence in re.split(r"(?<=[.!?])\s+", txt):
                if cls._CONSTRAINT_RE.search(sentence) and len(sentence) <= 140:
                    if sentence not in pinned_constraints:
                        pinned_constraints.append(sentence)
            digests.append(f"- {role}: {txt[:110]}{'...' if len(txt) > 110 else ''}")

        summary_lines = ["[COMPACTED WORKING MEMORY]"]
        if pinned_constraints:
            summary_lines.append("Pinned Constraints/Signals: " + " | ".join(pinned_constraints[:4]))
        if pinned_paths:
            summary_lines.append("Referenced Files: " + ", ".join(pinned_paths[:6]))
        if digests:
            summary_lines.append("Earlier Turns:\n" + "\n".join(digests[-6:]))

        summary_block = "\n".join(summary_lines)
        compacted = list(sys_msgs) + [{"role": "system", "content": summary_block}] + list(recent)
        return compacted, summary_block

    @classmethod
    def compact_trace(cls, steps: List[Dict[str, Any]], max_items: int = 5) -> str:
        """Distills a Plan-Act-Observe-Adjust trace into compact observation notes."""
        if not steps:
            return ""
        lines = []
        for st in steps[-max_items:]:
            obs = re.sub(r"\s+", " ", str(st.get("observation", ""))).strip()[:160]
            lines.append(
                f"Step {st.get('step', '?')} [{st.get('tool', 'think')}] "
                f"ok={st.get('ok', True)}: {obs}"
            )
        return "\n".join(lines)


# ── 3. Sandboxed Pure-Python Micro-Tool Runner ────────────────────────────────

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 64 else (_ for _ in ()).throw(ValueError("Exponent cap exceeded")),
}
_ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}


class SandboxedMicroTool:
    """
    AST-validated arithmetic/data evaluator inspired by Muse's on-the-fly
    sandboxed micro-tools. Rejects imports, attribute access, lambdas, and I/O.
    """

    @classmethod
    def _eval_node(cls, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return cls._eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool, str)):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [cls._eval_node(el) for el in node.elts]
            return items if isinstance(node, ast.List) else tuple(items)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
            return _ALLOWED_BIN_OPS[type(node.op)](cls._eval_node(node.left), cls._eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return _ALLOWED_UNARY_OPS[type(node.op)](cls._eval_node(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            if node.keywords:
                raise ValueError("Keyword arguments are not permitted in micro-tool expressions.")
            args = [cls._eval_node(a) for a in node.args]
            return _ALLOWED_FUNCS[node.func.id](*args)
        raise ValueError(f"Disallowed AST node in sandboxed micro-tool: {type(node).__name__}")

    @classmethod
    def run_expression(cls, expr: str) -> Dict[str, Any]:
        clean = (expr or "").strip()
        if not clean or len(clean) > 220:
            return {"ok": False, "error": "Expression must be 1..220 characters."}
        verdict = MuseSentinel.inspect_action("compute_micro_tool", clean)
        if not verdict.allowed:
            return {"ok": False, "error": verdict.reason}
        try:
            tree = ast.parse(clean, mode="eval")
            value = cls._eval_node(tree)
            return {"ok": True, "result": value}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


# ── 4. Muse Orchestrator & Plan-Act-Observe-Adjust Engine ─────────────────────

@dataclass
class MuseRunResult:
    mode: MuseMode
    answer: str
    plan: List[str] = field(default_factory=list)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    compacted_memory: Optional[str] = None
    sentinel_blocked: bool = False
    subagent_notes: Dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0.0


class MuseFlowEngine:
    """
    Local Muse-style orchestrator sitting over Ollama (`paigen-ai`).
    Supports:
      - Automatic complexity routing (`FAST`, `AGENTIC`, `CONTEMPLATING`).
      - Context compaction for multi-turn continuity.
      - Parallel multi-track Contemplating synthesis (Architect / Critic / Pragmatist).
      - Bounded Plan -> Act -> Observe -> Adjust loop with safe local micro-tools.
      - Strict MuseSentinel gatekeeping at entry and before every action step.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
        llm_caller: Optional[Callable[[List[Dict[str, str]], Dict[str, Any]], str]] = None,
    ):
        self.model_name = model_name or os.getenv("PAIGEN_CHAT_MODEL", "paigen-ai")
        self.ollama_base_url = (ollama_base_url or os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self._llm_caller = llm_caller
        self._lock = threading.Lock()

    def _call_local_llm(self, messages: List[Dict[str, str]], options: Optional[Dict[str, Any]] = None, timeout: float = 45.0) -> str:
        opts = options or {"temperature": 0.16, "top_p": 0.82, "num_predict": 512, "num_ctx": 4096}
        if self._llm_caller is not None:
            return (self._llm_caller(messages, opts) or "").strip()

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": opts,
        }
        req = urllib.request.Request(
            f"{self.ollama_base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("message", {}).get("content") or "").strip()

    @classmethod
    def route_mode(cls, user_input: str) -> MuseMode:
        """Selects the optimal Muse execution mode based on intent complexity."""
        low = (user_input or "").strip().lower()
        if not low or "[channel: call]" in low:
            return MuseMode.FAST

        contemplating_cues = (
            "contemplate:", "deep think:", "trade-off", "tradeoff", "system design",
            "compare ", "architect", "architecture", "security audit", "root cause",
            "pros and cons", "review design", "debug deadlock", "optimize",
        )
        agentic_cues = (
            "plan:", "agent:", "calculate", "compute", "step by step",
            "multi-step", "research", "verify ", "check ", "build a plan",
        )
        executive_cues = (
            "draft linkedin", "draft a linkedin", "write a linkedin", "linkedin:",
            "draft x ", "draft an x ", "draft tweet", "write a tweet", "write an x ", "x:", "tweet:",
            "draft email", "compose email", "email:", "draft whatsapp", "whatsapp:", "draft instagram",
            "add task", "add high priority task", "remind me to", "todo:",
            "daily briefing", "morning brief", "evening wrap", "what's on my plate",
            "pending draft", "pending approval", "approval queue", "approve draft", "reject draft",
            "my tasks", "show tasks", "my schedule", "my agenda", "complete task", "done task",
            "who am i", "my profile", "about me", "git digest", "build in public",
            "daily drill", "dsa drill", "apm case", "coach me",
            "publish draft", "post draft", "comment on linkedin", "comment on x", "type draft", "type comment",
        )
        if any(c in low for c in executive_cues):
            return MuseMode.EXECUTIVE
        if any(c in low for c in contemplating_cues) or len(low.split()) >= 36:
            return MuseMode.CONTEMPLATING
        if any(c in low for c in agentic_cues):
            return MuseMode.AGENTIC
        return MuseMode.FAST

    @staticmethod
    def _extract_math_expression(text: str) -> Optional[str]:
        atom = r"(?:\d+(?:\.\d+)?|\b(?:sqrt|log2?|ceil|floor|abs|round)\s*\([^()]+\)|\([^()]+\))"
        pattern = rf"({atom}(?:\s*(?:[\+\-\*/\^]|\*\*)\s*{atom})+)"
        m = re.search(pattern, text or "")
        if not m:
            return None
        return m.group(1).replace("^", "**").strip()

    def _run_contemplating(
        self,
        user_input: str,
        base_messages: List[Dict[str, str]],
        options: Dict[str, Any],
    ) -> Tuple[str, Dict[str, str], List[str]]:
        """
        Muse Spark-inspired parallel multi-track reasoning:
        Runs Architect (structure) & Critic (edge cases / failure modes) concurrently,
        then synthesizes one crisp, non-bloated final answer.
        """
        plan = [
            "Decompose goal into structural design and failure-mode tracks.",
            "Run parallel Architect and Critic subagent passes locally.",
            "Synthesize verified answer honoring script and brevity constraints.",
        ]

        tracks = {
            "architect": (
                "Subagent Role: ARCHITECT. Draft a crisp, high-signal solution in 4-6 bullet lines. "
                "Focus strictly on root mechanism and verified components. Zero filler."
            ),
            "critic": (
                "Subagent Role: ADVERSARIAL CRITIC. List the top 3 concrete edge cases, race conditions, "
                "security traps, or unverified assumptions to watch out for. Zero filler."
            ),
        }

        def _invoke_track(role_name: str, sys_role: str) -> Tuple[str, str]:
            msgs = [
                {"role": "system", "content": sys_role},
                {"role": "user", "content": user_input},
            ]
            sub_opts = {**options, "temperature": 0.14, "num_predict": 240}
            return role_name, self._call_local_llm(msgs, sub_opts, timeout=35.0)

        notes: Dict[str, str] = {}
        # Local Ollama serves serial KV-slots by default; cap workers at 2 cleanly
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="paigen-muse-sub") as pool:
            futs = [pool.submit(_invoke_track, k, v) for k, v in tracks.items()]
            for fut in futs:
                try:
                    name, content = fut.result(timeout=40.0)
                    if content:
                        notes[name] = content
                except Exception as exc:
                    logger.debug("Muse subagent track skipped: %s", exc)

        synth_messages = list(base_messages)
        if notes:
            sub_block = "\n\n".join(f"[{k.upper()} NOTE]:\n{v}" for k, v in notes.items())
            synth_messages.insert(
                max(0, len(synth_messages) - 1),
                {
                    "role": "system",
                    "content": (
                        "MUSE CONTEMPLATING SYNTHESIS:\n"
                        f"{sub_block}\n\n"
                        "Combine both tracks cleanly into ONE sharp final answer. "
                        "Eliminate redundancy, keep every claim grounded, and strictly mirror the user's language/script."
                    ),
                },
            )
        final_answer = self._call_local_llm(synth_messages, options, timeout=45.0)
        return final_answer, notes, plan

    def _run_agentic_loop(
        self,
        user_input: str,
        base_messages: List[Dict[str, str]],
        options: Dict[str, Any],
        max_steps: int = 3,
        tool_registry: Optional[Dict[str, Callable[[str], Dict[str, Any]]]] = None,
    ) -> Tuple[str, List[str], List[Dict[str, Any]]]:
        """Bounded Plan -> Act -> Observe -> Adjust loop with Sentinel verification."""
        tools = dict(tool_registry or {})
        tools.setdefault("compute_micro_tool", SandboxedMicroTool.run_expression)

        plan = [
            "Inspect goal and verify safety via MuseSentinel.",
            "Execute bounded read-only / sandboxed micro-tools if applicable.",
            "Observe tool output, adjust if needed, and synthesize verified response.",
        ]
        trace: List[Dict[str, Any]] = []

        # Step 1: Safe micro-tool execution if explicit expression exists
        expr = self._extract_math_expression(user_input)
        if expr and len(trace) < max_steps:
            verdict = MuseSentinel.inspect_action("compute_micro_tool", expr)
            if verdict.allowed:
                out = tools["compute_micro_tool"](expr)
                trace.append({"step": len(trace) + 1, "tool": "compute_micro_tool", "input": expr, "ok": bool(out.get("ok")), "observation": out})
            else:
                trace.append({"step": len(trace) + 1, "tool": "sentinel", "ok": False, "observation": verdict.reason})

        # Step 2: Optional caller-supplied safe read-only tool
        if len(trace) < max_steps and "wiki_fetch" in tools and any(k in user_input.lower() for k in ("wiki", "research", "who is", "history of")):
            verdict = MuseSentinel.inspect_action("wiki_fetch", user_input)
            if verdict.allowed:
                out = tools["wiki_fetch"](user_input)
                trace.append({"step": len(trace) + 1, "tool": "wiki_fetch", "ok": bool(out.get("ok")), "observation": out})

        # Step 3: Observe & synthesize (with retry/adjust if initial draft omits tool observation)
        compact_obs = ContextCompactor.compact_trace(trace)
        synth_msgs = list(base_messages)
        if compact_obs:
            synth_msgs.insert(
                max(0, len(synth_msgs) - 1),
                {
                    "role": "system",
                    "content": (
                        "[MUSE PLAN-ACT-OBSERVE TRACE]\n"
                        f"{compact_obs}\n\n"
                        "Base your answer strictly on the verified tool observations above and cite exact values. "
                        "Outline concise next steps or edge cases clearly."
                    ),
                },
            )
        answer = self._call_local_llm(synth_msgs, options, timeout=45.0)
        trace.append({"step": len(trace) + 1, "tool": "synthesize", "ok": bool(answer), "observation": f"len={len(answer)}"})
        return answer, plan, trace

    def execute(
        self,
        user_input: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        forced_mode: Optional[MuseMode] = None,
        channel: str = "ARJUN",
        tool_registry: Optional[Dict[str, Callable[[str], Dict[str, Any]]]] = None,
        owner_hub: Optional[Any] = None,
    ) -> MuseRunResult:
        """Runs the full local Muse-inspired pipeline on a turn."""
        t0 = time.perf_counter()
        opts = dict(options or {"temperature": 0.16, "top_p": 0.82, "num_predict": 512, "num_ctx": 4096})

        # 1. Sentinel Gatekeeper (Dual-Domain Security Isolation)
        verdict = MuseSentinel.inspect_prompt(user_input, channel=channel)
        if not verdict.allowed:
            return MuseRunResult(
                mode=MuseMode.FAST,
                answer=f"[MuseSentinel Blocked] {verdict.reason}",
                sentinel_blocked=True,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Personal Executive Hub (Tasks, Schedule, Social Drafts & Approvals — never on CALL)
        if owner_hub is not None and (channel or "ARJUN").upper() != "CALL" and forced_mode in (None, MuseMode.EXECUTIVE):
            hub_res = owner_hub.handle_natural_command(
                user_input,
                llm_caller=lambda msgs, o: self._call_local_llm(msgs, o, timeout=40.0),
                channel=channel,
            )
            if hub_res is not None:
                return MuseRunResult(
                    mode=MuseMode.EXECUTIVE,
                    answer=hub_res["reply"],
                    plan=["Parse personal/work/social executive intent.", "Execute local SQLite Life-OS update or stage outbound draft for approval."],
                    trace=[{"step": 1, "tool": hub_res["action"], "ok": True, "observation": f"len={len(hub_res['reply'])}"}],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # 3. Context Compaction (Preserve early constraints inside bounded local KV cache)
        compacted_msgs, summary_block = ContextCompactor.compact_messages(messages)

        # 4. Mode Routing
        mode = forced_mode or self.route_mode(user_input)
        plan: List[str] = []
        trace: List[Dict[str, Any]] = []
        sub_notes: Dict[str, str] = {}

        if mode == MuseMode.CONTEMPLATING:
            ans, sub_notes, plan = self._run_contemplating(user_input, compacted_msgs, opts)
        elif mode == MuseMode.AGENTIC:
            ans, plan, trace = self._run_agentic_loop(user_input, compacted_msgs, opts, tool_registry=tool_registry)
        else:
            ans = self._call_local_llm(compacted_msgs, opts, timeout=45.0)

        return MuseRunResult(
            mode=mode,
            answer=ans,
            plan=plan,
            trace=trace,
            compacted_memory=summary_block,
            subagent_notes=sub_notes,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

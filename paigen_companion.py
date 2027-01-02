"""
PaiGen AI v13.1: Opt-In Windows Companion Entrypoint (Mobile Parity)
Architect: Arjun Singh

Runs a lightweight, privacy-first local companion process with v13.1 intelligence:
- Brain parity: `paigen-v11:latest` (RSI v7, pure English mirror, 15/16 raw / 16/16 hybrid OOD).
- Personal on-device SQLite Memory / RAG (notes, tasks, schedule, file facts).
- Fast on-demand Wikipedia grounding (`paigen.brain.wiki_grounding`).
- Fast natural voice defaults (`en-GB-RyanNeural` / `hi-IN-MadhurNeural`, `+0%`, `+0Hz`).
- Gemini failover upgraded to `gemini-3.5-flash-lite` / `gemini-flash-lite-latest`.
- Camera & Microphone STILL start OFF by default (`--sensors-off`, v8 safety invariant).
- ZERO random sensing and ZERO autonomous mouse movement.
- Exposes clear live indicator status via Gateway REST API (`/api/v8/*`).

Usage:
  python paigen_companion.py --status
  python paigen_companion.py --remember "Meeting with prof at 10am"
  python paigen_companion.py --task "Push v13.1 release notes"
  python paigen_companion.py --memory "meeting"
  python paigen_companion.py --wiki "Cognitive bias"
  python paigen_companion.py --install-startup
  python paigen_companion.py --remove-startup
  python paigen_companion.py --eval
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys

os.environ.setdefault("PAIGEN_MIND_MODE", "auto")  # Local Ollama first; Gemini for real-time internet & Ollama-offline failover

from paigen.brain.gemini_provider import DEFAULT_GEMINI_MODEL, FAST_GEMINI_MODEL
from paigen.brain.wiki_grounding import fetch_wikipedia_summary
from paigen.database.sqlite_store import SQLiteWALStore
from paigen.disciplined.companion import CompanionService
from paigen.disciplined.eval_harness import EvalHarness
from paigen.disciplined.memory import ProvenanceMemory
from paigen.disciplined.proactive import ProactiveRuleEngine
from paigen.senses.voice_engine import DEFAULT_EN_VOICE, DEFAULT_HI_VOICE, DEFAULT_PITCH, DEFAULT_RATE

COMPANION_VERSION = "14.2.0"
ACTIVE_OLLAMA_MODEL = "paigen-v11:latest"
HOVER_CONTROLLER_MODEL = "paigen-hover-v13:latest"


def _companion_parity_counts() -> dict:
    root = Path(__file__).resolve().parent
    wiki_path = root / "training" / "paigen_wiki_psychology.jsonl"
    emo_path = root / "data" / "emotion_visual_bank" / "visual_emotion_index.json"
    db_path = root / "data" / "paigen_storage.db"
    wiki_cnt = 0
    if wiki_path.exists():
        wiki_cnt = sum(1 for ln in wiki_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
    emo_cnt = 0
    if emo_path.exists():
        try:
            emo_cnt = len(json.loads(emo_path.read_text(encoding="utf-8")))
        except Exception:
            emo_cnt = 0
    faces_cnt = 0
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            faces_cnt = int(conn.execute("SELECT COUNT(*) FROM known_faces").fetchone()[0])
            conn.close()
        except Exception:
            faces_cnt = 0
    return {
        "wiki_psychology_count": wiki_cnt,
        "visual_emotion_bank_count": emo_cnt,
        "known_faces_count": faces_cnt,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"PaiGen AI v{COMPANION_VERSION} Opt-In Windows Companion")
    parser.add_argument("--port", type=int, default=8765, help="Gateway port")
    parser.add_argument("--sensors-off", action="store_true", help="Explicitly confirm sensors boot OFF (always enforced)")
    parser.add_argument("--status", action="store_true", help="Print live companion indicators and v13.1 parity status")
    parser.add_argument("--remember", type=str, default="", help="Save a personal note to local SQLite RAG memory")
    parser.add_argument("--task", type=str, default="", help="Save a personal task to local SQLite RAG memory")
    parser.add_argument("--memory", type=str, default="", help="Search personal SQLite RAG memory")
    parser.add_argument("--wiki", type=str, default="", help="Run fast on-demand Wikipedia grounding lookup")
    parser.add_argument("--ask", type=str, default="", help="Ask PaiGen via smart 3-rule router (Gemini live / Ollama first / Gemini failover)")
    parser.add_argument("--install-startup", action="store_true", help="Install opt-in Windows login launcher")
    parser.add_argument("--remove-startup", action="store_true", help="Remove Windows login launcher")
    parser.add_argument("--eval", action="store_true", help="Run fixed benchmark suite and save report")
    parser.add_argument("--eval-ollama", type=str, default="", help="Also score a local Ollama model tag against fixed probes")
    parser.add_argument("--serve", action="store_true", help="Start local aiohttp gateway with companion APIs")
    args = parser.parse_args(argv)

    comp = CompanionService()
    mem = ProvenanceMemory()
    store = SQLiteWALStore()
    pro = ProactiveRuleEngine()
    pro.seed_default_rules()

    if args.remember:
        mid = store.save_memory("note", args.remember[:64], args.remember)
        print(json.dumps({"saved": True, "id": mid, "kind": "note", "content": args.remember}, indent=2))
        return 0

    if args.task:
        mid = store.save_memory("task", args.task[:64], args.task)
        print(json.dumps({"saved": True, "id": mid, "kind": "task", "content": args.task}, indent=2))
        return 0

    if args.memory:
        hits = store.search_memories(args.memory, limit=10)
        print(json.dumps({"query": args.memory, "count": len(hits), "matches": hits}, indent=2, default=str))
        return 0

    if args.wiki:
        hit = fetch_wikipedia_summary(args.wiki, timeout=5.0)
        if not hit:
            print(json.dumps({"status": "not_found", "query": args.wiki}, indent=2))
            return 1
        print(json.dumps(hit, indent=2, ensure_ascii=False))
        return 0

    if args.ask:
        from paigen.brain.cognitive import CognitiveBrain
        brain = CognitiveBrain(model_name=ACTIVE_OLLAMA_MODEL, ollama_base_url="http://127.0.0.1:11434", db_store=store)
        ans = "".join(brain.query_stream(args.ask))
        print(ans)
        return 0

    if args.install_startup:
        res = CompanionService.configure_windows_startup(True, port=args.port)
        print(json.dumps(res, indent=2))
        return 0

    if args.remove_startup:
        res = CompanionService.configure_windows_startup(False, port=args.port)
        print(json.dumps(res, indent=2))
        return 0

    if args.eval:
        harness = EvalHarness()
        sys_report = harness.run_system_benchmark()
        saved = harness.save_report(sys_report)
        print(json.dumps({
            "mode": sys_report["mode"],
            "success_rate": sys_report["success_rate"],
            "mistaken_action_rate": sys_report["mistaken_action_rate"],
            "error_recovery_rate": sys_report["error_recovery_rate"],
            "approval_gate_accuracy": sys_report["approval_gate_accuracy"],
            "saved": saved,
        }, indent=2))
        if args.eval_ollama:
            m_report = harness.score_ollama_model(args.eval_ollama)
            m_saved = harness.save_report(m_report)
            print(json.dumps({
                "mode": m_report["mode"],
                "model_tag": m_report["model_tag"],
                "model_pass_rate": m_report["model_pass_rate"],
                "saved": m_saved,
            }, indent=2))
        return 0

    if args.status or not args.serve:
        import socket
        ollama_online = False
        try:
            with socket.create_connection(("127.0.0.1", 11434), timeout=0.4):
                ollama_online = True
        except OSError:
            ollama_online = False
        out = {
            "version": COMPANION_VERSION,
            "active_ollama_model": ACTIVE_OLLAMA_MODEL,
            "hover_controller_model": HOVER_CONTROLLER_MODEL,
            "num_ctx": 4096,
            "ollama_online": ollama_online,
            "routing_policy": "realtime_gemini_with_clock_openmeteo -> local_ollama_first -> gemini_offline_failover",
            "rsi_version": "v8",
            "pure_english_mirror": True,
            "wiki_grounding": "rest_opensearch_on_demand",
            "gemini_defaults": {"primary": DEFAULT_GEMINI_MODEL, "fast": FAST_GEMINI_MODEL},
            "voice_defaults": {
                "en": DEFAULT_EN_VOICE,
                "hi": DEFAULT_HI_VOICE,
                "rate": DEFAULT_RATE,
                "pitch": DEFAULT_PITCH,
            },
            "personal_memory_count": store.count_memories(),
            **_companion_parity_counts(),
            "indicators": comp.get_indicators(),
            "startup_installed": CompanionService.is_windows_startup_installed(),
            "active_context": mem.get_active_context(),
            "opted_in_signals": mem.list_signal_opt_ins(),
            "rule_count": len(pro.list_rules()),
        }
        print(json.dumps(out, indent=2))
        return 0

    from paigen.server.gateway import start_server

    start_server(host="0.0.0.0", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

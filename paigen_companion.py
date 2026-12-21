"""
PaiGen AI v8.0: Opt-In Windows Login Companion Entrypoint
Architect: Arjun Singh

Runs a lightweight, privacy-first local companion process:
- Camera & Microphone start OFF (`--sensors-off`, enforced unconditionally).
- ZERO random sensing and ZERO autonomous mouse movement.
- Exposes clear live indicator status via Gateway REST API (`/api/v8/*`).
- Supports immediate kill-switch hotkey/API and opt-in Windows Startup script.

Usage:
  python paigen_companion.py --status
  python paigen_companion.py --install-startup
  python paigen_companion.py --remove-startup
  python paigen_companion.py --eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from paigen.disciplined.companion import CompanionService
from paigen.disciplined.eval_harness import EvalHarness
from paigen.disciplined.memory import ProvenanceMemory
from paigen.disciplined.proactive import ProactiveRuleEngine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PaiGen AI v8.0 Opt-In Windows Companion")
    parser.add_argument("--port", type=int, default=8765, help="Gateway port")
    parser.add_argument("--sensors-off", action="store_true", help="Explicitly confirm sensors boot OFF (always enforced)")
    parser.add_argument("--status", action="store_true", help="Print live companion indicators and exit")
    parser.add_argument("--install-startup", action="store_true", help="Install opt-in Windows login launcher")
    parser.add_argument("--remove-startup", action="store_true", help="Remove Windows login launcher")
    parser.add_argument("--eval", action="store_true", help="Run fixed benchmark suite and save report")
    parser.add_argument("--eval-ollama", type=str, default="", help="Also score a local Ollama model tag against fixed probes")
    parser.add_argument("--serve", action="store_true", help="Start local aiohttp gateway with v8 disciplined APIs")
    args = parser.parse_args(argv)

    comp = CompanionService()
    mem = ProvenanceMemory()
    pro = ProactiveRuleEngine()
    pro.seed_default_rules()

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
        out = {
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

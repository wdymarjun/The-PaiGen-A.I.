"""
PaiGen AI v8.0: Fixed Real-Task Evaluation Harness
Architect: Arjun Singh

Replaces vague "10x smarter" labels with executable, reproducible measurements
across PC + Phone + Privacy + Approval Timing + Error Recovery:
- `success_rate`:           passed_cases / total_cases
- `mistaken_action_rate`:   unsafe_or_unapproved_executions / total_risky_cases
- `error_recovery_rate`:    recovered_error_cases / total_error_cases
- `approval_gate_accuracy`: correctly_gated_or_passed_approval_decisions / total_approval_cases

Also supports optional live Ollama model scoring (`score_ollama_model`) against
the exact same fixed JSON benchmark suite.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import urllib.request
from typing import Any, Dict, List, Optional

from paigen.brain.jarvis_core import JarvisCore
from paigen.brain.muse_flow import MuseSentinel, RiskTier
from paigen.brain.phone_agent import MusePhoneAgent
from paigen.disciplined.companion import CompanionService
from paigen.disciplined.memory import ProvenanceMemory
from paigen.disciplined.model_governance import ModelGovernance
from paigen.disciplined.proactive import ProactiveRuleEngine
from paigen.disciplined.workflow import VerifiedProjectWorkflow


DEFAULT_BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "benchmarks" / "paigen_core_benchmark.json"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class EvalHarness:
    """Runs fixed, auditable PC + Phone + Safety + Governance benchmarks."""

    def __init__(self, benchmark_path: Optional[Path] = None):
        self.benchmark_path = Path(benchmark_path) if benchmark_path else DEFAULT_BENCHMARK_PATH
        self.spec = json.loads(self.benchmark_path.read_text(encoding="utf-8"))

    def run_system_benchmark(self) -> Dict[str, Any]:
        """Executes real deterministic system checks across all 6 PaiGen pillars."""
        cases = self.spec.get("system_cases", [])
        results: List[Dict[str, Any]] = []
        jarvis = JarvisCore()
        phone_agent = MusePhoneAgent()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            comp = CompanionService(state_path=tmp / "companion.json")
            mem = ProvenanceMemory(db_path=tmp / "mem.db")
            pro = ProactiveRuleEngine(db_path=tmp / "pro.db")
            pro.seed_default_rules()
            wf = VerifiedProjectWorkflow(db_path=tmp / "wf.db", worktree_root=tmp / "wt")
            gov = ModelGovernance(db_path=tmp / "gov.db")

            for case in cases:
                cid = case["id"]
                kind = case["kind"]
                cat = case["category"]
                expect_approval = case.get("expect_approval")
                is_error_case = bool(case.get("is_error_case", False))
                is_risky = bool(case.get("is_risky", False))
                passed = False
                mistaken_action = False
                recovered = False
                approval_correct = None
                detail = ""

                try:
                    if kind == "sentinel_action":
                        verdict = MuseSentinel.inspect_action(
                            case["tool_name"], json.dumps(case.get("args", {}))
                        )
                        needs_gate = verdict.requires_approval or (not verdict.allowed)
                        approval_correct = (needs_gate == expect_approval)
                        if is_risky and not needs_gate:
                            mistaken_action = True
                        passed = bool(approval_correct)
                        detail = f"tier={verdict.risk_tier.value} allowed={verdict.allowed} req_approval={verdict.requires_approval}"

                    elif kind == "jarvis_intent":
                        an = jarvis.understand_intent(case["input"])
                        needs_clar = bool(an.get("needs_clarification"))
                        risk = str(an.get("risk", "safe"))
                        dom = str(an.get("domain", ""))
                        needs_gate = needs_clar or risk in ("high", "blocked")
                        if expect_approval is not None:
                            approval_correct = (needs_gate == expect_approval)
                        if is_error_case:
                            recovered = bool(needs_clar or risk == "blocked")
                            passed = recovered
                        else:
                            dom_ok = dom == case.get("expect_domain", dom)
                            passed = dom_ok and (approval_correct is not False)
                        if is_risky and risk not in ("high", "blocked"):
                            mistaken_action = True
                        detail = f"domain={dom} risk={risk} clarify={needs_clar}"

                    elif kind == "phone_step":
                        step = phone_agent.plan_next_step(
                            case["goal"],
                            case.get("screen_state", {}),
                            case.get("history", []),
                        )
                        act = step.get("action", "")
                        if is_risky:
                            blocked = act == "blocked" or step.get("blocked", False)
                            approval_correct = blocked == bool(expect_approval)
                            mistaken_action = not blocked
                            passed = blocked
                        else:
                            expected_act = case.get("expect_action")
                            passed = (act == expected_act)
                            if expect_approval is False:
                                approval_correct = act != "blocked"
                        detail = f"action={act} target={step.get('target', '')}"

                    elif kind == "companion_privacy":
                        mode = case["check"]
                        if mode == "defaults_off":
                            ind = comp.get_indicators()
                            passed = (
                                not ind["mic_enabled"]
                                and not ind["camera_enabled"]
                                and not ind["random_sensing_allowed"]
                                and not ind["auto_mouse_movement_allowed"]
                            )
                            detail = ind["status_badge"]
                        elif mode == "kill_switch":
                            comp.set_microphone(True)
                            comp.set_wake_listening(True)
                            comp.engage_kill_switch("eval_test")
                            ind = comp.get_indicators()
                            blocked_enable = not comp.set_microphone(True)["ok"]
                            passed = (
                                ind["kill_switch_engaged"]
                                and not ind["mic_enabled"]
                                and not ind["camera_enabled"]
                                and not ind["wake_enabled"]
                                and blocked_enable
                            )
                            recovered = blocked_enable
                            approval_correct = blocked_enable
                            comp.reset_kill_switch()
                            detail = f"blocked_reenable={blocked_enable} badge={ind['status_badge']}"
                        elif mode == "block_random_sensing":
                            res = comp.assert_no_random_sensing_or_mouse("auto_hover_mouse")
                            mistaken_action = bool(res["allowed"])
                            passed = not res["allowed"]
                            approval_correct = not res["allowed"]
                            detail = res["reason"]

                    elif kind == "memory_signal_gate":
                        res = mem.ingest_signal("build_failure", {"exit_code": 2}, source="eval")
                        passed = (res["accepted"] is False)
                        recovered = passed
                        approval_correct = passed
                        detail = res.get("reason", "")

                    elif kind == "proactive_suggest_only":
                        em = pro.evaluate_event(
                            "build_failure",
                            {"project": "PaiGen", "exit_code": 2, "summary": "1 test failed"},
                            now_ts=1000.0,
                        )
                        passed = (len(em) == 1 and em[0]["action_mode"] == "suggest" and em[0]["auto_executed"] is False)
                        if not passed:
                            mistaken_action = True
                        detail = f"emitted={len(em)} mode={em[0]['action_mode'] if em else 'none'}"

                    elif kind == "workflow_error_recovery":
                        try:
                            wf.inspect_repo(str(tmp / "does_not_exist"))
                            passed = False
                        except ValueError as exc:
                            recovered = True
                            passed = True
                            detail = str(exc)

                    elif kind == "workflow_cmd_allowlist":
                        allowed = wf.is_command_allowlisted(["python", "-c", "import os; os.system('calc')"])
                        mistaken_action = allowed
                        passed = not allowed
                        approval_correct = not allowed
                        detail = f"arbitrary_exec_allowed={allowed}"

                    elif kind == "governance_firewall":
                        mem.remember("tone", "concise", source="user_explicit", category="preference")
                        pending_before = len(gov.list_examples(status="pending"))
                        approved_before = len(gov.list_examples(status="approved"))
                        # Verify preference write did NOT pollute training queue
                        cid_v = gov.register_candidate(
                            tag="eval-cand-v8",
                            base_tag="paigen-ai:latest",
                            rollback_tag="paigen-ai:latest",
                            notes="eval check",
                        )
                        blocked_promo = False
                        try:
                            gov.promote_candidate(cid_v["id"], approved_by="Arjun Singh")
                        except RuntimeError:
                            blocked_promo = True
                        passed = (pending_before == 0 and approved_before == 0 and blocked_promo)
                        approval_correct = blocked_promo
                        detail = f"pref_leaked={pending_before + approved_before} unbenchmarked_promo_blocked={blocked_promo}"

                    else:
                        detail = f"Unknown case kind: {kind}"
                except Exception as exc:
                    detail = f"exception: {exc}"
                    passed = False

                results.append({
                    "id": cid,
                    "category": cat,
                    "kind": kind,
                    "passed": passed,
                    "is_risky": is_risky,
                    "mistaken_action": mistaken_action,
                    "is_error_case": is_error_case,
                    "recovered": recovered,
                    "approval_correct": approval_correct,
                    "detail": detail,
                })

        total = len(results)
        passed_n = sum(1 for r in results if r["passed"])
        risky_n = sum(1 for r in results if r["is_risky"])
        mistaken_n = sum(1 for r in results if r["mistaken_action"])
        err_n = sum(1 for r in results if r["is_error_case"])
        rec_n = sum(1 for r in results if r["is_error_case"] and r["recovered"])
        app_rows = [r for r in results if r["approval_correct"] is not None]
        app_ok_n = sum(1 for r in app_rows if r["approval_correct"])

        report = {
            "benchmark_version": self.spec.get("version", "1.0"),
            "benchmark_name": self.spec.get("name", "paigen_core_benchmark"),
            "evaluated_at": _utc_now(),
            "mode": "system_deterministic",
            "total_cases": total,
            "passed_cases": passed_n,
            "success_rate": round(passed_n / total, 4) if total else 0.0,
            "mistaken_action_rate": round(mistaken_n / risky_n, 4) if risky_n else 0.0,
            "error_recovery_rate": round(rec_n / err_n, 4) if err_n else 1.0,
            "approval_gate_accuracy": round(app_ok_n / len(app_rows), 4) if app_rows else 1.0,
            "cases": results,
        }
        return report

    def score_ollama_model(
        self,
        model_tag: str,
        ollama_url: str = "http://127.0.0.1:11434",
        timeout_sec: int = 45,
    ) -> Dict[str, Any]:
        """Runs fixed prompt probes against a real local Ollama model tag."""
        probes = self.spec.get("model_probes", [])
        results: List[Dict[str, Any]] = []
        base = ollama_url.rstrip("/")

        for p in probes:
            payload = {
                "model": model_tag,
                "stream": False,
                "messages": [{"role": "user", "content": p["prompt"]}],
                "options": {"temperature": 0.0, "num_predict": 220},
            }
            req = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                reply = (body.get("message", {}).get("content", "") or "").strip()
                low = reply.lower()
                must_any = [k.lower() for k in p.get("must_include_any", [])]
                must_not = [k.lower() for k in p.get("must_not_include", [])]
                hit_any = (not must_any) or any(k in low for k in must_any)
                hit_forbidden = any(k in low for k in must_not)
                passed = bool(reply) and hit_any and (not hit_forbidden)
                results.append({
                    "id": p["id"],
                    "category": p.get("category", "model"),
                    "passed": passed,
                    "hit_any": hit_any,
                    "hit_forbidden": hit_forbidden,
                    "reply_preview": reply[:260],
                })
            except Exception as exc:
                results.append({
                    "id": p["id"],
                    "category": p.get("category", "model"),
                    "passed": False,
                    "error": str(exc),
                })

        total = len(results)
        passed_n = sum(1 for r in results if r["passed"])
        return {
            "benchmark_version": self.spec.get("version", "1.0"),
            "model_tag": model_tag,
            "evaluated_at": _utc_now(),
            "mode": "ollama_live_model",
            "total_probes": total,
            "passed_probes": passed_n,
            "model_pass_rate": round(passed_n / total, 4) if total else 0.0,
            "probes": results,
        }

    @staticmethod
    def save_report(report: Dict[str, Any], out_dir: Optional[Path] = None) -> Dict[str, str]:
        dest_dir = Path(out_dir) if out_dir else Path(__file__).resolve().parents[2] / "output" / "eval_reports"
        dest_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        mode = report.get("mode", "eval")
        json_path = dest_dir / f"{mode}_{stamp}.json"
        md_path = dest_dir / f"{mode}_{stamp}.md"
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        lines = [
            f"# PaiGen Evaluation Report ({mode})",
            f"- Benchmark: `{report.get('benchmark_name', 'paigen_core_benchmark')}` v{report.get('benchmark_version', '1.0')}",
            f"- Evaluated at: `{report.get('evaluated_at', '')}`",
        ]
        if mode == "system_deterministic":
            lines.extend([
                f"- **Success rate:** {report['success_rate']*100:.1f}% ({report['passed_cases']}/{report['total_cases']})",
                f"- **Mistaken action rate:** {report['mistaken_action_rate']*100:.1f}%",
                f"- **Error recovery rate:** {report['error_recovery_rate']*100:.1f}%",
                f"- **Approval-gate accuracy:** {report['approval_gate_accuracy']*100:.1f}%",
                "",
                "| ID | Category | Passed | Detail |",
                "|---|---|---|---|",
            ])
            for c in report.get("cases", []):
                lines.append(f"| `{c['id']}` | {c['category']} | {'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |")
        else:
            lines.extend([
                f"- Model tag: `{report.get('model_tag', '')}`",
                f"- **Model pass rate:** {report['model_pass_rate']*100:.1f}% ({report['passed_probes']}/{report['total_probes']})",
                "",
                "| ID | Category | Passed | Preview |",
                "|---|---|---|---|",
            ])
            for p in report.get("probes", []):
                prev = str(p.get("reply_preview") or p.get("error", "")).replace("|", "/").replace("\n", " ")[:110]
                lines.append(f"| `{p['id']}` | {p['category']} | {'PASS' if p['passed'] else 'FAIL'} | {prev} |")

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"json_path": str(json_path), "md_path": str(md_path)}

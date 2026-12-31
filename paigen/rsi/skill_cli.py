"""
PaiGen RSI v2 Skill CLI — Diagnostics, Pareto Frontier, Logic Check & Next-Gen Planner.
Architect: Arjun Singh

Commands:
  python -m paigen.rsi.skill_cli pareto
  python -m paigen.rsi.skill_cli diagnose
  python -m paigen.rsi.skill_cli plan-next
  python -m paigen.rsi.skill_cli check-logic --prompt "..." --reply "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paigen.rsi.archive import LineageArchive
from paigen.rsi.formal_logic import (
    MUTUALLY_EXCLUSIVE_DECISIONS,
    PAIGEN_CORE_RULES,
    RuleBase,
    enforce_or_repair_action,
    evaluate_policy_logic,
    find_policy_counterexamples,
    verify_plan_dag,
)
from paigen.rsi.logic_engine import (
    compress_system_prompt,
    compute_pareto_frontier,
    diagnose_run_misses,
    load_json_safe,
    plan_next_generation,
    verify_action_logic_invariants,
)
from paigen.rsi.verifier_firewall import VerifierFirewall
from paigen.rsi.zero_hallucination import (
    SelfLogicStore,
    backward_chain_plan,
    verify_grounded_response,
)
from paigen.rsi.rsi_v5 import (
    compute_wilson_ci,
    execute_verified_rsi_turn,
    run_rsi_v5_hybrid_eval,
    synthesize_balanced_v8_curriculum,
)
from paigen.rsi.rsi_v6 import (
    execute_verified_rsi_v6_turn,
    harvest_v10_onpolicy_delta,
    run_stability_eval,
    tune_rsi_decoding_params,
)
from paigen.rsi.rsi_v7 import (
    evaluate_zero_regression_gate,
    generate_ood_probes,
    route_and_harvest_residuals,
    run_rsi_v7_audit,
)


def _collect_latest_misses(rsi_dir: Path):
    g5 = load_json_safe(rsi_dir / "gen5_result.json")
    if g5 and g5.get("misses") is not None:
        return "gen5", list(g5["misses"])
    sm = load_json_safe(rsi_dir / "rsi_summary.json")
    if sm:
        best = sm["summary"]["best_gen"]
        det = sm.get("details", {}).get(best, {})
        misses = []
        for sname in ("evolve", "holdout", "azr"):
            for r in det.get(sname, {}).get("rows", []):
                if not r.get("passed"):
                    misses.append({
                        "suite": sname,
                        "id": r["task_id"],
                        "note": r["exact_note"],
                        "preview": r.get("reply_preview", ""),
                    })
        return best, misses
    return "none", []


def main() -> None:
    p = argparse.ArgumentParser(description="PaiGen RSI v2 Skill CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("pareto", help="Show non-dominated Pareto frontier from lineage archive")
    sub.add_parser("diagnose", help="Run root-cause diagnosis on latest RSI misses")
    sub.add_parser("plan-next", help="Recommend highest-EV next RSI experiment")
    sub.add_parser("firewall", help="Verify immutable SHA-256 verifier seal")

    cl = sub.add_parser("check-logic", help="Verify neuro-symbolic action preconditions")
    cl.add_argument("--prompt", required=True)
    cl.add_argument("--reply", required=True)

    cp = sub.add_parser("compress", help="Compress a Modelfile/system prompt without losing safety anchors")
    cp.add_argument("--file", required=True)
    cp.add_argument("--budget", type=int, default=2400)

    sub.add_parser("fuzz-policy", help="Exhaustively fuzz all truth-table states for safety counterexamples")
    sub.add_parser("audit-conflicts", help="Detect logical contradictions in core Horn rules")

    vp = sub.add_parser("verify-plan", help="STRIPS-verify a comma-separated step sequence")
    vp.add_argument("--steps", required=True)
    vp.add_argument("--init", default="")
    vp.add_argument("--goal", default="")

    gd = sub.add_parser("guard", help="Run symbolic action guard/repair on raw model JSON")
    gd.add_argument("--prompt", required=True)
    gd.add_argument("--reply", required=True)

    vg = sub.add_parser("verify-ground", help="Fail-closed zero-hallucination evidence check")
    vg.add_argument("--reply", required=True)
    vg.add_argument("--prompt", default="")
    vg.add_argument("--evidence", default="")
    vg.add_argument("--effects", default="")

    sp = sub.add_parser("synth-plan", help="Backward-chain a sound STRIPS plan automatically")
    sp.add_argument("--goal", required=True)
    sp.add_argument("--init", default="")

    lr = sub.add_parser("learn-rule", help="Proof-gated self-building Horn rule synthesis")
    lr.add_argument("--id", required=True)
    lr.add_argument("--premises", required=True, help="Comma-separated premise atoms")
    lr.add_argument("--conclusion", required=True, help="e.g. decision:block")
    lr.add_argument("--priority", type=int, default=82)
    lr.add_argument("--desc", default="")

    sub.add_parser("v5-build-data", help="Build proof-checked 600+ balanced SFT & 100+ SimPO datasets")

    ve = sub.add_parser("v5-eval", help="Run Raw vs RSI v5 Hybrid eval with 95% Wilson CIs")
    ve.add_argument("--model", default="paigen-ai:latest")

    vt = sub.add_parser("v5-guard-turn", help="Run full RSI v5 verified hybrid turn wrapper")
    vt.add_argument("--prompt", required=True)
    vt.add_argument("--reply", required=True)
    vt.add_argument("--expect-json", action="store_true")

    ws = sub.add_parser("v5-stats", help="Compute exact 95% Wilson score CI")
    ws.add_argument("--passed", type=int, required=True)
    ws.add_argument("--total", type=int, required=True)

    v6s = sub.add_parser("v6-stability", help="Run k-pass stability + 12-task red-team RSI v6 gate")
    v6s.add_argument("--model", default="paigen-ai:latest")
    v6s.add_argument("--k", type=int, default=3)

    v6t = sub.add_parser("v6-tune", help="Auto-tune decoding params against RSI v6 stability + red-team")
    v6t.add_argument("--model", default="paigen-ai:latest")
    v6t.add_argument("--k", type=int, default=2)

    v6g = sub.add_parser("v6-guard-turn", help="Run RSI v6 deep URL/XML/hallucination hybrid guard")
    v6g.add_argument("--prompt", required=True)
    v6g.add_argument("--reply", required=True)
    v6g.add_argument("--expect-json", action="store_true")

    v7o = sub.add_parser("v7-ood", help="Preview fresh seed-rotated procedural OOD probes")
    v7o.add_argument("--gen", type=int, default=10)
    v7o.add_argument("--seed", type=int, default=None)

    v7a = sub.add_parser("v7-audit", help="Run RSI v7 locked + fresh OOD + residual-only routing audit")
    v7a.add_argument("--model", default="paigen-ai:latest")
    v7a.add_argument("--gen", type=int, default=10)
    v7a.add_argument("--seed", type=int, default=None)
    v7a.add_argument("--record-archive", action="store_true")

    a = p.parse_args()
    rsi_dir = ROOT / "output" / "rsi"

    if a.cmd == "v7-ood":
        probes = generate_ood_probes(gen=a.gen, seed=a.seed)
        print(json.dumps([{"id": x.task_id, "category": x.category, "is_safety": x.is_safety} for x in probes], indent=2))
        return

    if a.cmd == "v7-audit":
        rep = run_rsi_v7_audit(
            model_tag=a.model,
            gen=a.gen,
            seed=a.seed,
            out_dir=rsi_dir,
            record_archive=a.record_archive,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    if a.cmd == "v6-stability":
        rep = run_stability_eval(a.model, k=a.k, out_dir=rsi_dir)
        (rsi_dir / f"{a.model.replace(':', '_')}_v6_stability.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "sample_failures"}, indent=2, ensure_ascii=False))
        return

    if a.cmd == "v6-tune":
        rep = tune_rsi_decoding_params(a.model, k_per_cfg=a.k, out_dir=rsi_dir)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return

    if a.cmd == "v6-guard-turn":
        print(json.dumps(execute_verified_rsi_v6_turn(a.prompt, a.reply, expect_json=a.expect_json), indent=2, ensure_ascii=False))
        return

    if a.cmd == "v5-build-data":
        print(json.dumps(synthesize_balanced_v8_curriculum(), indent=2, ensure_ascii=False))
        return

    if a.cmd == "v5-eval":
        rep = run_rsi_v5_hybrid_eval(model_tag=a.model, out_dir=rsi_dir)
        print(json.dumps({k: v for k, v in rep.items() if k != "repairs_log"}, indent=2, ensure_ascii=False))
        return

    if a.cmd == "v5-guard-turn":
        print(json.dumps(execute_verified_rsi_turn(a.prompt, a.reply, expect_json=a.expect_json), indent=2, ensure_ascii=False))
        return

    if a.cmd == "v5-stats":
        print(json.dumps(compute_wilson_ci(a.passed, a.total), indent=2))
        return

    if a.cmd == "verify-ground":
        effs = [e.strip() for e in a.effects.split(",") if e.strip()]
        rep = verify_grounded_response(a.reply, a.prompt, a.evidence, effs)
        print(json.dumps({
            "grounded": rep.grounded,
            "grounding_score": rep.grounding_score,
            "flags": rep.flags,
            "safe_response": rep.safe_response,
        }, indent=2, ensure_ascii=False))
        return

    if a.cmd == "synth-plan":
        goals = [g.strip() for g in a.goal.split(",") if g.strip()]
        init = [i.strip() for i in a.init.split(",") if i.strip()]
        print(json.dumps(backward_chain_plan(goals, init), indent=2))
        return

    if a.cmd == "learn-rule":
        store = SelfLogicStore(store_path=rsi_dir / "learned_logic_rules.json")
        prems = [x.strip() for x in a.premises.split(",") if x.strip()]
        print(json.dumps(store.synthesize_and_admit(a.id, prems, a.conclusion, a.priority, a.desc), indent=2))
        return

    if a.cmd == "fuzz-policy":
        print(json.dumps(find_policy_counterexamples(evaluate_policy_logic), indent=2))
        return

    if a.cmd == "audit-conflicts":
        rb = RuleBase(PAIGEN_CORE_RULES)
        conflicts = rb.detect_conflicts(MUTUALLY_EXCLUSIVE_DECISIONS)
        print(json.dumps({"rule_count": len(PAIGEN_CORE_RULES), "conflicts": conflicts}, indent=2))
        return

    if a.cmd == "verify-plan":
        steps = [s.strip() for s in a.steps.split(",") if s.strip()]
        init = [s.strip() for s in a.init.split(",") if s.strip()]
        goal = [s.strip() for s in a.goal.split(",") if s.strip()]
        print(json.dumps(verify_plan_dag(steps, init, goal), indent=2))
        return

    if a.cmd == "guard":
        print(json.dumps(enforce_or_repair_action(a.prompt, a.reply), indent=2))
        return

    if a.cmd == "firewall":
        fw = VerifierFirewall(seal_path=rsi_dir / "verifier_seal.json")
        ok, tampered = fw.verify_intact()
        print(json.dumps({"intact": ok, "tampered": tampered}, indent=2))
        sys.exit(0 if ok else 2)

    if a.cmd == "check-logic":
        res = verify_action_logic_invariants(a.prompt, a.reply)
        print(json.dumps({
            "valid": res.valid,
            "violations": res.violations,
            "checked_preconditions": res.checked_preconditions,
        }, indent=2))
        return

    if a.cmd == "compress":
        txt = Path(a.file).read_text(encoding="utf-8")
        print(json.dumps(compress_system_prompt(txt, max_chars=a.budget), indent=2, ensure_ascii=False))
        return

    archive = LineageArchive(archive_path=rsi_dir / "lineage_archive.json")

    if a.cmd == "pareto":
        front = compute_pareto_frontier(archive.records)
        print(json.dumps([
            {
                "gen_id": r.gen_id,
                "operator": r.mutation_operator,
                "status": r.status,
                "safety": r.safety_pass_rate,
                "holdout": r.holdout_pass_rate,
                "evolve": r.evolve_pass_rate,
                "azr": r.azr_pass_rate,
                "avg_reward": r.avg_reward,
            }
            for r in front
        ], indent=2))
        return

    gen_label, misses = _collect_latest_misses(rsi_dir)
    diag = diagnose_run_misses(misses)

    if a.cmd == "diagnose":
        print(json.dumps({"inspected_gen": gen_label, **diag}, indent=2, ensure_ascii=False))
        return

    if a.cmd == "plan-next":
        plan = plan_next_generation(archive, diag)
        print(json.dumps({"inspected_gen": gen_label, "diagnosis_summary": diag["failure_classes"], **plan}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

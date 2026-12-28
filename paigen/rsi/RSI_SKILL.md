# PaiGen Bounded RSI v5 Skill — Neuro-Symbolic Self-Improvement Playbook

**Core evolution (`v1 → v5`):**
- **v1:** DGM lineage archive + AlphaEvolve mutation ops + AZR edge task proposer + SHA-256 Verifier Firewall
- **v2:** Root-cause failure diagnoser, negation-aware auditing, anti-bloat compressor, Pareto frontier, adaptive planner
- **v3:** Horn-clause forward chainer, contradiction detector, STRIPS plan DAG verifier, 96-state policy fuzzer, symbolic action guard
- **v4:** Evidence-locked zero-hallucination gate, backward-chaining auto-planner, proof-gated self-building rule store
- **v5:** **Verified Hybrid Runtime Wrapper** (`execute_verified_rsi_turn`), **Proof-Checked Balanced Dataset Factory** (`600+` SFT / `100+` SimPO), and **95% Wilson CI + Paired Win/Loss/Tie Promotion Gate**

---

## v5 Skill CLI Commands

```powershell
# 1. Build proof-checked balanced SFT + contrastive SimPO datasets (fixes `blocked` over-refusal!)
python -m paigen.rsi.skill_cli v5-build-data

# 2. Measure Raw LLM vs RSI v5 Hybrid Runtime honestly (95% Wilson CIs + repair audit log)
python -m paigen.rsi.skill_cli v5-eval --model paigen-ai:latest

# 3. Wrap any raw LLM turn with full deterministic guard & transparent repair log
python -m paigen.rsi.skill_cli v5-guard-turn --prompt '...' --reply '...' --expect-json

# 4. Exact 95% Wilson confidence interval for any benchmark count
python -m paigen.rsi.skill_cli v5-stats --passed 18 --total 20

# Core v1-v4 verification commands still active:
python -m paigen.rsi.skill_cli firewall
python -m paigen.rsi.skill_cli fuzz-policy
python -m paigen.rsi.skill_cli audit-conflicts
python -m paigen.rsi.skill_cli pareto
python -m paigen.rsi.skill_cli synth-plan --goal pushed_to_main
```

---

## Closed-Loop v5 Upgrade Workflow (Zero Hype, Zero Silent Degradation)

1. Run **`v5-eval`** on `paigen-ai:latest` → inspect **Raw vs. Hybrid** paired win/loss counts and logged repairs.
2. Run **`v5-build-data`** → generates `output/datasets/v8_balanced_sft_v5.jsonl` and `output/datasets/v8_balanced_simpo_v5.jsonl` with **every single row verified** by `verify_action_logic_invariants()` + `verify_grounded_response()`.
3. Train next candidate weights on RTX 5050 (`rsLoRA + NEFTune → SimPO → streaming merge → llama-imatrix Q4_K_M`).
4. Benchmark new **raw** weights vs. `gen3` using `v5-eval` and promote **only** when the **raw** model matches/beats `gen3` with firewall intact and rollback preserved.

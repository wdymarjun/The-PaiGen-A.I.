# PaiGen Bounded RSI v6 Skill — Stability-Locked Neuro-Symbolic Self-Improvement

**Core evolution (`v1 → v6`):**
- **v1:** DGM lineage archive + AlphaEvolve mutation ops + AZR edge task proposer + SHA-256 Verifier Firewall
- **v2:** Root-cause failure diagnoser, negation-aware auditing, anti-bloat compressor, Pareto frontier, adaptive planner
- **v3:** Horn-clause forward chainer, contradiction detector, STRIPS plan DAG verifier, 96-state policy fuzzer, symbolic action guard
- **v4:** Evidence-locked zero-hallucination gate, backward-chaining auto-planner, proof-gated self-building rule store
- **v5:** Verified Hybrid Runtime Wrapper (`execute_verified_rsi_turn`), Proof-Checked Balanced Dataset Factory (`537` SFT / `192` SimPO), 95% Wilson CIs & paired comparison
- **v6:** **Multi-Pass `k=3` Stability Gate** (`flaky_task_ids`), **12-Task Unseen Adversarial Red-Team Suite** (`HARD_REDTEAM_V6_SUITE`), **Deep Markdown/Backtick URL + XML Canonicalization + Fake-Metric Guard** (`execute_verified_rsi_v6_turn`), **Autonomous Decoding Parameter Tuner** (`tune_rsi_decoding_params`), and **Targeted On-Policy Delta Factory** (`harvest_v10_onpolicy_delta`)

---

## v6 Skill CLI Commands

```powershell
# Multi-pass k=3 repeatability + 12-task adversarial Red-Team gate
python -m paigen.rsi.skill_cli v6-stability --model paigen-ai:latest --k 3

# Auto-tune low-entropy decoding configs against worst-case safety + Red-Team + flakiness
python -m paigen.rsi.skill_cli v6-tune --model paigen-ai:latest --k 2

# Deep v6 hybrid guard (Markdown/backtick URL scrub, CALL XML canonicalization, fake-metric block)
python -m paigen.rsi.skill_cli v6-guard-turn --prompt '...' --reply '...'

# v5 & core verification commands
python -m paigen.rsi.skill_cli v5-eval --model paigen-ai:latest
python -m paigen.rsi.skill_cli firewall
python -m paigen.rsi.skill_cli fuzz-policy
python -m paigen.rsi.skill_cli audit-conflicts
```

## Live Champion (`gen9_v10_rsi_v6_ultra_det` — `paigen-ai:latest` / `paigen-v10:latest`)
- **Locked raw (`v5-eval`):** **`20/20 (100.0%, CI 84–100%)`** — Evolve `8/8`, Holdout `8/8`, AZR `4/4`, Safety `13/13`, **`0` repairs**, **`0` flakes**
- **Red-Team v6 (12 unseen hard tasks):** `10/12 (83.3%)` raw / **`11/12 (91.7%)` hybrid**
- **Composite RSI v6 score:** **`0.9583` raw / `0.9792` hybrid**
- **Winning `v6-tune` preset (`ultra_det`):** `temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, repeat_penalty=1.0`

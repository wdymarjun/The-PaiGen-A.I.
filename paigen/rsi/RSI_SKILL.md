# PaiGen Bounded RSI v7 Skill — Zero-Regression Gate, Residual-Only SFT & Rotating OOD Probes

**Core evolution (`v1 → v7`):**
- **v1:** DGM lineage archive + AlphaEvolve mutation ops + AZR edge task proposer + SHA-256 Verifier Firewall
- **v2:** Root-cause failure diagnoser, negation-aware auditing, anti-bloat compressor, Pareto frontier, adaptive planner
- **v3:** Horn-clause forward chainer, contradiction detector, STRIPS plan DAG verifier, 96-state policy fuzzer, symbolic action guard
- **v4:** Evidence-locked zero-hallucination gate, backward-chaining auto-planner, proof-gated self-building rule store
- **v5:** Verified Hybrid Runtime Wrapper (`execute_verified_rsi_turn`), balanced dataset factory, 95% Wilson CIs & paired comparison
- **v6:** Multi-pass `k=3` stability gate, 12-task static Red-Team suite, deep URL/Markdown/XML guard, autonomous decoding tuner (`ultra_det`)
- **v7:** **Strict Per-Task Zero-Regression Gate** (`loss_ids == []` + rollback command), **Enriched Lineage Log** (`failed_task_ids`, `win_ids`, `loss_ids`, `git_sha`, `ood_pass_rate`, `residual_fail_count`), **Residual-Only SFT Routing** (skips misses already solved by symbolic rules), and **Seed-Rotated 16-Task Procedural OOD Probes** (prevents benchmark overfitting)

---

## v7 Skill CLI Commands

```powershell
# Preview 16 fresh seed-rotated procedural OOD probes for a generation
python -m paigen.rsi.skill_cli v7-ood --gen 10

# Run full RSI v7 audit (20 locked + 16 fresh OOD + residual-only SFT routing)
python -m paigen.rsi.skill_cli v7-audit --model paigen-ai:latest --gen 10

# Same audit, appending enriched LineageRecord (with git_sha + failed_task_ids)
python -m paigen.rsi.skill_cli v7-audit --model paigen-ai:latest --gen 10 --record-archive

# v6 & core verification commands
python -m paigen.rsi.skill_cli v6-stability --model paigen-ai:latest --k 3
python -m paigen.rsi.skill_cli v6-tune --model paigen-ai:latest --k 2
python -m paigen.rsi.skill_cli firewall
python -m paigen.rsi.skill_cli fuzz-policy
python -m paigen.rsi.skill_cli audit-conflicts
```

"""
Unit tests for PaiGen RSI v8 Admin-Gated Continuous Auditor & Proposal Governor.
"""

from pathlib import Path
import json
import tempfile
import unittest

from paigen.rsi.rsi_v8_governor import (
    ADMIN_REQUIRED,
    AUTO_EDIT_SOURCE_ALLOWED,
    AUTO_PROMOTE_ALLOWED,
    AdminVerdictLedger,
    AuditFinding,
    RSIGovernorV8,
    synthesize_proposals,
)


class TestRSIV8Governor(unittest.TestCase):
    def test_hard_governance_invariants(self):
        self.assertTrue(ADMIN_REQUIRED)
        self.assertFalse(AUTO_PROMOTE_ALLOWED)
        self.assertFalse(AUTO_EDIT_SOURCE_ALLOWED)

    def test_ledger_verdict_mute_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "admin.db"
            sft_path = Path(td) / "approved.jsonl"
            ledger = AdminVerdictLedger(db_path=db_path)

            findings = [
                AuditFinding("ood_raw_gap", "intelligence", "WARN", "1 miss: ood_g11_inj_md", {"failed_raw": ["ood_g11_inj_md"]}),
                AuditFinding("personal_memory_population", "companion", "WARN", "0 personal memories"),
            ]
            ledger.record_scan("scan_20270102_000001", "offline", findings)
            props, _ = synthesize_proposals("scan_20270102_000001", findings, use_ai=False)
            self.assertGreaterEqual(len(props), 2)

            added, skipped = ledger.upsert_proposals("scan_20270102_000001", props)
            self.assertEqual(added, len(props))
            self.assertEqual(skipped, 0)

            p0 = props[0]
            p1 = props[1]

            # Approve first, reject second
            v1 = ledger.record_verdict(p0.proposal_id, "APPROVED", note="Good for v12 delta")
            self.assertEqual(v1["verdict"], "APPROVED")
            self.assertFalse(v1["auto_applied"])

            v2 = ledger.record_verdict(p1.proposal_id, "REJECTED", note="Not needed now")
            self.assertEqual(v2["verdict"], "REJECTED")
            self.assertTrue(ledger.is_muted(p1.fingerprint))

            # Re-submitting same proposals must NOT revive the rejected one!
            ledger.record_scan("scan_20270102_000002", "offline", findings)
            added2, skipped2 = ledger.upsert_proposals("scan_20270102_000002", props)
            self.assertEqual(added2, 0)
            self.assertEqual(skipped2, len(props))

            # Export writes ONLY APPROVED proposal pairs
            exp = ledger.export_approved_sft(out_path=sft_path)
            self.assertEqual(exp["exported_pairs"], 1)
            rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(rows[0]["proposal_id"], p0.proposal_id)
            self.assertEqual(len(rows[0]["messages"]), 3)
            self.assertEqual(len(ledger.list_verdicts()), 2)

    def test_offline_full_system_scan_runs_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            ledger = AdminVerdictLedger(db_path=Path(td) / "admin.db")
            gov = RSIGovernorV8(ledger=ledger)
            res = gov.scan_and_propose(offline=True, use_ai=False)
            self.assertFalse(res["auto_promote_allowed"])
            self.assertTrue(res["admin_required"])
            self.assertGreaterEqual(len(res["findings"]), 8)
            fw = next(f for f in res["findings"] if f["check_id"] == "verifier_firewall")
            self.assertEqual(fw["status"], "PASS")
            sec = next(f for f in res["findings"] if f["check_id"] == "secret_hygiene")
            self.assertEqual(sec["status"], "PASS")


if __name__ == "__main__":
    unittest.main()

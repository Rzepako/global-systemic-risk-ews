"""Lightweight checks of the frozen methodological contracts."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_snapshot_feature_profiles(self) -> None:
        panel_a = pd.read_pickle(ROOT / "data/features/variable_directional_v1_A.pkl")
        panel_b = pd.read_pickle(ROOT / "data/features/variable_directional_v1_B.pkl")
        self.assertEqual(panel_a.shape, (732, 108))
        self.assertEqual(panel_b.shape, (732, 120))

    def test_binary_and_severity_thresholds(self) -> None:
        binary = json.loads((ROOT / "artifacts/run04/RUN04_GLOBAL_FROZEN_OOF_PROTOCOL_LOCK_V1.json").read_text(encoding="utf-8"))
        severity = json.loads((ROOT / "artifacts/run04/RUN04_SEVERITY_V22_PROTOCOL_LOCK_V1.json").read_text(encoding="utf-8"))
        self.assertEqual(binary["score_policy"]["threshold"], 0.675)
        self.assertEqual(severity["severity"]["alert_threshold"], 0.700)

    def test_contamination_audit_status(self) -> None:
        audit = json.loads((ROOT / "artifacts/run04/contamination_audit/RUN04_FULL_PIPELINE_CONTAMINATION_AUDIT_V1.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["statuses"]["full_pipeline"], "PIPELINE_CLEAN_NO_OOF_DATA_CONTAMINATION")


if __name__ == "__main__":
    unittest.main()

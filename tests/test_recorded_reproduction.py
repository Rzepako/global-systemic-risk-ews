"""Reproduce all accepted Run04 layers and compare them with recorded outputs."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def assert_csv_exact(generated: Path, recorded: Path) -> None:
    left = pd.read_csv(generated)
    right = pd.read_csv(recorded)
    if list(left.columns) != list(right.columns):
        raise AssertionError(f"Column mismatch: {generated.name}")
    if not left.fillna("").astype(str).equals(right.fillna("").astype(str)):
        raise AssertionError(f"Value mismatch: {generated.name}")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="run04_reproduction_") as temporary:
        out = Path(temporary)

        binary = load_module("binary_public", "01_binary_watch.py")
        protocol = binary.load_protocol()
        policy, events = binary.load_target_sources()
        features = binary.load_feature_panel(protocol)
        calendar = binary.build_calendar("1980-01-01", "2025-12-01", policy, events)
        binary_out = out / "binary"
        binary_out.mkdir()
        for snapshot, letter in (("SNAPSHOT_A", "a"), ("SNAPSHOT_B", "b")):
            binary.fit_and_score_snapshot(protocol, snapshot, features, calendar, binary_out)
            assert_csv_exact(
                binary_out / f"{snapshot.lower()}_monthly_scores.csv",
                ROOT / f"artifacts/run04/01_binary_watch/snapshot_{letter}_monthly_scores.csv",
            )
            assert_csv_exact(
                binary_out / f"{snapshot.lower()}_event_results.csv",
                ROOT / f"artifacts/run04/01_binary_watch/snapshot_{letter}_event_results.csv",
            )

        severity = load_module("severity_public", "02_severity_alert.py")
        severity_protocol = json.loads(severity.PROTOCOL.read_text(encoding="utf-8"))
        severity_features, severity_calendar = severity.load_inputs(severity_protocol)
        severity_out = out / "severity"
        severity_out.mkdir()
        for snapshot, letter in (("SNAPSHOT_A", "a"), ("SNAPSHOT_B", "b")):
            severity.reconstruct_snapshot(severity_protocol, snapshot, severity_features, severity_calendar, severity_out)
            assert_csv_exact(
                severity_out / f"{snapshot.lower()}_severity_monthly.csv",
                ROOT / f"artifacts/run04/02_severity_alert/snapshot_{letter}_severity_monthly.csv",
            )

        transmission = load_module("transmission_public", "03_transmission_attribution.py")
        transmission_protocol = json.loads(transmission.PROTOCOL.read_text(encoding="utf-8"))
        transmission_out = out / "transmission"
        transmission_out.mkdir()
        for snapshot, letter in (("SNAPSHOT_A", "a"), ("SNAPSHOT_B", "b")):
            transmission.reconstruct_snapshot(transmission_protocol, snapshot, transmission_out)
            assert_csv_exact(
                transmission_out / f"{snapshot.lower()}_transmission_monthly.csv",
                ROOT / f"artifacts/run04/03_transmission_attribution/snapshot_{letter}_transmission_monthly.csv",
            )
            assert_csv_exact(
                transmission_out / f"{snapshot.lower()}_transmission_feature_contributions.csv",
                ROOT / f"artifacts/run04/03_transmission_attribution/snapshot_{letter}_transmission_feature_contributions.csv",
            )

        prototypes = load_module("prototypes_public", "04_prepare_materialization_prototypes.py")
        prototypes.OUTPUT = out / "prototype_prep"
        prototypes.execute(json.loads(prototypes.PROTOCOL.read_text(encoding="utf-8")))
        for filename in (
            "run04_training_side_prototype_signatures.csv",
            "run04_training_side_prototype_contributions_long.csv",
            "run04_training_side_prototype_event_windows.csv",
        ):
            assert_csv_exact(
                prototypes.OUTPUT / filename,
                ROOT / "artifacts/run04/04_materialization_prototypes" / filename,
            )

        materialization = load_module("materialization_public", "05_materialization_prototype_cosine.py")
        materialization.OUTPUT = out / "materialization"
        materialization.execute(json.loads(materialization.PROTOCOL.read_text(encoding="utf-8")))
        filename = "run04_materialization_holdout_predictions.csv"
        assert_csv_exact(
            materialization.OUTPUT / filename,
            ROOT / "artifacts/run04/05_materialization_classification" / filename,
        )

    print("RUN04_RECORDED_REPRODUCTION_PASS")


if __name__ == "__main__":
    main()

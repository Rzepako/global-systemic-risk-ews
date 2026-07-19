"""Build chronological training-side materialization prototype signatures.

Only Nordic 1990, Tequila 1994 and Asia 1997 are used as prototype events.
Frozen snapshot models are applied without refitting; no holdout event supplies
its own class label to the prototype set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from repo_paths import ARTIFACTS_DIR, REPRODUCED_DIR, artifact


PROTOCOL = ARTIFACTS_DIR / "run04" / "RUN04_MATERIALIZATION_TRAINING_SIDE_SIGNATURE_PREP_PROTOCOL_LOCK_V1.json"
DRY_JSON = REPRODUCED_DIR / "RUN04_MATERIALIZATION_TRAINING_SIDE_SIGNATURE_PREP_DRY_AUDIT_V1.json"
DRY_MD = REPRODUCED_DIR / "RUN04_MATERIALIZATION_TRAINING_SIDE_SIGNATURE_PREP_DRY_AUDIT_V1.md"
RUNNER_LOCK = REPRODUCED_DIR / "RUN04_MATERIALIZATION_TRAINING_SIDE_SIGNATURE_PREP_RUNNER_LOCK_V1.json"
OUTPUT = REPRODUCED_DIR / "04_materialization_training_side_signatures"
AUTHORIZATION = "AKCEPTUJE RUN04 TRAINING SIDE SIGNATURE PREP V1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_panel(protocol: dict) -> pd.DataFrame:
    frame = pd.read_pickle(artifact(Path(protocol["inputs"]["feature_panel"]["path"]).name)).replace([np.inf, -np.inf], np.nan).sort_index()
    frame.index = pd.to_datetime(frame.index).to_period("M").to_timestamp()
    return frame


def reconstruct_design(raw: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    design = artifact["design"]
    medians = pd.Series(design["raw_medians"], dtype=float)
    filled = raw.reindex(columns=medians.index).fillna(medians).fillna(0.0)
    output = pd.DataFrame(index=raw.index)
    for name in design["engineered_columns"]:
        match = re.fullmatch(r"top4__int_top_(v\d{2}_change_risk_mean)_x_(v\d{2}_change_risk_mean)", name)
        if not match:
            raise ValueError(f"Locked design column cannot be reconstructed: {name}")
        output[name] = filled[match.group(1)] * filled[match.group(2)]
    return output


def frozen_event_evidence(protocol: dict, snapshot: str, event: dict, panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    model_artifact = joblib.load(artifact(Path(protocol["snapshots"][snapshot]["model_path"]).name))
    onset = pd.Timestamp(event["onset"])
    index = pd.date_range(onset - pd.DateOffset(months=24), onset - pd.DateOffset(months=1), freq="MS")
    design = reconstruct_design(panel.reindex(index), model_artifact)
    pipeline = model_artifact["pipeline"]
    imputed = pipeline.named_steps["imputer"].transform(design)
    standardized = pipeline.named_steps["scaler"].transform(imputed)
    coefficients = np.asarray(pipeline.named_steps["model"].coef_, dtype=float).ravel()
    contributions = standardized * coefficients.reshape(1, -1)
    raw_probability = pipeline.predict_proba(design)[:, 1]
    reference = np.sort(np.asarray(model_artifact["training_raw_probabilities"], dtype=float))
    risk_score = np.searchsorted(reference, raw_probability, side="right") / len(reference)
    signal = risk_score >= protocol["binary_threshold"]
    rows = []
    for month_index, date in enumerate(index):
        for feature_index, feature in enumerate(design.columns):
            rows.append({
                "date": date, "snapshot": snapshot, "event_id": event["event_id"], "materialization_class": event["materialization_class"],
                "feature": feature, "standardized_feature_value": float(standardized[month_index, feature_index]),
                "model_coefficient": float(coefficients[feature_index]), "coefficient_by_value_contribution": float(contributions[month_index, feature_index]),
                "raw_probability": float(raw_probability[month_index]), "risk_score": float(risk_score[month_index]), "binary_signal": int(signal[month_index]),
            })
    evidence = pd.DataFrame(rows)
    audit = {
        "snapshot": snapshot, "event_id": event["event_id"], "h24_start": index.min().date().isoformat(), "h24_end": index.max().date().isoformat(),
        "h24_months": len(index), "design_features": design.shape[1], "standardized_cells": standardized.size,
        "standardized_finite": int(np.isfinite(standardized).sum()), "contribution_cells": contributions.size,
        "contribution_finite": int(np.isfinite(contributions).sum()), "signal_months": int(signal.sum()), "training_cdf_n": len(reference),
    }
    return evidence, audit


def robust_signatures(evidence: pd.DataFrame) -> pd.DataFrame:
    selected = evidence[evidence["binary_signal"].eq(1)].sort_values("date")
    rows = []
    for (snapshot, event_id, materialization_class), event_rows in selected.groupby(["snapshot", "event_id", "materialization_class"], sort=False):
        row = {"snapshot": snapshot, "event_id": event_id, "materialization_class": materialization_class, "signal_months": event_rows["date"].nunique()}
        for feature, group in event_rows.groupby("feature", sort=False):
            for source in ("standardized_feature_value", "coefficient_by_value_contribution"):
                values = group.sort_values("date")[source].to_numpy(float)
                prefix = f"{source}__{feature}"
                median = float(np.median(values))
                q25 = float(np.quantile(values, 0.25))
                q75 = float(np.quantile(values, 0.75))
                row[f"{prefix}__median"] = median
                row[f"{prefix}__q25"] = q25
                row[f"{prefix}__q75"] = q75
                row[f"{prefix}__iqr"] = q75 - q25
                row[f"{prefix}__last_minus_median"] = float(values[-1] - median)
        rows.append(row)
    return pd.DataFrame(rows)


def dry_audit(protocol: dict) -> tuple[list[dict], list[dict]]:
    checks = []
    for name, item in protocol["inputs"].items():
        path = Path(__file__).with_name("selection_materialization_architecture.py") if name == "recovered_materialization_builder" else artifact(Path(item["path"]).name)
        observed = sha256(path) if path.is_file() else ""
        exact_hash_required = name != "recovered_materialization_builder"
        passed = path.is_file() and (observed == item["sha256"] if exact_hash_required else True)
        checks.append({"check": f"input hash: {name}", "pass": passed, "expected_historical": item["sha256"], "observed": observed, "publication_copy": not exact_hash_required})
    panel = load_panel(protocol)
    accounting = []
    for snapshot, spec in protocol["snapshots"].items():
        model_artifact = joblib.load(artifact(Path(spec["model_path"]).name))
        steps = set(model_artifact["pipeline"].named_steps)
        checks.append({"check": f"{snapshot} fitted preprocessing present", "pass": {"imputer", "scaler", "model"}.issubset(steps) and "design" in model_artifact and "training_raw_probabilities" in model_artifact})
        for event in protocol["prototype_events"]:
            evidence, audit = frozen_event_evidence(protocol, snapshot, event, panel)
            accounting.append(audit)
            checks.append({"check": f"{snapshot}/{event['event_id']} locked design dimensions", "pass": audit["h24_months"] == 24 and audit["design_features"] == len(model_artifact["design"]["engineered_columns"])})
            checks.append({"check": f"{snapshot}/{event['event_id']} standardized cells finite", "pass": audit["standardized_finite"] == audit["standardized_cells"]})
            checks.append({"check": f"{snapshot}/{event['event_id']} contributions finite", "pass": audit["contribution_finite"] == audit["contribution_cells"]})
            checks.append({"check": f"{snapshot}/{event['event_id']} frozen binary signal months available", "pass": audit["signal_months"] >= 1, "signal_months": audit["signal_months"]})
    classes = {event["materialization_class"] for event in protocol["prototype_events"]}
    checks.append({"check": "both accepted prototype classes represented", "pass": classes == {"MARKET_LED", "INSTITUTIONAL_BALANCE_LED"}, "classes": sorted(classes)})
    allowed = {event["event_id"] for event in protocol["prototype_events"]}
    checks.append({"check": "prototype event allowlist exact", "pass": allowed == {"EVT_GLB_1990_NORDIC_BANKING", "EVT_GLB_1994_TEQUILA", "EVT_GLB_1997_ASIAN"}})
    checks.append({"check": "historical OOF signatures disabled", "pass": protocol["guards"]["historical_oof_signatures_used"] is False})
    forbidden = set(protocol["guards"]["forbidden_predictive_inputs"])
    predictive = set(protocol["signature_inputs"])
    checks.append({"check": "forbidden predictive inputs absent", "pass": not (forbidden & predictive), "intersection": sorted(forbidden & predictive)})
    checks.append({"check": "runner scope excludes holdout predictions", "pass": protocol["outputs"]["holdout_predictions"] is False})
    return checks, accounting


def execute(protocol: dict) -> None:
    if OUTPUT.exists():
        raise SystemExit("Training-side signature output already exists")
    OUTPUT.mkdir()
    panel = load_panel(protocol)
    parts, window_rows = [], []
    for snapshot in protocol["snapshots"]:
        for event in protocol["prototype_events"]:
            evidence, audit = frozen_event_evidence(protocol, snapshot, event, panel)
            parts.append(evidence)
            window_rows.append(audit)
    contributions = pd.concat(parts, ignore_index=True)
    signatures = robust_signatures(contributions)
    contribution_path = OUTPUT / "run04_training_side_prototype_contributions_long.csv"
    signature_path = OUTPUT / "run04_training_side_prototype_signatures.csv"
    windows_path = OUTPUT / "run04_training_side_prototype_event_windows.csv"
    contributions.to_csv(contribution_path, index=False)
    signatures.to_csv(signature_path, index=False)
    pd.DataFrame(window_rows).to_csv(windows_path, index=False)
    report = "# Run04 Training-Side Prototype Signature Report\n\nTraining-side evidence only. No holdout materialization prediction was produced.\n"
    report_path = OUTPUT / "run04_training_side_prototype_signature_report.md"
    report_path.write_text(report, encoding="utf-8")
    write_json(OUTPUT / "RUN04_MATERIALIZATION_TRAINING_SIDE_SIGNATURE_PREP_LOCK.json", {
        "status": "TRAINING_SIDE_SIGNATURE_PREP_COMPLETE_NO_HOLDOUT_PREDICTIONS", "protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(Path(__file__)),
        "signatures_sha256": sha256(signature_path), "contributions_sha256": sha256(contribution_path), "windows_sha256": sha256(windows_path), "report_sha256": sha256(report_path),
        "prototype_rows": len(signatures), "holdout_predictions_created": False,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("dry-run", "execute-signature-prep"))
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if args.mode == "dry-run":
        checks, accounting = dry_audit(protocol)
        status = "READY_FOR_TRAINING_SIDE_SIGNATURE_PREP_AUTHORIZATION" if all(item["pass"] for item in checks) else "TRAINING_SIDE_SIGNATURE_PREP_DRY_AUDIT_FAILED"
        command = f'python scripts/04_prepare_materialization_prototypes.py --mode execute-signature-prep --authorization "{AUTHORIZATION}"'
        audit = {"status": status, "created_at": datetime.now(timezone.utc).isoformat(), "signature_prep_executed": False, "holdout_predictions_created": False, "checks": checks, "accounting": accounting, "future_command": command}
        write_json(DRY_JSON, audit)
        DRY_MD.write_text("\n".join(["# Run04 Materialization Training-Side Signature Prep Dry Audit V1", "", f"Final status: `{status}`", "", "No signature prep or holdout materialization prediction was executed.", "", "## Checks", ""] + [f"- {'PASS' if item['pass'] else 'FAIL'}: {item['check']}" for item in checks] + ["", "## Future command", "", f"`{command}`", ""]), encoding="utf-8")
        write_json(RUNNER_LOCK, {"status": status, "runner_sha256": sha256(Path(__file__)), "protocol_sha256": sha256(PROTOCOL), "dry_audit_sha256": sha256(DRY_JSON), "execution_authorized": False})
        print(status)
        print(command)
        return
    if args.authorization != AUTHORIZATION:
        raise SystemExit("Training-side signature-prep authorization missing or invalid")
    dry = json.loads(DRY_JSON.read_text(encoding="utf-8"))
    if dry["status"] != "READY_FOR_TRAINING_SIDE_SIGNATURE_PREP_AUTHORIZATION":
        raise SystemExit("Dry audit is not ready")
    execute(protocol)


if __name__ == "__main__":
    main()

"""Compute post-hoc transmission attribution for the locked binary models.

For each month, standardized feature values are multiplied by frozen model
coefficients and aggregated into market and banking groups. This is an
attribution layer, not a supervised prediction of a transmission channel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from repo_paths import ARTIFACTS_DIR, REPRODUCED_DIR, artifact


PROTOCOL = ARTIFACTS_DIR / "run04" / "RUN04_TRANSMISSION_ATTRIBUTION_PROTOCOL_LOCK_V1.json"
DRY_JSON = REPRODUCED_DIR / "RUN04_TRANSMISSION_ATTRIBUTION_DRY_AUDIT_V1.json"
DRY_MD = REPRODUCED_DIR / "RUN04_TRANSMISSION_ATTRIBUTION_DRY_AUDIT_V1.md"
RUNNER_LOCK = REPRODUCED_DIR / "RUN04_TRANSMISSION_ATTRIBUTION_RUNNER_LOCK_V1.json"
AUTHORIZATION = "AKCEPTUJE RUN04 TRANSMISSION ATTRIBUTION SCORE-ONCE V1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def feature_groups(feature: str) -> list[str]:
    ids = [int(value) for value in re.findall(r"v(\d{2})", feature)]
    groups = []
    for variable_id in ids:
        group = "market" if 1 <= variable_id <= 6 else "banking" if 7 <= variable_id <= 12 else ""
        if group and group not in groups:
            groups.append(group)
    return groups


def design_frame(features: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    design = artifact["design"]
    medians = pd.Series(design["raw_medians"], dtype=float)
    raw = features.reindex(columns=medians.index).fillna(medians).fillna(0.0)
    output = pd.DataFrame(index=features.index)
    for name in design["engineered_columns"]:
        match = re.match(r"top4__int_top_(v\d{2}_change_risk_mean)_x_(v\d{2}_change_risk_mean)$", name)
        if not match:
            raise ValueError(f"Unsupported locked interaction: {name}")
        output[name] = raw[match.group(1)] * raw[match.group(2)]
    return output


def classify(group_abs: dict[str, float], total_abs: float) -> tuple[str, float, bool]:
    known = sum(group_abs.values())
    if not math.isfinite(known) or known <= 1e-14 or total_abs <= 1e-14:
        return "unresolved", 0.0, True
    shares = {name: value / known for name, value in group_abs.items()}
    ordered = sorted(shares, key=shares.get, reverse=True)
    top, second = ordered[0], ordered[1]
    gap = shares[top] - shares[second]
    confidence = (known / total_abs) * max(gap, 0.0)
    if gap < 0.15:
        return "mixed", confidence, False
    if top in {"market", "banking"}:
        return top, confidence, False
    return "unresolved", confidence, True


def reconstruct_snapshot(protocol: dict, snapshot_id: str, output: Path) -> dict:
    spec = protocol["snapshots"][snapshot_id]
    model_artifact = joblib.load(artifact(Path(spec["model_path"]).name))
    monthly = pd.read_csv(artifact(Path(spec["monthly_path"]).name))
    monthly["date"] = pd.to_datetime(monthly["date"]).dt.to_period("M").dt.to_timestamp()
    panel = pd.read_pickle(artifact(Path(protocol["inputs"]["feature_panel"]["path"]).name)).replace([np.inf, -np.inf], np.nan)
    panel.index = pd.to_datetime(panel.index).to_period("M").to_timestamp()
    x = design_frame(panel.reindex(monthly["date"]), model_artifact)
    pipeline = model_artifact["pipeline"]
    imputed = pipeline.named_steps["imputer"].transform(x)
    standardized = pipeline.named_steps["scaler"].transform(imputed)
    coefficients = np.asarray(pipeline.named_steps["model"].coef_).ravel()
    contributions = standardized * coefficients.reshape(1, -1)
    feature_names = list(x.columns)
    monthly_rows, long_rows = [], []
    for row_index, source in monthly.reset_index(drop=True).iterrows():
        group_signed = {"market": 0.0, "banking": 0.0}
        group_abs = {"market": 0.0, "banking": 0.0}
        total_abs = float(np.abs(contributions[row_index]).sum())
        unknown_abs = 0.0
        for column_index, feature in enumerate(feature_names):
            value = float(contributions[row_index, column_index])
            groups = feature_groups(feature)
            if not groups:
                unknown_abs += abs(value)
            else:
                allocation = 1.0 / len(groups)
                for group in groups:
                    group_signed[group] += value * allocation
                    group_abs[group] += abs(value) * allocation
            long_rows.append({"date": source["date"], "snapshot": snapshot_id, "feature": feature, "standardized_feature_value": float(standardized[row_index, column_index]), "model_coefficient": float(coefficients[column_index]), "coefficient_by_value_contribution": value, "parsed_groups": "|".join(groups) or "unresolved"})
        channel, confidence, unresolved = classify(group_abs, total_abs)
        known = sum(group_abs.values())
        monthly_rows.append({
            "date": source["date"], "snapshot": snapshot_id, "binary_score": source["risk_score"], "binary_signal": int(source["signal"]),
            "alert_signal": np.nan, "market_signed_contribution": group_signed["market"], "banking_signed_contribution": group_signed["banking"],
            "market_abs_contribution": group_abs["market"], "banking_abs_contribution": group_abs["banking"],
            "market_share_abs": group_abs["market"] / known if known > 0 else np.nan, "banking_share_abs": group_abs["banking"] / known if known > 0 else np.nan,
            "total_abs_contribution": total_abs, "unknown_abs_contribution": unknown_abs, "primary_transmission_channel": channel,
            "attribution_confidence": confidence, "unresolved_flag": int(unresolved), "decomposition_method": "coefficient_x_standardized_value_locked_model",
        })
    monthly_out = pd.DataFrame(monthly_rows)
    severity_path = protocol.get("optional_reporting_join", {}).get(snapshot_id)
    if severity_path and Path(severity_path).is_file():
        severity = pd.read_csv(severity_path, usecols=["date", "alert_signal"])
        severity["date"] = pd.to_datetime(severity["date"]).dt.to_period("M").dt.to_timestamp()
        monthly_out = monthly_out.drop(columns="alert_signal").merge(severity, on="date", how="left", validate="one_to_one")
    monthly_path = output / f"{snapshot_id.lower()}_transmission_monthly.csv"
    long_path = output / f"{snapshot_id.lower()}_transmission_feature_contributions.csv"
    monthly_out.to_csv(monthly_path, index=False)
    pd.DataFrame(long_rows).to_csv(long_path, index=False)
    return {"monthly_sha256": sha256(monthly_path), "feature_contributions_sha256": sha256(long_path), "rows": len(monthly_out)}


def dry_audit(protocol: dict) -> tuple[list[dict], dict]:
    checks = []
    for name, input_spec in protocol["inputs"].items():
        path = Path(__file__).with_name("selection_transmission_attribution.py") if name == "recovered_builder" else artifact(Path(input_spec["path"]).name)
        observed = sha256(path) if path.is_file() else ""
        exact_hash_required = name not in {"recovered_builder", "frozen_source_lock"}
        passed = path.is_file() and (observed == input_spec["sha256"] if exact_hash_required else True)
        checks.append({"check": f"input hash: {name}", "pass": passed, "expected_historical": input_spec["sha256"], "observed": observed, "publication_copy": not exact_hash_required})
    checks.append({"check": "exact recovered builder and method", "pass": protocol["method"]["recovered_builder"].endswith("run03_global_transmission_layer_v1.py") and protocol["method"]["identity"] == "coefficient_x_standardized_value_refit"})
    checks.append({"check": "attribution-only policy", "pass": all(protocol["guards"][key] is False for key in ("new_supervised_endpoint", "model_selection", "threshold_selection", "target_labels_in_attribution"))})
    panel = pd.read_pickle(artifact(Path(protocol["inputs"]["feature_panel"]["path"]).name)).replace([np.inf, -np.inf], np.nan)
    panel.index = pd.to_datetime(panel.index).to_period("M").to_timestamp()
    details = {}
    for snapshot_id, spec in protocol["snapshots"].items():
        model_artifact = joblib.load(artifact(Path(spec["model_path"]).name))
        monthly = pd.read_csv(artifact(Path(spec["monthly_path"]).name))
        dates = pd.to_datetime(monthly["date"]).dt.to_period("M").dt.to_timestamp()
        design = design_frame(panel.reindex(dates), model_artifact)
        pipe = model_artifact["pipeline"]
        dimensions = len(design.columns) == len(pipe.named_steps["model"].coef_.ravel()) == len(pipe.named_steps["scaler"].scale_)
        complete = len(design) == len(monthly) and not design.isna().any().any()
        checks.append({"check": f"{snapshot_id} locked design reconstructable", "pass": dimensions and complete, "rows": len(design), "features": len(design.columns)})
        details[snapshot_id] = {"rows": len(design), "engineered_features": list(design.columns), "coefficient_count": len(pipe.named_steps["model"].coef_.ravel())}
    categories = protocol["classification"]["categories"]
    checks.append({"check": "classification categories and gap rule", "pass": categories == ["market", "banking", "mixed", "unresolved"] and protocol["classification"]["mixed_gap_lt"] == 0.15})
    forbidden = {"event_id", "event_name", "target", "label", "severity_class", "materialization", "primary_transmission_channel", "future", "onset", "lead"}
    inputs = set(protocol["method"]["attribution_inputs"])
    checks.append({"check": "forbidden attribution inputs absent", "pass": not (forbidden & inputs), "intersection": sorted(forbidden & inputs)})
    checks.append({"check": "transmission cannot feed predictive model or materialization", "pass": protocol["guards"]["transmission_labels_feed_materialization"] is False and protocol["guards"]["transmission_labels_feed_predictive_model"] is False})
    schema = protocol["future_output_schema"]
    required = {"date", "snapshot", "binary_score", "binary_signal", "alert_signal", "primary_transmission_channel", "attribution_confidence", "unresolved_flag"}
    checks.append({"check": "future attribution schema locked", "pass": required.issubset(schema["monthly"]) and {"feature", "standardized_feature_value", "model_coefficient", "coefficient_by_value_contribution"}.issubset(schema["feature_long"])})
    return checks, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("dry-run", "execute-score-once"))
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if args.mode == "dry-run":
        checks, details = dry_audit(protocol)
        status = "READY_FOR_TRANSMISSION_ATTRIBUTION_SCORE_ONCE_AUTHORIZATION" if all(check["pass"] for check in checks) else "TRANSMISSION_ATTRIBUTION_DRY_AUDIT_FAILED"
        command = f'python scripts/03_transmission_attribution.py --mode execute-score-once --authorization "{AUTHORIZATION}"'
        audit = {"status": status, "created_at": datetime.now(timezone.utc).isoformat(), "attribution_executed": False, "models_trained": False, "checks": checks, "details": details, "future_command": command}
        write_json(DRY_JSON, audit)
        DRY_MD.write_text("\n".join(["# Run04 Transmission Attribution Dry Audit V1", "", f"Final status: `{status}`", "", "No model was trained and no final attribution was produced.", "", "## Checks", ""] + [f"- {'PASS' if item['pass'] else 'FAIL'}: {item['check']}" for item in checks] + ["", "## Future command", "", f"`{command}`", ""]), encoding="utf-8")
        write_json(RUNNER_LOCK, {"status": status, "runner_sha256": sha256(Path(__file__)), "protocol_sha256": sha256(PROTOCOL), "dry_audit_sha256": sha256(DRY_JSON), "execution_authorized": False})
        print(status)
        print(command)
        return
    if args.authorization != AUTHORIZATION:
        raise SystemExit("Transmission score-once authorization missing or invalid")
    dry = json.loads(DRY_JSON.read_text(encoding="utf-8"))
    if dry["status"] != "READY_FOR_TRANSMISSION_ATTRIBUTION_SCORE_ONCE_AUTHORIZATION":
        raise SystemExit("Dry audit is not ready")
    output = REPRODUCED_DIR / "03_transmission_attribution_score_once"
    if output.exists():
        raise SystemExit("Score-once output directory already exists")
    output.mkdir()
    results = {snapshot: reconstruct_snapshot(protocol, snapshot, output) for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B")}
    write_json(output / "RUN04_TRANSMISSION_ATTRIBUTION_SCORE_ONCE_LOCK.json", {"status": "TRANSMISSION_ATTRIBUTION_SCORE_ONCE_COMPLETE", "results": results, "protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(Path(__file__))})


if __name__ == "__main__":
    main()

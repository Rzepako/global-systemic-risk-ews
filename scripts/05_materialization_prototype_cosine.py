"""Classify holdout event signatures by cosine similarity to frozen prototypes.

The admissible classes are ``MARKET_LED`` and
``INSTITUTIONAL_BALANCE_LED``. Prototypes use training-side events only and do
not consume transmission labels or severity classes.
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


PROTOCOL = ARTIFACTS_DIR / "run04" / "RUN04_MATERIALIZATION_PROTOTYPE_COSINE_PROTOCOL_LOCK_V1.json"
DRY_JSON = REPRODUCED_DIR / "RUN04_MATERIALIZATION_PROTOTYPE_COSINE_DRY_AUDIT_V1.json"
DRY_MD = REPRODUCED_DIR / "RUN04_MATERIALIZATION_PROTOTYPE_COSINE_DRY_AUDIT_V1.md"
RUNNER_LOCK = REPRODUCED_DIR / "RUN04_MATERIALIZATION_PROTOTYPE_COSINE_RUNNER_LOCK_V1.json"
OUTPUT = REPRODUCED_DIR / "05_materialization_prototype_cosine"
AUTHORIZATION = "AKCEPTUJE RUN04 MATERIALIZATION PROTOTYPE COSINE SCORE-ONCE V1"
META = {"snapshot", "event_id", "materialization_class", "signal_months"}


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
    medians = pd.Series(artifact["design"]["raw_medians"], dtype=float)
    filled = raw.reindex(columns=medians.index).fillna(medians).fillna(0.0)
    output = pd.DataFrame(index=raw.index)
    for name in artifact["design"]["engineered_columns"]:
        match = re.fullmatch(r"top4__int_top_(v\d{2}_change_risk_mean)_x_(v\d{2}_change_risk_mean)", name)
        if not match:
            raise ValueError(f"Unsupported locked interaction: {name}")
        output[name] = filled[match.group(1)] * filled[match.group(2)]
    return output


def holdout_signature(protocol: dict, snapshot: str, event: dict, panel: pd.DataFrame) -> tuple[dict | None, dict]:
    model_artifact = joblib.load(artifact(Path(protocol["snapshots"][snapshot]["model_path"]).name))
    onset = pd.Timestamp(event["onset"])
    index = pd.date_range(onset - pd.DateOffset(months=24), onset - pd.DateOffset(months=1), freq="MS")
    design = reconstruct_design(panel.reindex(index), model_artifact)
    pipeline = model_artifact["pipeline"]
    standardized = pipeline.named_steps["scaler"].transform(pipeline.named_steps["imputer"].transform(design))
    coefficients = np.asarray(pipeline.named_steps["model"].coef_, dtype=float).ravel()
    contributions = standardized * coefficients.reshape(1, -1)
    probabilities = pipeline.predict_proba(design)[:, 1]
    reference = np.sort(np.asarray(model_artifact["training_raw_probabilities"], dtype=float))
    risk = np.searchsorted(reference, probabilities, side="right") / len(reference)
    signal = risk >= protocol["binary_threshold"]
    audit = {"snapshot": snapshot, "event_id": event["event_id"], "h24_months": len(index), "signal_months": int(signal.sum()), "design_features": design.shape[1], "finite_standardized": int(np.isfinite(standardized).sum()), "finite_contributions": int(np.isfinite(contributions).sum())}
    if not signal.any():
        return None, audit
    row = {"snapshot": snapshot, "event_id": event["event_id"], "signal_months": int(signal.sum())}
    for feature_index, feature in enumerate(design.columns):
        for source_name, matrix in (("standardized_feature_value", standardized), ("coefficient_by_value_contribution", contributions)):
            values = matrix[signal, feature_index]
            median, q25, q75 = float(np.median(values)), float(np.quantile(values, 0.25)), float(np.quantile(values, 0.75))
            prefix = f"{source_name}__{feature}"
            row[f"{prefix}__median"] = median
            row[f"{prefix}__q25"] = q25
            row[f"{prefix}__q75"] = q75
            row[f"{prefix}__iqr"] = q75 - q25
            row[f"{prefix}__last_minus_median"] = float(values[-1] - median)
    return row, audit


def snapshot_space(prototypes: pd.DataFrame, holdout: dict, snapshot: str) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    subset = prototypes[prototypes["snapshot"].eq(snapshot)].copy()
    numeric = [column for column in prototypes.columns if column not in META]
    columns = [column for column in numeric if subset[column].notna().all() and column in holdout and np.isfinite(float(holdout[column]))]
    if not columns:
        raise ValueError(f"No matching finite signature columns for {snapshot}")
    centroids = {}
    for class_name in ("MARKET_LED", "INSTITUTIONAL_BALANCE_LED"):
        rows = subset[subset["materialization_class"].eq(class_name)]
        if rows.empty:
            raise ValueError(f"Missing prototype class {class_name}/{snapshot}")
        centroids[class_name] = rows[columns].astype(float).mean(axis=0).to_numpy()
    return columns, centroids, np.asarray([float(holdout[column]) for column in columns])


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denom) if denom > 1e-14 else float("nan")


def dry_audit(protocol: dict):
    checks = []
    for name, input_spec in protocol["inputs"].items():
        path = Path(__file__).with_name("selection_materialization_architecture.py") if name == "recovered_materialization_builder" else artifact(Path(input_spec["path"]).name)
        observed = sha256(path) if path.is_file() else ""
        exact_hash_required = name != "recovered_materialization_builder"
        passed = path.is_file() and (observed == input_spec["sha256"] if exact_hash_required else True)
        checks.append({"check": f"input hash: {name}", "pass": passed, "expected_historical": input_spec["sha256"], "observed": observed, "publication_copy": not exact_hash_required})
    identity = protocol["identity"]
    checks.append({"check": "accepted identity and classes", "pass": identity["head"] == "event_signature_prototype_cosine" and identity["classes"] == ["MARKET_LED", "INSTITUTIONAL_BALANCE_LED"] and identity["forbidden_final_class"] not in identity["classes"]})
    prototypes = pd.read_csv(artifact(Path(protocol["inputs"]["prototype_signatures"]["path"]).name))
    for snapshot in protocol["snapshots"]:
        subset = prototypes[prototypes["snapshot"].eq(snapshot)]
        counts = subset.groupby("materialization_class")["event_id"].nunique().to_dict()
        checks.append({"check": f"{snapshot} both prototype classes present", "pass": counts.get("MARKET_LED") == 2 and counts.get("INSTITUTIONAL_BALANCE_LED") == 1, "counts": counts})
    panel = load_panel(protocol)
    accounting = []
    for snapshot, spec in protocol["snapshots"].items():
        for event in spec["evaluated_events"]:
            signature, audit = holdout_signature(protocol, snapshot, event, panel)
            accounting.append(audit)
            evaluable = signature is not None
            checks.append({"check": f"{snapshot}/{event['event_id']} signature constructible or explicit no-signal", "pass": evaluable or audit["signal_months"] == 0, "signal_months": audit["signal_months"], "status": "CONSTRUCTIBLE" if evaluable else "MATERIALIZATION_NOT_EVALUABLE_NO_SIGNAL_SIGNATURE"})
            if evaluable:
                columns, centroids, vector = snapshot_space(prototypes, signature, snapshot)
                finite = np.isfinite(vector).all() and all(np.isfinite(value).all() for value in centroids.values())
                nonzero = np.linalg.norm(vector) > 1e-14 and all(np.linalg.norm(value) > 1e-14 for value in centroids.values())
                checks.append({"check": f"{snapshot}/{event['event_id']} matching snapshot cosine space", "pass": bool(finite and nonzero), "signature_columns": len(columns)})
    allowed = set(protocol["prototype_event_ids"])
    evaluated = {event["event_id"] for spec in protocol["snapshots"].values() for event in spec["evaluated_events"]}
    checks.append({"check": "holdout labels excluded from prototypes", "pass": not (allowed & evaluated)})
    checks.append({"check": "historical OOF signatures excluded", "pass": protocol["guards"]["historical_oof_signatures_used"] is False})
    forbidden = set(protocol["guards"]["forbidden_predictive_inputs"])
    checks.append({"check": "forbidden predictive inputs absent", "pass": not (forbidden & set(protocol["signature_inputs"]))})
    checks.append({"check": "snapshot-specific cosine only", "pass": protocol["cosine_policy"]["cross_snapshot_columns_allowed"] is False})
    return checks, accounting


def execute(protocol: dict) -> None:
    if OUTPUT.exists():
        raise SystemExit("Materialization score-once output already exists")
    OUTPUT.mkdir()
    prototypes = pd.read_csv(artifact(Path(protocol["inputs"]["prototype_signatures"]["path"]).name))
    panel = load_panel(protocol)
    results = []
    for snapshot, spec in protocol["snapshots"].items():
        for event in spec["evaluated_events"]:
            signature, audit = holdout_signature(protocol, snapshot, event, panel)
            if signature is None:
                results.append({**audit, "status": "MATERIALIZATION_NOT_EVALUABLE_NO_SIGNAL_SIGNATURE", "predicted_class": "", "cosine_market": np.nan, "cosine_institutional": np.nan})
                continue
            columns, centroids, vector = snapshot_space(prototypes, signature, snapshot)
            market = cosine(vector, centroids["MARKET_LED"])
            institutional = cosine(vector, centroids["INSTITUTIONAL_BALANCE_LED"])
            predicted = "MARKET_LED" if market > institutional else "INSTITUTIONAL_BALANCE_LED"
            results.append({**audit, "status": "EVALUABLE", "predicted_class": predicted, "cosine_market": market, "cosine_institutional": institutional, "signature_columns": len(columns)})
    result_path = OUTPUT / "run04_materialization_holdout_predictions.csv"
    pd.DataFrame(results).to_csv(result_path, index=False)
    write_json(OUTPUT / "RUN04_MATERIALIZATION_PROTOTYPE_COSINE_SCORE_ONCE_LOCK.json", {"status": "MATERIALIZATION_PROTOTYPE_COSINE_SCORE_ONCE_COMPLETE", "result_sha256": sha256(result_path), "protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(Path(__file__))})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("dry-run", "execute-score-once"))
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if args.mode == "dry-run":
        checks, accounting = dry_audit(protocol)
        status = "READY_FOR_MATERIALIZATION_PROTOTYPE_COSINE_SCORE_ONCE_AUTHORIZATION" if all(item["pass"] for item in checks) else "MATERIALIZATION_PROTOTYPE_COSINE_DRY_AUDIT_FAILED"
        command = f'python scripts/05_materialization_prototype_cosine.py --mode execute-score-once --authorization "{AUTHORIZATION}"'
        audit = {"status": status, "created_at": datetime.now(timezone.utc).isoformat(), "predictions_executed": False, "checks": checks, "holdout_signature_accounting": accounting, "future_command": command}
        write_json(DRY_JSON, audit)
        DRY_MD.write_text("\n".join(["# Run04 Materialization Prototype-Cosine Dry Audit V1", "", f"Final status: `{status}`", "", "No holdout materialization prediction was executed.", "", "## Checks", ""] + [f"- {'PASS' if item['pass'] else 'FAIL'}: {item['check']}" for item in checks] + ["", "## Future command", "", f"`{command}`", ""]), encoding="utf-8")
        write_json(RUNNER_LOCK, {"status": status, "runner_sha256": sha256(Path(__file__)), "protocol_sha256": sha256(PROTOCOL), "dry_audit_sha256": sha256(DRY_JSON), "execution_authorized": False})
        print(status)
        print(command)
        return
    if args.authorization != AUTHORIZATION:
        raise SystemExit("Materialization score-once authorization missing or invalid")
    dry = json.loads(DRY_JSON.read_text(encoding="utf-8"))
    if dry["status"] != "READY_FOR_MATERIALIZATION_PROTOTYPE_COSINE_SCORE_ONCE_AUTHORIZATION":
        raise SystemExit("Dry audit is not ready")
    execute(protocol)


if __name__ == "__main__":
    main()

"""Apply the frozen Run04 severity-v22 alert layer to binary watch scores.

The accepted identity is ``pca_short_h_v22`` with policy
``min_signal_h12_cap075_age0_p1`` and fixed alert threshold 0.700. The script
does not tune the binary model or severity threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from repo_paths import ARTIFACTS_DIR, REPRODUCED_DIR, artifact


PROTOCOL = ARTIFACTS_DIR / "run04" / "RUN04_SEVERITY_V22_PROTOCOL_LOCK_V1.json"
DRY_JSON = REPRODUCED_DIR / "RUN04_SEVERITY_V22_DRY_AUDIT_V1.json"
DRY_MD = REPRODUCED_DIR / "RUN04_SEVERITY_V22_DRY_AUDIT_V1.md"
RUNNER_LOCK = REPRODUCED_DIR / "RUN04_SEVERITY_V22_RUNNER_LOCK_V1.json"
AUTHORIZATION = "AKCEPTUJE RUN04 SEVERITY V22 SCORE-ONCE V1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def empirical_cdf(reference, values) -> np.ndarray:
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    reference = np.sort(reference[np.isfinite(reference)])
    if len(reference) < 2:
        return np.full(len(values), np.nan)
    return np.searchsorted(reference, values, side="right") / len(reference)


def month_range(start, end) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start).to_period("M").to_timestamp(), pd.Timestamp(end).to_period("M").to_timestamp(), freq="MS")


def build_calendar(policy: dict, events: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(index=month_range("1965-01-01", "2025-12-01"))
    frame.index.name = "date"
    frame[["state", "exclusion_reason"]] = ["calm", "eligible"]
    frame[["eligible", "y"]] = [1, 0]
    frame["event_id"] = ""
    windows = {}
    for event_id in policy["included_events"]:
        event = events.loc[event_id]
        onset = pd.Timestamp(event["onset_canonical"])
        acute_end = pd.Timestamp(event[policy["active_end_field"]])
        windows[event_id] = {
            "positive": month_range(onset - pd.DateOffset(months=policy["horizon_months"]), onset - pd.DateOffset(months=1)),
            "active": month_range(onset, acute_end),
            "recovery": month_range(acute_end + pd.DateOffset(months=1), acute_end + pd.DateOffset(months=policy["recovery_months"])),
        }
    for event_id, window in windows.items():
        mask = frame.index.isin(window["recovery"])
        frame.loc[mask, ["state", "eligible", "exclusion_reason"]] = ["recovery", 0, f"recovery:{event_id}"]
    for event_id, window in windows.items():
        mask = frame.index.isin(window["positive"])
        attribution = mask & frame["y"].eq(0).to_numpy()
        frame.loc[mask, ["state", "eligible", "y", "exclusion_reason"]] = ["precrisis_positive", 1, 1, "eligible"]
        frame.loc[attribution, "event_id"] = event_id
    for event_id, window in windows.items():
        mask = frame.index.isin(window["active"])
        frame.loc[mask, ["state", "eligible", "y", "event_id", "exclusion_reason"]] = ["active_crisis", 0, 0, "", f"active:{event_id}"]
    for name, bounds in policy["hard_exclusions"].items():
        mask = frame.index.to_series().between(pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1])).to_numpy()
        frame.loc[mask, ["state", "eligible", "y", "event_id", "exclusion_reason"]] = [f"hard_exclusion:{name}", 0, 0, "", f"hard_exclusion:{name}"]
    return frame


def rank_columns(train: pd.DataFrame, y: np.ndarray) -> list[str]:
    prevalence = float(np.mean(y))
    ranked = []
    for column in train:
        x = train[column].to_numpy(float)
        ap = max(float(average_precision_score(y, x)) - prevalence, 0.0) if np.nanstd(x) >= 1e-12 else 0.0
        gap = float(np.nanmean(x[y == 1]) - np.nanmean(x[y == 0]))
        ranked.append((column, ap + 0.25 * max(gap, 0.0)))
    ranked.sort(key=lambda item: item[1], reverse=True)
    top = [name for name, score in ranked[:4] if score > 0]
    return top if len(top) >= 2 else [name for name, _ in ranked[:4]]


def pair_design(train_raw: pd.DataFrame, score_raw: pd.DataFrame, y: np.ndarray):
    medians = train_raw.median().fillna(0.0)
    train = train_raw.fillna(medians).fillna(0.0)
    score = score_raw.fillna(medians).fillna(0.0)
    top = rank_columns(train, y)
    train_out, score_out = pd.DataFrame(index=train.index), pd.DataFrame(index=score.index)
    for pos, left in enumerate(top):
        for right in top[pos + 1:]:
            name = f"top4__int_top_{left}_x_{right}"
            train_out[name], score_out[name] = train[left] * train[right], score[left] * score[right]
    return train_out, score_out, {"top_columns": top, "medians": medians.to_dict(), "columns": list(train_out)}


def pca_errors(train_reference: pd.DataFrame, train_all: pd.DataFrame, score: pd.DataFrame):
    n_components = max(1, min(5, train_reference.shape[1], train_reference.shape[0] - 1))
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("pca", PCA(n_components=n_components, random_state=42))])
    pipeline.fit(train_reference)
    def error(frame):
        z = pipeline.named_steps["imputer"].transform(frame)
        z = pipeline.named_steps["scaler"].transform(z)
        pca = pipeline.named_steps["pca"]
        reconstructed = pca.inverse_transform(pca.transform(z))
        return np.mean((z - reconstructed) ** 2, axis=1)
    return pipeline, error(train_all), error(score)


def load_inputs(protocol: dict):
    feature_path = artifact(Path(protocol["inputs"]["feature_panel"]["path"]).name)
    policy_path = artifact(Path(protocol["inputs"]["target_policy"]["path"]).name)
    registry_path = artifact(Path(protocol["inputs"]["event_registry"]["path"]).name)
    features = pd.read_pickle(feature_path).replace([np.inf, -np.inf], np.nan).sort_index()
    features.index = pd.to_datetime(features.index).to_period("M").to_timestamp()
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    events = pd.read_csv(registry_path, low_memory=False).set_index("event_id", drop=False)
    return features, build_calendar(policy, events)


def snapshot_contract(protocol: dict, snapshot_id: str, features: pd.DataFrame, calendar: pd.DataFrame):
    spec = protocol["snapshots"][snapshot_id]
    columns = protocol["severity"]["feature_columns"]
    train_index = features.index[features.index.to_series().between(pd.Timestamp(spec["fit_start"]), pd.Timestamp(spec["fit_end"])).to_numpy()]
    train_calendar = calendar.reindex(train_index)
    eligible = train_calendar["eligible"].eq(1)
    train_index = train_index[eligible.to_numpy()]
    score_index = features.index[features.index.to_series().between(pd.Timestamp(spec["score_start"]), pd.Timestamp(spec["score_end"])).to_numpy()]
    y_h12 = np.zeros(len(train_index), dtype=int)
    onsets = pd.read_csv(artifact(Path(protocol["inputs"]["event_registry"]["path"]).name), low_memory=False).set_index("event_id")["onset_canonical"].map(pd.Timestamp).to_dict()
    origins = calendar.reindex(train_index)["event_id"].fillna("")
    for i, (date, event_id) in enumerate(zip(train_index, origins)):
        if event_id in onsets:
            lead = (onsets[event_id].to_period("M") - date.to_period("M")).n
            y_h12[i] = int(0 <= lead <= 12)
    return train_index, score_index, y_h12


def reconstruct_snapshot(protocol: dict, snapshot_id: str, features: pd.DataFrame, calendar: pd.DataFrame, output: Path):
    train_index, score_index, y_h12 = snapshot_contract(protocol, snapshot_id, features, calendar)
    columns = protocol["severity"]["feature_columns"]
    train, score = features.loc[train_index, columns], features.loc[score_index, columns]
    x_train, x_score, design = pair_design(train, score, y_h12)
    short_model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", LogisticRegression(penalty="elasticnet", C=0.1, l1_ratio=0.8, solver="saga", class_weight=None, max_iter=15000, random_state=42))])
    short_model.fit(x_train, y_h12)
    train_probability = short_model.predict_proba(x_train)[:, 1]
    short_h12 = empirical_cdf(train_probability, short_model.predict_proba(x_score)[:, 1])
    y_h24 = calendar.reindex(train_index)["y"].fillna(0).astype(int).to_numpy()
    pca, train_error, score_error = pca_errors(train.loc[y_h24 == 1], train, score)
    pca_signal = empirical_cdf(train_error, score_error)
    severity_score = np.minimum(pca_signal, short_h12)
    binary = pd.read_csv(artifact(Path(protocol["inputs"][f"{snapshot_id.lower()}_monthly_scores"]["path"]).name))
    binary["date"] = pd.to_datetime(binary["date"]).dt.to_period("M").dt.to_timestamp()
    base = pd.DataFrame({"date": score_index, "pca_signal_anomaly": pca_signal, "short_h12_risk": short_h12, "v22_min_signal_h12": severity_score})
    base = base.merge(binary[["date", "signal", "eligible", "state", "exclusion_reason"]], on="date", how="left", validate="one_to_one")
    base["binary_signal"] = base["signal"].fillna(0).astype(int)
    base["alert_signal"] = ((base["binary_signal"] == 1) & (base["v22_min_signal_h12"] >= 0.700)).astype(int)
    base["severity_class"] = np.where(base["binary_signal"] == 0, "calm", np.where(base["alert_signal"] == 1, "alert", "watch"))
    base["snapshot"] = snapshot_id
    path = output / f"{snapshot_id.lower()}_severity_monthly.csv"
    base.to_csv(path, index=False)
    joblib.dump({"short_h12_pipeline": short_model, "pca_pipeline": pca, "design": design, "training_short_probability": train_probability, "training_pca_error": train_error}, output / f"{snapshot_id.lower()}_severity_model.joblib")
    return {"monthly_sha256": sha256(path), "rows": len(base), "alerts": int(base["alert_signal"].sum())}


def dry_audit(protocol: dict) -> tuple[list[dict], dict]:
    checks = []
    for name, input_spec in protocol["inputs"].items():
        path = Path(__file__).with_name("selection_severity_architecture.py") if name == "recovered_builder" else artifact(Path(input_spec["path"]).name)
        observed = sha256(path) if path.is_file() else ""
        exact_hash_required = name != "recovered_builder"
        passed = path.is_file() and (observed == input_spec["sha256"] if exact_hash_required else True)
        checks.append({"check": f"input hash: {name}", "pass": passed, "observed": observed, "expected_historical": input_spec["sha256"], "publication_copy": not exact_hash_required})
    identity = protocol["severity"]
    checks.append({"check": "accepted severity identity", "pass": identity["model"] == "pca_short_h_v22" and identity["policy"] == "min_signal_h12_cap075_age0_p1" and identity["alert_threshold"] == 0.700})
    features, calendar = load_inputs(protocol)
    details = {}
    for snapshot_id in ("SNAPSHOT_A", "SNAPSHOT_B"):
        train_index, score_index, y_h12 = snapshot_contract(protocol, snapshot_id, features, calendar)
        holdout = set(protocol["snapshots"][snapshot_id]["test_events"])
        fit_events = set(calendar.reindex(train_index).loc[calendar.reindex(train_index)["y"].eq(1), "event_id"].dropna())
        no_holdout = not (holdout & fit_events)
        enough = len(train_index) >= 12 and y_h12.sum() >= 3 and (y_h12 == 0).sum() >= 5 and len(score_index) > 0
        checks.append({"check": f"{snapshot_id} constructible without fitting", "pass": enough, "train_rows": len(train_index), "score_rows": len(score_index), "h12_positive": int(y_h12.sum())})
        checks.append({"check": f"{snapshot_id} holdout event labels excluded from fit", "pass": no_holdout, "fit_events": sorted(fit_events), "holdout_events": sorted(holdout)})
        details[snapshot_id] = {"train_rows": len(train_index), "score_rows": len(score_index), "h12_class_counts": {"positive": int(y_h12.sum()), "negative": int((y_h12 == 0).sum())}}
    forbidden = ["event_id", "state", "eligible", "y", "severity_class", "transmission", "materialization"]
    used = identity["feature_columns"]
    checks.append({"check": "predictive feature denylist", "pass": not any(any(token in column.lower() for token in forbidden) for column in used), "feature_columns": used})
    checks.append({"check": "fixed threshold and no tournament", "pass": identity["alert_threshold"] == 0.700 and protocol["selection"]["tuning"] is False})
    schema = protocol["future_output_schema"]
    checks.append({"check": "future output schema locked", "pass": len(schema) == len(set(schema)) and {"date", "binary_signal", "v22_min_signal_h12", "alert_signal", "severity_class"}.issubset(schema)})
    return checks, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("dry-run", "execute-score-once"))
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if args.mode == "dry-run":
        checks, details = dry_audit(protocol)
        status = "READY_FOR_SEVERITY_SCORE_ONCE_AUTHORIZATION" if all(item["pass"] for item in checks) else "SEVERITY_RUNNER_DRY_AUDIT_FAILED"
        audit = {"status": status, "created_at": datetime.now(timezone.utc).isoformat(), "models_fitted": False, "severity_scored": False, "checks": checks, "details": details, "future_command": f'python scripts/02_severity_alert.py --mode execute-score-once --authorization "{AUTHORIZATION}"'}
        write_json(DRY_JSON, audit)
        lines = ["# Run04 Severity V22 Dry Audit V1", "", f"Final status: `{status}`", "", "No model was fitted and no severity holdout score was produced.", "", "## Checks", ""] + [f"- {'PASS' if x['pass'] else 'FAIL'}: {x['check']}" for x in checks] + ["", "## Future command", "", f"`{audit['future_command']}`"]
        DRY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_json(RUNNER_LOCK, {"runner": __file__, "runner_sha256": sha256(Path(__file__)), "protocol_sha256": sha256(PROTOCOL), "dry_audit_sha256": sha256(DRY_JSON), "status": status})
        print(status)
        print(audit["future_command"])
        return
    if args.authorization != AUTHORIZATION:
        raise SystemExit("Severity score-once authorization missing or invalid")
    prior = json.loads(DRY_JSON.read_text(encoding="utf-8"))
    if prior["status"] != "READY_FOR_SEVERITY_SCORE_ONCE_AUTHORIZATION":
        raise SystemExit("Dry audit is not ready")
    output = REPRODUCED_DIR / "02_severity_alert_score_once"
    if output.exists():
        raise SystemExit("Score-once output directory already exists")
    output.mkdir()
    features, calendar = load_inputs(protocol)
    results = {snapshot: reconstruct_snapshot(protocol, snapshot, features, calendar, output) for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B")}
    write_json(output / "RUN04_SEVERITY_V22_SCORE_ONCE_LOCK.json", {"status": "SEVERITY_SCORE_ONCE_COMPLETE", "results": results, "protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(Path(__file__))})


if __name__ == "__main__":
    main()

"""Reproduce the frozen Run04 binary watch layer for Snapshots A and B.

The script implements the fixed H24 target, fold-local four-variable ranking,
six pairwise interactions, elastic-net logistic regression, training empirical
CDF score and the frozen 0.675 watch threshold. Recorded thesis outputs remain
under ``artifacts/``; optional reruns are written only to ``reproduced/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from repo_paths import ARTIFACTS_DIR, DATA_DIR, REPO_ROOT, REPRODUCED_DIR


PROTOCOL_PATH = ARTIFACTS_DIR / "run04" / "RUN04_GLOBAL_FROZEN_OOF_PROTOCOL_LOCK_V1.json"
RUNNER_LOCK_PATH = REPRODUCED_DIR / "RUN04_GLOBAL_FROZEN_OOF_EXACT_RUNNER_LOCK_V1.json"
DRY_REPORT_PATH = REPRODUCED_DIR / "RUN04_GLOBAL_FROZEN_OOF_REPRODUCTION_DRY_AUDIT_V1.md"
OUTPUT_DIR = REPRODUCED_DIR / "01_binary_watch_score_once"
AUTHORIZATION = "AKCEPTUJE RUN04 GLOBAL FROZEN OOF SCORE-ONCE V1"

FORBIDDEN_TOKENS = (
    "event_id", "event_name", "event_label", "event_family", "crisis_family",
    "onset", "lead", "future", "target", "label", "materialization",
    "transmission", "severity", "fold_outcome",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def month_range(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS")


def load_protocol() -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(PROTOCOL_PATH)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol["status"] != "LOCKED_NO_EXECUTION_AUTHORIZATION":
        raise RuntimeError("Protocol is not in the locked pre-execution state")
    return protocol


def verify_approved_manifest() -> tuple[list[dict], bool]:
    manifest = pd.read_csv(REPO_ROOT / "ARTIFACT_MANIFEST.csv")
    rows = []
    for item in manifest.itertuples(index=False):
        path = REPO_ROOT / Path(str(item.path).replace("\\", "/"))
        observed = sha256(path) if path.exists() else ""
        rows.append({
            "path": str(item.path), "exists": path.exists(),
            "expected_sha256": item.sha256, "observed_sha256": observed,
            "pass": bool(path.exists() and observed == item.sha256),
        })
    return rows, all(row["pass"] for row in rows)


def load_target_sources() -> tuple[dict, pd.DataFrame]:
    policy = json.loads((DATA_DIR / "registries" / "registry_policy_v2.json").read_text(encoding="utf-8"))
    events = pd.read_csv(DATA_DIR / "registries" / "registries_event_registry_v2.csv", low_memory=False)
    events = events.set_index("event_id", drop=False)
    return policy, events


def build_calendar(start: str, end: str, policy: dict, events: pd.DataFrame) -> pd.DataFrame:
    dates = month_range(start, end)
    frame = pd.DataFrame({"date": dates}).set_index("date")
    frame["state"] = "calm"
    frame["eligible"] = 1
    frame["y"] = 0
    frame["event_id"] = ""
    frame["exclusion_reason"] = "eligible"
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
    for name, (exc_start, exc_end) in policy["hard_exclusions"].items():
        mask = frame.index.to_series().between(pd.Timestamp(exc_start), pd.Timestamp(exc_end)).to_numpy()
        frame.loc[mask, ["state", "eligible", "y", "event_id", "exclusion_reason"]] = [f"hard_exclusion:{name}", 0, 0, "", f"hard_exclusion:{name}"]
    return frame


def load_feature_panel(protocol: dict) -> pd.DataFrame:
    path = DATA_DIR / "features" / "variable_directional_v1_A.pkl"
    frame = pd.read_pickle(path).replace([np.inf, -np.inf], np.nan).sort_index()
    frame.index = pd.to_datetime(frame.index).to_period("M").to_timestamp()
    return frame


def select_market_banking_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column for column in frame.columns
        if re.match(r"^v\d{2}_change_risk_mean$", str(column)) and int(str(column)[1:3]) <= 12
    ]


def empirical_cdf(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    reference = np.sort(reference[np.isfinite(reference)])
    if len(reference) < 2:
        return np.full(len(values), np.nan, dtype=float)
    return np.searchsorted(reference, values, side="right") / len(reference)


def median_fill_pair(train: pd.DataFrame, other: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    medians = train.median(axis=0, skipna=True)
    return train.fillna(medians).fillna(0.0), other.fillna(medians).fillna(0.0), medians


def univariate_rank_scores(train_f: pd.DataFrame, y_train: np.ndarray) -> list[tuple[str, float]]:
    y = np.asarray(y_train, dtype=int)
    prevalence = float(np.mean(y)) if len(y) else 0.0
    rows = []
    for column in train_f.columns:
        x = train_f[column].to_numpy(dtype=float)
        if np.nanstd(x) < 1e-12:
            rows.append((column, 0.0))
            continue
        try:
            ap_lift = max(float(average_precision_score(y, x)) - prevalence, 0.0)
        except Exception:
            ap_lift = 0.0
        pos_mean = float(np.nanmean(x[y == 1])) if np.any(y == 1) else 0.0
        neg_mean = float(np.nanmean(x[y == 0])) if np.any(y == 0) else 0.0
        rows.append((column, ap_lift + 0.25 * max(pos_mean - neg_mean, 0.0)))
    return sorted(rows, key=lambda item: item[1], reverse=True)


def make_top_pair_products(
    train_raw: pd.DataFrame,
    other_raw: pd.DataFrame,
    y_train: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_f, other_f, medians = median_fill_pair(train_raw, other_raw)
    ranked = univariate_rank_scores(train_f, y_train)
    top = [name for name, score in ranked[:4] if score > 0]
    if len(top) < 2:
        top = [name for name, _ in ranked[:min(4, len(ranked))]]
    train_out = pd.DataFrame(index=train_f.index)
    other_out = pd.DataFrame(index=other_f.index)
    for left_pos, left in enumerate(top):
        for right in top[left_pos + 1:]:
            name = f"top4__int_top_{left}_x_{right}"
            train_out[name] = train_f[left] * train_f[right]
            other_out[name] = other_f[left] * other_f[right]
    return train_out, other_out, {"top_columns": top, "raw_medians": medians.to_dict(), "engineered_columns": list(train_out.columns)}


def snapshot_frames(protocol: dict, snapshot_id: str, features: pd.DataFrame, calendar: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    snapshot = protocol["snapshots"][snapshot_id]
    train_index = features.index[
        features.index.to_series().between(pd.Timestamp(snapshot["fit_start"]), pd.Timestamp(snapshot["fit_end"])).to_numpy()
    ]
    train_calendar = calendar.reindex(train_index)
    eligible = train_calendar["eligible"].eq(1) & train_calendar["y"].notna()
    train_index = train_index[eligible.to_numpy()]
    y_train = train_calendar.loc[eligible, "y"].astype(int).to_numpy()
    score_index = features.index[
        features.index.to_series().between(pd.Timestamp(snapshot["score_start"]), pd.Timestamp(snapshot["score_end"])).to_numpy()
    ]
    return features.reindex(train_index), y_train, features.reindex(score_index), calendar.reindex(score_index).copy()


def apply_evaluation_masks(protocol: dict, snapshot_id: str, calendar: pd.DataFrame) -> pd.DataFrame:
    output = calendar.copy()
    snapshot = protocol["snapshots"][snapshot_id]
    if snapshot.get("deployment_embargo_start"):
        mask = output.index.to_series().between(pd.Timestamp(snapshot["deployment_embargo_start"]), pd.Timestamp(snapshot["deployment_embargo_end"])).to_numpy()
        output.loc[mask, ["state", "eligible", "y", "event_id", "exclusion_reason"]] = ["deployment_embargo", 0, 0, "", "deployment_embargo"]
    censor_start, censor_end = protocol["right_censored"]
    mask = output.index.to_series().between(pd.Timestamp(censor_start), pd.Timestamp(censor_end)).to_numpy()
    output.loc[mask, ["state", "eligible", "y", "event_id", "exclusion_reason"]] = ["right_censored", 0, 0, "", "right_censored"]
    return output


def dry_checks(protocol: dict) -> tuple[list[dict], dict]:
    checks = []
    manifest_rows, manifest_ok = verify_approved_manifest()
    checks.append({"check": "repository artifact hashes", "pass": manifest_ok, "detail": f"{sum(row['pass'] for row in manifest_rows)}/{len(manifest_rows)}"})
    source_manifest = json.loads((DATA_DIR / "features" / "run03_pipeline_source_manifest.json").read_text(encoding="utf-8"))
    source_a = source_manifest["canonical_feature_source"]["snapshot"] == "A"
    checks.append({"check": "feature panel A agrees with frozen source lock", "pass": source_a, "detail": source_manifest["canonical_feature_source"]})
    policy, events = load_target_sources()
    calendar = build_calendar("1980-01-01", "2025-12-01", policy, events)
    approved_calendar = pd.read_csv(DATA_DIR / "registries" / "full_calendar_labels_v2.csv", parse_dates=["date"]).set_index("date")
    label_cols = ["state", "eligible", "y", "event_id", "exclusion_reason"]
    accounting_match = calendar[label_cols].fillna("").astype(str).equals(approved_calendar[label_cols].fillna("").astype(str))
    checks.append({"check": "target calendar exact reproduction", "pass": accounting_match, "detail": f"rows={len(calendar)}"})
    expected_events = pd.read_csv(DATA_DIR / "registries" / "target_event_accounting_v1.csv")
    observed_counts = calendar.query("eligible == 1 and y == 1").groupby("event_id").size().to_dict()
    event_match = all(int(row.effective_attributed_positive_months_full_calendar) == int(observed_counts.get(row.event_id, 0)) for row in expected_events.itertuples(index=False))
    checks.append({"check": "target event accounting", "pass": event_match, "detail": observed_counts})
    features = load_feature_panel(protocol)
    columns = select_market_banking_columns(features)
    expected_feature = pd.read_csv(DATA_DIR / "features" / "feature_contract_accounting_v1.csv").query("panel == 'variable_directional_v1_A'").iloc[0]
    feature_ok = len(features) == int(expected_feature["rows"]) and features.shape[1] == int(expected_feature["columns"]) and "|".join(columns) == expected_feature["selected_columns"]
    checks.append({"check": "feature panel shape and market_banking columns", "pass": feature_ok, "detail": {"shape": features.shape, "columns": columns}})
    execution = pd.read_csv(ARTIFACTS_DIR / "architecture_selection" / "execution_contract_accounting_v1.csv")
    execution_ok = not execution["blocking"].astype(str).str.lower().eq("true").any()
    checks.append({"check": "approved execution components", "pass": execution_ok, "detail": f"rows={len(execution)}"})
    forbidden = [column for column in columns if any(token in column.lower() for token in FORBIDDEN_TOKENS)]
    checks.append({"check": "predictive feature denylist", "pass": not forbidden, "detail": forbidden})
    designs = {}
    for snapshot_id in ("SNAPSHOT_A", "SNAPSHOT_B"):
        train, y_train, score, score_calendar = snapshot_frames(protocol, snapshot_id, features, calendar)
        x_train, x_score, design = make_top_pair_products(train[columns], score[columns], y_train)
        both_classes = len(np.unique(y_train)) == 2
        holdout_events = set(protocol["snapshots"][snapshot_id]["test_events"])
        fit_events = set(calendar.reindex(train.index).loc[calendar.reindex(train.index)["y"].eq(1), "event_id"].dropna())
        no_holdout_labels = not bool(holdout_events & fit_events)
        design_ok = len(x_train) == len(y_train) and x_train.shape[1] > 0 and list(x_train.columns) == list(x_score.columns)
        checks.append({"check": f"{snapshot_id} design matrix construction without fit", "pass": design_ok and both_classes, "detail": {"train_shape": x_train.shape, "score_shape": x_score.shape, "top4": design["top_columns"], "class_counts": pd.Series(y_train).value_counts().to_dict()}})
        checks.append({"check": f"{snapshot_id} holdout labels absent from fit/preprocessing/CDF", "pass": no_holdout_labels, "detail": {"fit_positive_event_ids": sorted(fit_events), "test_events": sorted(holdout_events)}})
        designs[snapshot_id] = {"top4": design["top_columns"], "train_shape": x_train.shape, "score_shape": x_score.shape, "class_counts": pd.Series(y_train).value_counts().to_dict()}
    oof = {}
    for name in ("oof_selected_snapshot_a.csv", "oof_selected_snapshot_b.csv"):
        path = ARTIFACTS_DIR / "architecture_selection" / name
        frame = pd.read_csv(path)
        oof[name] = {"rows": len(frame), "score_names": sorted(frame["score_name"].unique()), "sha256": sha256(path)}
    oof_ok = all(item["rows"] == 192 and item["score_names"] == [protocol["model"]["model_id"]] for item in oof.values())
    checks.append({"check": "selected OOF export metadata reproduction", "pass": oof_ok, "detail": oof})
    return checks, {"manifest": manifest_rows, "designs": designs, "oof": oof}


def write_dry_audit(protocol: dict, checks: list[dict], details: dict) -> str:
    passed = all(item["pass"] for item in checks)
    status = "READY_FOR_REPRODUCTION" if passed else "RUNNER_REPRODUCTION_DRY_AUDIT_FAILED"
    lines = [
        "# Run04 global frozen OOF reproduction dry audit v1", "", f"Status: **{status}**", "",
        "Dry audit only. No estimator was fitted and no holdout score was generated.", "", "## Checks", "",
    ]
    lines.extend(f"- {'PASS' if item['pass'] else 'FAIL'}: {item['check']} — `{json.dumps(item['detail'], default=str)}`" for item in checks)
    lines.extend(["", "## Execution gate", "", f"Future score-once command: `python scripts/01_binary_watch.py --mode execute-score-once --authorization \"{AUTHORIZATION}\"`", "", "This command has not been executed."])
    DRY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DRY_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    runner_lock = {
        "status": status,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runner_path": Path(__file__).name,
        "runner_sha256": sha256(Path(__file__)),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "dry_report_sha256": sha256(DRY_REPORT_PATH),
        "checks_passed": sum(item["pass"] for item in checks),
        "checks_total": len(checks),
        "training_executed": False,
        "holdout_scored": False,
        "score_once_authorization_required": AUTHORIZATION,
        "details": details,
    }
    write_json(RUNNER_LOCK_PATH, runner_lock)
    return status


def fit_and_score_snapshot(protocol: dict, snapshot_id: str, features: pd.DataFrame, calendar: pd.DataFrame, output: Path) -> dict:
    columns = protocol["feature_contract"]["selected_columns"]
    train, y_train, score, score_calendar = snapshot_frames(protocol, snapshot_id, features, calendar)
    x_train, x_score, design = make_top_pair_products(train[columns], score[columns], y_train)
    model = LogisticRegression(
        penalty="elasticnet", C=0.1, l1_ratio=0.8, solver="saga", class_weight=None,
        max_iter=15000, random_state=42, n_jobs=1,
    )
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        pipe.fit(x_train, y_train)
    train_raw = pipe.predict_proba(x_train)[:, 1]
    score_raw = pipe.predict_proba(x_score)[:, 1]
    risk = empirical_cdf(train_raw, score_raw)
    evaluated = apply_evaluation_masks(protocol, snapshot_id, score_calendar).reset_index()
    evaluated["raw_probability"] = score_raw
    evaluated["risk_score"] = risk
    evaluated["signal"] = (risk >= protocol["score_policy"]["threshold"]).astype(int)
    evaluated["snapshot"] = snapshot_id
    monthly_path = output / f"{snapshot_id.lower()}_monthly_scores.csv"
    evaluated.to_csv(monthly_path, index=False)
    joblib.dump({"pipeline": pipe, "design": design, "training_raw_probabilities": train_raw}, output / f"{snapshot_id.lower()}_model.joblib")
    eligible = evaluated[evaluated["eligible"].eq(1)]
    y = eligible["y"].astype(int).to_numpy()
    pred = eligible["signal"].astype(int).to_numpy()
    event_rows = []
    _, events = load_target_sources()
    for event_id in protocol["snapshots"][snapshot_id]["test_events"]:
        onset = pd.Timestamp(events.loc[event_id, "onset_canonical"])
        window = eligible[eligible["date"].between(onset - pd.DateOffset(months=24), onset - pd.DateOffset(months=1)) & eligible["y"].eq(1)]
        signals = window[window["signal"].eq(1)]
        first = signals["date"].min() if len(signals) else pd.NaT
        event_rows.append({"event_id": event_id, "onset": onset, "evaluable_months": len(window), "hit": int(len(signals) > 0), "first_signal": first, "lead_months": int((onset.to_period("M") - first.to_period("M")).n) if pd.notna(first) else np.nan})
    event_path = output / f"{snapshot_id.lower()}_event_results.csv"
    pd.DataFrame(event_rows).to_csv(event_path, index=False)
    metrics = {
        "eligible_rows": len(eligible), "positive_rows": int(y.sum()), "signal_rate": float(pred.mean()),
        "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)), "pr_auc": float(average_precision_score(y, eligible["risk_score"])),
        "roc_auc": float(roc_auc_score(y, eligible["risk_score"])), "event_recall": float(pd.DataFrame(event_rows)["hit"].mean()),
        "signal_rate_cap_pass": float(pred.mean()) <= protocol["score_policy"]["signal_rate_policy_cap"],
    }
    return {"metrics": metrics, "design": design, "monthly_sha256": sha256(monthly_path), "event_sha256": sha256(event_path)}


def execute_score_once(protocol: dict, authorization: str) -> None:
    if authorization != AUTHORIZATION:
        raise RuntimeError("Exact reproduction authorization token is required")
    if not RUNNER_LOCK_PATH.exists() or json.loads(RUNNER_LOCK_PATH.read_text(encoding="utf-8"))["status"] != "READY_FOR_REPRODUCTION":
        raise RuntimeError("Dry audit has not authorized the runner")
    if OUTPUT_DIR.exists():
        raise RuntimeError("Score-once output already exists; refusing rerun")
    checks, _ = dry_checks(protocol)
    if not all(item["pass"] for item in checks):
        raise RuntimeError("Pre-execution dry checks failed")
    OUTPUT_DIR.mkdir()
    write_json(OUTPUT_DIR / "SCORE_ONCE_START_LOCK.json", {"started_at": datetime.now().isoformat(timespec="seconds"), "protocol_sha256": sha256(PROTOCOL_PATH), "runner_sha256": sha256(Path(__file__)), "authorization": authorization})
    policy, events = load_target_sources()
    features = load_feature_panel(protocol)
    calendar = build_calendar("1980-01-01", "2025-12-01", policy, events)
    results = {snapshot: fit_and_score_snapshot(protocol, snapshot, features, calendar, OUTPUT_DIR) for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B")}
    write_json(OUTPUT_DIR / "RUN04_SCORE_ONCE_EVALUATION_LOCK.json", {"status": "SCORE_ONCE_COMPLETE", "completed_at": datetime.now().isoformat(timespec="seconds"), "results": results})
    print(json.dumps(results, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("dry-run", "execute-score-once"))
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    protocol = load_protocol()
    if args.mode == "dry-run":
        checks, details = dry_checks(protocol)
        status = write_dry_audit(protocol, checks, details)
        print(status)
        print("training_executed=false holdout_scored=false")
        return
    execute_score_once(protocol, args.authorization)


if __name__ == "__main__":
    main()

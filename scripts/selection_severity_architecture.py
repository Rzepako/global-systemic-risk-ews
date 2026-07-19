#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run 03 global severity layer v2.2
===============================

Purpose
-------
Build the first informational layer above the already closed Run 03 global
binary EWS model. This script does NOT search for a new binary model. It keeps
that layer fixed and tests alert policies that split binary signals into:

    calm / watch / alert

Working interpretation
----------------------
calm  = no selected binary signal
watch = selected binary signal, but no alert trigger
alert = selected binary signal plus an additional severity trigger

Alert is evaluated as higher intensity / closer proximity of unrealized systemic
risk. It does not need to be economically labelled yet. Transmission and
materialization channels come later.

Tested alert families
---------------------
Focused V2.2 sweep around the V2.1 winner:
- PCA signal-manifold anomaly combined with short-H=12 proximity.
- 5 score definitions: min, geometric mean, and three weighted means.
- 5 thresholds.
- 5 cap/gating/persistence variants.
This keeps the sweep small and interpretive while checking whether the chosen
alert policy can be sharpened toward a 6-12 month warning role.

Status
------
Development audit. This is not an independent final external validation
lock.

Expected prior outputs
----------------------
- selection_binary_architecture/oof_top*.csv  OR ability to import and rebuild
  selection_binary_architecture.py
- run03_binary_layer_decision_audit/binary_layer_selected_policies.csv

Outputs
-------
- run03_global_severity_layer_v22/severity_policy_leaderboard.csv
- run03_global_severity_layer_v22/severity_cross_snapshot_summary.csv
- run03_global_severity_layer_v22/monthly_global_severity.csv
- run03_global_severity_layer_v22/event_severity_matrix.csv
- run03_global_severity_layer_v22/severity_event_paths.csv
- run03_global_severity_layer_v22/severity_component_scores.csv
- run03_global_severity_layer_v22/severity_errors.csv
- run03_global_severity_layer_v22/RUN03_GLOBAL_SEVERITY_LAYER_V22_REPORT.md
- run03_global_severity_layer_v22/RUN03_GLOBAL_SEVERITY_LAYER_V22_LOCK.json
"""

from __future__ import annotations

import hashlib
import json
import math
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run03_global_severity_layer_v22"
ABOM_DIR = ROOT / "selection_binary_architecture"
BINARY_DIR = ROOT / "run03_binary_layer_decision_audit"
V3_DIR = ROOT / "run03_clean_final_duel_v3"

SELECTED_SCORE_NAME = "ablogit_market_banking_change_mean_top_pairs_k4_elasticnet_C0.1_r0.8"
SELECTED_FEATURE_SET = "market_banking_change_mean"
SELECTED_PROFILE = "variable_directional_v1"
SELECTED_POLICY_CAP = 0.40
SELECTED_POLICY_VARIANT = "single_threshold"
SELECTED_CRITERION = "balanced_month_event_under_cap"
DEFAULT_BINARY_THRESHOLD = 0.675
SNAPSHOTS = ("A", "B")

# Binary signal requires 3+ months for event coverage. Alert is sharper, so the
# primary event-alert definition is at least one alert month; 2+ is reported as
# a robustness field.
MIN_WATCH_EVENT_MONTHS = 3
MIN_ALERT_EVENT_MONTHS = 1
MIN_ALERT_EVENT_MONTHS_ROBUST = 2

# Alert should be materially narrower than watch. The selected watch policy has
# signal rate ~= 0.396. V2.2 is a focused parameter sweep around the V2.1
# winner (PCA short-H12 severity), not a new broad architecture search.
# Candidate budget before A/B snapshots: 5 score definitions x 5 thresholds x
# 5 policy variants = 125 definitions.
ALERT_CAPS = (0.075, 0.10, 0.125, 0.15, 0.20)
ALERT_THRESHOLDS = (0.60, 0.65, 0.70, 0.75, 0.80)
SHORT_HORIZONS = (6, 12)
V22_POLICY_VARIANTS = (
    # label, cap, min_signal_age, persistence_months
    ("cap075_age0_p1", 0.075, 0, 1),
    ("cap100_age0_p1", 0.100, 0, 1),
    ("cap150_age0_p1", 0.150, 0, 1),
    ("cap150_age1_p1", 0.150, 1, 1),
    ("cap150_age0_p2", 0.150, 0, 2),
)

# Canonical global event onsets. Local registries or binary audit outputs can
# override/fill these if available.
FALLBACK_EVENT_ONSETS = {
    "EVT_GLB_1990_NORDIC_BANKING": "1990-07-01",
    "EVT_GLB_1994_TEQUILA": "1994-12-01",
    "EVT_GLB_1997_ASIAN": "1997-07-01",
    "EVT_GLB_2007_GFC": "2007-08-01",
    "EVT_GLB_2010_EURO_DEBT": "2010-05-01",
    "EVT_GLB_2023_BANK_STRESS": "2023-03-01",
}

# The severity layer itself is deliberately not forced into these labels. They
# are kept here as a guardrail for later transmission/materialization layers.
CANONICAL_VARIABLE_GROUPS = ("market", "banking", "macroeconomic")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df is None or df.empty:
        return "_No rows._"
    show = df.head(max_rows) if max_rows is not None else df
    try:
        return show.to_markdown(index=False)
    except Exception:
        return show.to_string(index=False)


def to_month(ts: Any) -> pd.Timestamp:
    value = pd.to_datetime(ts, errors="coerce")
    if pd.isna(value):
        return pd.NaT
    return value.to_period("M").to_timestamp()


def month_diff(later: pd.Timestamp, earlier: pd.Timestamp) -> int | float:
    if pd.isna(later) or pd.isna(earlier):
        return float("nan")
    later = to_month(later)
    earlier = to_month(earlier)
    return int((later.year - earlier.year) * 12 + later.month - earlier.month)


def safe_auc(y: Iterable[int], score: Iterable[float], metric: str) -> float:
    y_arr = np.asarray(list(y), dtype=int)
    s_arr = np.asarray(list(score), dtype=float)
    mask = np.isfinite(s_arr)
    y_arr = y_arr[mask]
    s_arr = s_arr[mask]
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return float("nan")
    try:
        if metric == "pr":
            return float(average_precision_score(y_arr, s_arr))
        if metric == "roc":
            return float(roc_auc_score(y_arr, s_arr))
    except Exception:
        return float("nan")
    raise ValueError(metric)


def empirical_cdf(train_values: Iterable[float], test_values: Iterable[float]) -> np.ndarray:
    train = np.asarray(list(train_values), dtype=float)
    test = np.asarray(list(test_values), dtype=float)
    train = train[np.isfinite(train)]
    if len(train) == 0:
        return np.zeros(len(test), dtype=float)
    train = np.sort(train)
    return np.searchsorted(train, test, side="right") / float(len(train))


def ensure_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def discover_event_onsets() -> tuple[dict[str, pd.Timestamp], pd.DataFrame]:
    rows: list[dict[str, Any]] = []

    # Prefer compact audit output if present because it already contains the
    # evaluated global events only.
    compact = read_csv(BINARY_DIR / "binary_layer_event_compact.csv")
    if not compact.empty and {"event_id", "onset_date"}.issubset(compact.columns):
        for event_id, group in compact.groupby("event_id"):
            onset = pd.to_datetime(group["onset_date"].dropna().astype(str).iloc[0], errors="coerce") if group["onset_date"].notna().any() else pd.NaT
            if not pd.isna(onset):
                rows.append({"event_id": str(event_id), "onset_date": to_month(onset), "registry_source": "binary_layer_event_compact"})

    # Fallbacks fill gaps and make the script portable across partial folders.
    existing = {r["event_id"] for r in rows}
    for event_id, onset in FALLBACK_EVENT_ONSETS.items():
        if event_id not in existing:
            rows.append({"event_id": event_id, "onset_date": to_month(onset), "registry_source": "built_in_fallback_canonical_onsets"})

    reg = pd.DataFrame(rows).drop_duplicates("event_id", keep="first").sort_values("event_id").reset_index(drop=True)
    onsets = {r.event_id: pd.Timestamp(r.onset_date) for r in reg.itertuples(index=False)}
    return onsets, reg


def load_selected_policy_threshold() -> tuple[float, pd.DataFrame]:
    selected = read_csv(BINARY_DIR / "binary_layer_selected_policies.csv")
    if not selected.empty:
        df = selected.copy()
        for c in ("policy_cap", "threshold"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        mask = pd.Series(True, index=df.index)
        if "decision_role" in df.columns:
            mask &= df["decision_role"].astype(str).eq("MAIN_BINARY_MODEL_OPERATING_POLICY")
        if "score_name" in df.columns:
            mask &= df["score_name"].astype(str).eq(SELECTED_SCORE_NAME)
        if "policy_cap" in df.columns:
            mask &= np.isclose(df["policy_cap"], SELECTED_POLICY_CAP, atol=1e-8, rtol=0)
        if "policy_variant" in df.columns:
            mask &= df["policy_variant"].astype(str).eq(SELECTED_POLICY_VARIANT)
        if "criterion_family" in df.columns:
            mask &= df["criterion_family"].astype(str).eq(SELECTED_CRITERION)
        row = df[mask].head(1)
        if not row.empty and "threshold" in row.columns and pd.notna(row["threshold"].iloc[0]):
            return float(row["threshold"].iloc[0]), row

    # Secondary source.
    policy = read_csv(ABOM_DIR / "architecture_sweep_policy_frontier.csv")
    if not policy.empty:
        df = policy.copy()
        df = ensure_numeric(df, ["policy_cap", "threshold"])
        crit_col = "criterion" if "criterion" in df.columns else "criterion_family"
        mask = (
            df.get("score_name", pd.Series("", index=df.index)).astype(str).eq(SELECTED_SCORE_NAME)
            & np.isclose(df.get("policy_cap", pd.Series(np.nan, index=df.index)), SELECTED_POLICY_CAP, atol=1e-8, rtol=0)
            & df.get("policy_variant", pd.Series("", index=df.index)).astype(str).eq(SELECTED_POLICY_VARIANT)
            & df.get(crit_col, pd.Series("", index=df.index)).astype(str).eq(SELECTED_CRITERION)
            & df.get("status", pd.Series("PASS", index=df.index)).fillna("PASS").astype(str).eq("PASS")
        )
        row = df[mask].sort_values(["snapshot"] if "snapshot" in df.columns else df.columns[:1].tolist()).head(1)
        if not row.empty and pd.notna(row["threshold"].iloc[0]):
            return float(row["threshold"].iloc[0]), row

    return DEFAULT_BINARY_THRESHOLD, pd.DataFrame()


def find_selected_oof_files() -> list[Path]:
    files = sorted(ABOM_DIR.glob("oof_top*.csv"))
    out: list[Path] = []
    for path in files:
        try:
            sample = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        if "score_name" in sample.columns and sample["score_name"].astype(str).eq(SELECTED_SCORE_NAME).any():
            out.append(path)
    return out


def make_selected_architecture_sweep_candidate(snapshot: str):
    import selection_binary_architecture as abom

    payload = {
        "run": "run03_global_severity_layer_v22",
        "snapshot": snapshot,
        "raw_profile": SELECTED_PROFILE,
        "raw_feature_set": SELECTED_FEATURE_SET,
        "include_raw": False,
        "interaction_mode": "top_pairs_k4",
        "stack_mode": "none",
        "penalty": "elasticnet",
        "C": 0.10,
        "l1_ratio": 0.80,
        "class_weight": None,
    }
    cid = abom.stable_id(payload) if hasattr(abom, "stable_id") else hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return abom.ArchitectureSweepCandidate(
        candidate_id=cid,
        snapshot=snapshot,
        raw_profile=SELECTED_PROFILE,
        raw_feature_set=SELECTED_FEATURE_SET,
        include_raw=False,
        interaction_mode="top_pairs_k4",
        stack_mode="none",
        penalty="elasticnet",
        C=0.10,
        l1_ratio=0.80,
        class_weight=None,
    )


def rebuild_selected_oof() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    pieces: list[pd.DataFrame] = []
    try:
        import selection_binary_architecture as abom
    except Exception as exc:
        return pd.DataFrame(), [{"stage": "import_architecture_sweep", "error": repr(exc), "traceback": traceback.format_exc()}]

    for snapshot in SNAPSHOTS:
        try:
            cand = make_selected_architecture_sweep_candidate(snapshot)
            oof, audit, blocks, metrics = abom.build_fullcalendar_oof(cand)
            oof = oof.copy()
            # Override the generated score name if candidate_id changed; the
            # score_name property is deterministic given the model definition.
            oof["score_name"] = SELECTED_SCORE_NAME
            oof["snapshot"] = snapshot
            pieces.append(oof)
        except Exception as exc:
            errors.append({"stage": "rebuild_selected_oof", "snapshot": snapshot, "error": repr(exc), "traceback": traceback.format_exc()})
    if pieces:
        return pd.concat(pieces, ignore_index=True), errors
    return pd.DataFrame(), errors


def load_selected_oof() -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    files = find_selected_oof_files()
    pieces: list[pd.DataFrame] = []
    for path in files:
        df = read_csv(path)
        if df.empty:
            continue
        df = df[df["score_name"].astype(str).eq(SELECTED_SCORE_NAME)].copy()
        if not df.empty:
            df["source_file"] = str(path.name)
            pieces.append(df)
    if pieces:
        oof = pd.concat(pieces, ignore_index=True)
        return oof, [], "architecture_sweep_oof_exports"
    rebuilt, errors = rebuild_selected_oof()
    if not rebuilt.empty:
        return rebuilt, errors, "rebuilt_from_architecture_sweep_script"
    return pd.DataFrame(), errors, "missing"


def smooth_and_apply_binary(oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for snapshot, g in oof.groupby("snapshot", sort=True):
        x = g.copy().sort_values("date").reset_index(drop=True)
        x["risk_score"] = pd.to_numeric(x["risk_score"], errors="coerce")
        x["smoothed_risk"] = x["risk_score"].ewm(alpha=0.3, adjust=False).mean()
        if SELECTED_POLICY_VARIANT == "persistent_2m":
            consecutive = 0
            signal: list[int] = []
            for value in x["smoothed_risk"].to_numpy(dtype=float):
                if value >= threshold:
                    consecutive += 1
                    signal.append(int(consecutive >= 2))
                else:
                    consecutive = 0
                    signal.append(0)
            x["binary_signal"] = signal
        else:
            x["binary_signal"] = (x["smoothed_risk"] >= threshold).astype(int)
        rows.append(x)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out


def annotate_event_leads(frame: pd.DataFrame, onsets: dict[str, pd.Timestamp]) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    out["event_id"] = out.get("event_origin", "NO_EVENT").astype(str).replace({"nan": "NO_EVENT", "": "NO_EVENT"})
    out["onset_date"] = out["event_id"].map(onsets)
    out["lead_months"] = [month_diff(onset, date) if pd.notna(onset) else np.nan for onset, date in zip(out["onset_date"], out["date"])]
    out["is_event_month"] = out["event_id"].ne("NO_EVENT") & out["event_id"].isin(onsets)
    for h in SHORT_HORIZONS:
        out[f"target_h{h}"] = (out["is_event_month"] & out["lead_months"].between(0, h, inclusive="both")).astype(int)
    out["target_h18"] = (out["is_event_month"] & out["lead_months"].between(0, 18, inclusive="both")).astype(int)
    out["target_pre24"] = (out["is_event_month"] & out["lead_months"].between(0, 24, inclusive="both")).astype(int)
    return out


def build_short_h_oof(horizon: int, onsets: dict[str, pd.Timestamp]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fold-safe short-H sparse interaction logit using the selected design.

    It reuses the architecture_sweep design builder, but replaces the training label by
    short-H proximity labels. Validation scores remain OOF relative to annual
    rolling blocks. This is a challenger, not the main binary model.
    """
    errors: list[dict[str, Any]] = []
    pieces: list[pd.DataFrame] = []
    try:
        import selection_binary_architecture as abom
        import run03_fullcalendar_score_policy_retest as fc
    except Exception as exc:
        return pd.DataFrame(), [{"stage": f"short_h_import_h{horizon}", "error": repr(exc), "traceback": traceback.format_exc()}]

    for snapshot in SNAPSHOTS:
        try:
            cand = make_selected_architecture_sweep_candidate(snapshot)
            pool = abom.load_feature_pool(snapshot)
            calendar = fc.normalize_calendar(pool[SELECTED_PROFILE])
            calendar = calendar.copy()
            idx_all = pool[SELECTED_PROFILE].index
            blocks = fc.make_rolling_blocks(pool[SELECTED_PROFILE], calendar)
            usable = blocks[blocks["status"].eq("usable")].copy()
            for row in usable.itertuples(index=False):
                train_start = pd.Timestamp(row.training_start)
                train_end = pd.Timestamp(row.training_end)
                val_start = pd.Timestamp(row.validation_start)
                val_end = pd.Timestamp(row.validation_end)
                elig = calendar.reindex(idx_all)["eligible"].eq(1).to_numpy()
                train_mask = (idx_all >= train_start) & (idx_all <= train_end) & elig
                val_mask = (idx_all >= val_start) & (idx_all <= val_end) & elig
                train_index = idx_all[train_mask]
                val_index = idx_all[val_mask]
                if len(train_index) < fc.MIN_TRAIN_ROWS or len(val_index) == 0:
                    continue

                train_events = calendar.reindex(train_index)["event_origin"].astype(str).replace({"": "NO_EVENT", "nan": "NO_EVENT"})
                val_events = calendar.reindex(val_index)["event_origin"].astype(str).replace({"": "NO_EVENT", "nan": "NO_EVENT"})
                train_leads = np.array([month_diff(onsets.get(e), d) if e in onsets else np.nan for e, d in zip(train_events, train_index)])
                val_leads = np.array([month_diff(onsets.get(e), d) if e in onsets else np.nan for e, d in zip(val_events, val_index)])
                y_train = ((np.isfinite(train_leads)) & (train_leads >= 0) & (train_leads <= horizon)).astype(int)
                y_val = ((np.isfinite(val_leads)) & (val_leads >= 0) & (val_leads <= horizon)).astype(int)
                if len(np.unique(y_train)) < 2 or int(y_train.sum()) < 3 or int((y_train == 0).sum()) < 5:
                    continue

                X_train, X_val, design_audit = abom.build_design_matrices(cand, pool, train_index, val_index, y_train)
                raw, risk, model_audit = abom.fit_sparse_logit(cand, X_train, y_train, X_val)
                pieces.append(pd.DataFrame({
                    "date": val_index,
                    "snapshot": snapshot,
                    "block_id": row.block_id,
                    f"short_h{horizon}_raw": raw,
                    f"short_h{horizon}_risk": risk,
                    f"short_h{horizon}_target": y_val,
                    f"short_h{horizon}_train_positive": int(y_train.sum()),
                    f"short_h{horizon}_train_negative": int((y_train == 0).sum()),
                    f"short_h{horizon}_features": int(X_train.shape[1]),
                    f"short_h{horizon}_nonzero": int(model_audit.get("nonzero_coefficients", 0)),
                }))
        except Exception as exc:
            errors.append({"stage": f"short_h_build_h{horizon}", "snapshot": snapshot, "error": repr(exc), "traceback": traceback.format_exc()})

    if pieces:
        out = pd.concat(pieces, ignore_index=True).drop_duplicates(["snapshot", "date"], keep="first")
        out["date"] = pd.to_datetime(out["date"]).dt.to_period("M").dt.to_timestamp()
        return out, errors
    return pd.DataFrame(), errors


def pca_reconstruction_scores(train_ref: pd.DataFrame, train_all: pd.DataFrame, val: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if train_ref.shape[0] < 12 or train_ref.shape[1] == 0 or val.shape[0] == 0:
        return np.full(len(train_all), np.nan), np.full(len(val), np.nan)
    n_comp = int(max(1, min(5, train_ref.shape[1], train_ref.shape[0] - 1)))
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_comp, random_state=42)),
    ])
    pipe.fit(train_ref)

    def err(frame: pd.DataFrame) -> np.ndarray:
        z = pipe.named_steps["imputer"].transform(frame)
        z = pipe.named_steps["scaler"].transform(z)
        pca = pipe.named_steps["pca"]
        rec = pca.inverse_transform(pca.transform(z))
        return np.mean((z - rec) ** 2, axis=1)

    train_err = err(train_all)
    val_err = err(val)
    return train_err, val_err


def build_pca_anomaly_scores(base_frame: pd.DataFrame, onsets: dict[str, pd.Timestamp]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    pieces: list[pd.DataFrame] = []
    try:
        import selection_binary_architecture as abom
        import run03_fullcalendar_score_policy_retest as fc
        import run03_structured_ml as base
    except Exception as exc:
        return pd.DataFrame(), [{"stage": "pca_import", "error": repr(exc), "traceback": traceback.format_exc()}]

    for snapshot in SNAPSHOTS:
        try:
            features = base.load_features(snapshot, SELECTED_PROFILE)
            selected_cols = base.select_columns(features.columns, SELECTED_FEATURE_SET)
            if not selected_cols:
                raise RuntimeError(f"No columns for {SELECTED_FEATURE_SET}")
            features = features[selected_cols].copy()
            calendar = fc.normalize_calendar(base.load_features(snapshot, SELECTED_PROFILE))
            blocks = fc.make_rolling_blocks(base.load_features(snapshot, SELECTED_PROFILE), calendar)
            usable = blocks[blocks["status"].eq("usable")].copy()
            idx_all = features.index
            base_snap = base_frame[base_frame["snapshot"].astype(str).eq(snapshot)].copy().set_index("date")
            for row in usable.itertuples(index=False):
                train_start = pd.Timestamp(row.training_start)
                train_end = pd.Timestamp(row.training_end)
                val_start = pd.Timestamp(row.validation_start)
                val_end = pd.Timestamp(row.validation_end)
                elig = calendar.reindex(idx_all)["eligible"].eq(1).to_numpy()
                train_mask = (idx_all >= train_start) & (idx_all <= train_end) & elig
                val_mask = (idx_all >= val_start) & (idx_all <= val_end) & elig
                train_index = idx_all[train_mask]
                val_index = idx_all[val_mask]
                if len(train_index) < fc.MIN_TRAIN_ROWS or len(val_index) == 0:
                    continue
                X_train_all = features.reindex(train_index)
                X_val = features.reindex(val_index)
                cal_train = calendar.reindex(train_index)
                train_events = cal_train["event_origin"].astype(str).replace({"": "NO_EVENT", "nan": "NO_EVENT"})
                train_leads = np.array([month_diff(onsets.get(e), d) if e in onsets else np.nan for e, d in zip(train_events, train_index)])
                y_train = cal_train["y"].fillna(0).astype(int).to_numpy()
                calm_mask = y_train == 0
                signal_mask = y_train == 1
                watch_like_mask = signal_mask & np.isfinite(train_leads) & (train_leads > 12) & (train_leads <= 24)

                manifold_specs = {
                    "pca_calm_anomaly": calm_mask,
                    "pca_signal_anomaly": signal_mask,
                    "pca_watchlike_anomaly": watch_like_mask,
                }
                out = pd.DataFrame({"date": val_index, "snapshot": snapshot, "block_id": row.block_id})
                for name, mask in manifold_specs.items():
                    if int(mask.sum()) < 12:
                        out[name] = np.nan
                        out[f"{name}_train_n"] = int(mask.sum())
                        continue
                    train_err_all, val_err = pca_reconstruction_scores(X_train_all.loc[mask], X_train_all, X_val)
                    out[name] = empirical_cdf(train_err_all, val_err)
                    out[f"{name}_train_n"] = int(mask.sum())
                pieces.append(out)
        except Exception as exc:
            errors.append({"stage": "pca_build", "snapshot": snapshot, "error": repr(exc), "traceback": traceback.format_exc()})
    if pieces:
        out = pd.concat(pieces, ignore_index=True).drop_duplicates(["snapshot", "date"], keep="first")
        out["date"] = pd.to_datetime(out["date"]).dt.to_period("M").dt.to_timestamp()
        return out, errors
    return pd.DataFrame(), errors


def add_component_scores(base_frame: pd.DataFrame, onsets: dict[str, pd.Timestamp]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    df = base_frame.copy().sort_values(["snapshot", "date"]).reset_index(drop=True)

    # A: selected score itself.
    df["score_selected"] = df["smoothed_risk"].astype(float)

    # B: short-H supervised challenger scores.
    for h in SHORT_HORIZONS:
        short, err = build_short_h_oof(h, onsets)
        errors.extend(err)
        if not short.empty:
            df = df.merge(short[["snapshot", "date", f"short_h{h}_risk", f"short_h{h}_target"]], on=["snapshot", "date"], how="left")
        else:
            df[f"short_h{h}_risk"] = np.nan
            df[f"short_h{h}_target"] = np.nan

    # C: PCA anomaly scores.
    pca, err = build_pca_anomaly_scores(df, onsets)
    errors.extend(err)
    if not pca.empty:
        keep = [c for c in pca.columns if c in {"snapshot", "date", "pca_calm_anomaly", "pca_signal_anomaly", "pca_watchlike_anomaly"}]
        df = df.merge(pca[keep], on=["snapshot", "date"], how="left")
    else:
        for c in ("pca_calm_anomaly", "pca_signal_anomaly", "pca_watchlike_anomaly"):
            df[c] = np.nan

    # D: acceleration/escalation. Use month-to-month and 3-month change within each snapshot.
    for col in ["score_selected", "pca_calm_anomaly", "pca_signal_anomaly", "pca_watchlike_anomaly"]:
        if col not in df.columns:
            continue
        df[f"{col}_delta1"] = df.groupby("snapshot")[col].diff(1)
        df[f"{col}_delta3"] = df.groupby("snapshot")[col].diff(3)
        # Positive-only acceleration score mapped to empirical percentile within snapshot.
        acc = df[f"{col}_delta3"].clip(lower=0)
        out_vals: list[pd.Series] = []
        for snapshot, g in df.assign(_acc=acc).groupby("snapshot", sort=False):
            vals = g["_acc"].to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if len(finite):
                ranks = pd.Series(vals).rank(pct=True).to_numpy(dtype=float)
            else:
                ranks = np.full(len(vals), np.nan)
            out_vals.append(pd.Series(ranks, index=g.index))
        df[f"{col}_accel_pct"] = pd.concat(out_vals).sort_index() if out_vals else np.nan

    # E: hybrid component. Average percentiles for selected score, best short-H
    # proximity score, signal/watch anomaly, and acceleration.
    hybrid_cols = [
        "score_selected",
        "short_h6_risk",
        "short_h12_risk",
        "pca_signal_anomaly",
        "pca_watchlike_anomaly",
        "score_selected_accel_pct",
        "pca_signal_anomaly_accel_pct",
    ]
    available = [c for c in hybrid_cols if c in df.columns]
    percentile_frame = pd.DataFrame(index=df.index)
    for c in available:
        pct_pieces: list[pd.Series] = []
        for snapshot, g in df.groupby("snapshot", sort=False):
            vals = pd.to_numeric(g[c], errors="coerce")
            pct = vals.rank(pct=True)
            pct_pieces.append(pd.Series(pct.to_numpy(), index=g.index))
        percentile_frame[c] = pd.concat(pct_pieces).sort_index() if pct_pieces else np.nan
    df["hybrid_mean_percentile"] = percentile_frame.mean(axis=1, skipna=True)

    # V2.2 timing-focused combination scores. These are deliberately simple
    # policy/anomaly features above the closed binary model, not a new binary
    # tournament. short_h12 is treated as a proximity proxy; PCA remains the
    # severity/anomaly proxy.
    def _clip01(col: str) -> pd.Series:
        return pd.to_numeric(df.get(col, pd.Series(np.nan, index=df.index)), errors="coerce").clip(0, 1)

    pca_sig = _clip01("pca_signal_anomaly")
    pca_watch = _clip01("pca_watchlike_anomaly")
    sh12 = _clip01("short_h12_risk")
    accel = _clip01("pca_signal_anomaly_accel_pct")

    df["pca_signal_x_short_h12"] = np.sqrt((pca_sig * sh12).clip(lower=0))
    df["pca_signal_min_short_h12"] = pd.concat([pca_sig, sh12], axis=1).min(axis=1, skipna=True)
    df["pca_signal_h12_wmean"] = 0.55 * pca_sig + 0.45 * sh12
    df["pca_watchlike_x_short_h12"] = np.sqrt((pca_watch * sh12).clip(lower=0))
    df["pca_signal_accel_wmean"] = 0.70 * pca_sig + 0.30 * accel

    # V2.2 focused parameterization around the V2.1 winner. These variants
    # explore how much the alert should behave like an AND gate (min), a smooth
    # interaction (geometric mean), or a weighted proximity/anomaly mixture.
    df["v22_min_signal_h12"] = pd.concat([pca_sig, sh12], axis=1).min(axis=1, skipna=True)
    df["v22_geo_signal_h12"] = np.sqrt((pca_sig * sh12).clip(lower=0))
    df["v22_wmean_pca70_h1230"] = 0.70 * pca_sig + 0.30 * sh12
    df["v22_wmean_pca50_h1250"] = 0.50 * pca_sig + 0.50 * sh12
    df["v22_wmean_pca30_h1270"] = 0.30 * pca_sig + 0.70 * sh12

    comp_cols = [
        "snapshot", "date", "event_id", "lead_months", "binary_signal", "smoothed_risk",
        "score_selected", "short_h6_risk", "short_h12_risk",
        "pca_calm_anomaly", "pca_signal_anomaly", "pca_watchlike_anomaly",
        "score_selected_accel_pct", "pca_signal_anomaly_accel_pct", "hybrid_mean_percentile",
        "pca_signal_x_short_h12", "pca_signal_min_short_h12",
        "pca_signal_h12_wmean", "pca_watchlike_x_short_h12",
        "pca_signal_accel_wmean",
        "v22_min_signal_h12", "v22_geo_signal_h12",
        "v22_wmean_pca70_h1230", "v22_wmean_pca50_h1250",
        "v22_wmean_pca30_h1270",
    ]
    comp = df[[c for c in comp_cols if c in df.columns]].copy()
    return df, comp, errors


@dataclass(frozen=True)
class AlertCandidate:
    alert_family: str
    alert_method: str
    alert_score_col: str
    alert_cap: float
    threshold: float
    min_signal_age: int = 0
    persistent_alert_months: int = 1
    notes: str = ""

    @property
    def candidate_key(self) -> str:
        return (
            f"{self.alert_family}|{self.alert_method}|{self.alert_score_col}"
            f"|cap={self.alert_cap:g}|thr={self.threshold:g}"
            f"|age>={self.min_signal_age}|pers={self.persistent_alert_months}"
        )


def build_alert_candidates(df: pd.DataFrame) -> list[AlertCandidate]:
    """Build a focused V2.2 parameter sweep around the V2.1 winner.

    Candidate budget before A/B snapshots:
    - 5 alert score definitions
    - 5 thresholds
    - 5 policy variants (caps / minimal signal age / persistence)
    Total = 125 candidate definitions.

    This is not a broad architecture_sweep search. It is a local calibration audit for
    the alert layer after the binary model and the broad severity direction have
    already been fixed.
    """
    score_specs = [
        ("pca_short_h_v22", "min_signal_h12", "v22_min_signal_h12", "AND-like minimum of PCA signal anomaly and H=12 proximity"),
        ("pca_short_h_v22", "geo_signal_h12", "v22_geo_signal_h12", "geometric mean of PCA signal anomaly and H=12 proximity"),
        ("pca_short_h_v22", "wmean_pca70_h1230", "v22_wmean_pca70_h1230", "weighted mean: 70% PCA anomaly, 30% H=12 proximity"),
        ("pca_short_h_v22", "wmean_pca50_h1250", "v22_wmean_pca50_h1250", "weighted mean: 50% PCA anomaly, 50% H=12 proximity"),
        ("pca_short_h_v22", "wmean_pca30_h1270", "v22_wmean_pca30_h1270", "weighted mean: 30% PCA anomaly, 70% H=12 proximity"),
    ]

    candidates: list[AlertCandidate] = []

    def usable(col: str) -> bool:
        return col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().sum() >= 10

    for family, method, col, notes in score_specs:
        if not usable(col):
            continue
        for threshold in ALERT_THRESHOLDS:
            for label, cap, min_age, persistence in V22_POLICY_VARIANTS:
                candidates.append(AlertCandidate(
                    alert_family=family,
                    alert_method=f"{method}_{label}",
                    alert_score_col=col,
                    alert_cap=float(cap),
                    threshold=float(threshold),
                    min_signal_age=int(min_age),
                    persistent_alert_months=int(persistence),
                    notes=f"{notes}; V2.2 policy variant {label}",
                ))

    return candidates

def apply_alert_candidate(df: pd.DataFrame, cand: AlertCandidate) -> pd.DataFrame:
    out = df.copy().sort_values(["snapshot", "date"]).reset_index(drop=True)
    score = pd.to_numeric(out[cand.alert_score_col], errors="coerce")
    out["alert_trigger_score"] = score
    raw_alert = ((out["binary_signal"].astype(int) == 1) & (score >= cand.threshold)).astype(int)

    signal_age = np.zeros(len(out), dtype=int)
    direct_flags_raw = []
    persistent_alert = np.zeros(len(out), dtype=int)

    for snapshot, idx in out.groupby("snapshot", sort=False).groups.items():
        idx_list = list(idx)
        prev_binary = 0
        age = 0
        consec_alert = 0
        for pos, ix in enumerate(idx_list):
            binary = int(out.at[ix, "binary_signal"])
            raw = int(raw_alert.iloc[ix])
            if binary == 0:
                prev_binary = 0
                age = 0
                consec_alert = 0
                signal_age[ix] = 0
                direct_flags_raw.append(False)
                persistent_alert[ix] = 0
                continue

            # age is the number of already elapsed binary-signal months in the
            # current episode before the current month. First signal month = 0.
            if prev_binary == 0:
                age = 0
                consec_alert = 0
            signal_age[ix] = age

            age_ok = age >= cand.min_signal_age
            if raw and age_ok:
                consec_alert += 1
            else:
                consec_alert = 0
            persistent_alert[ix] = int(raw and age_ok and consec_alert >= cand.persistent_alert_months)
            direct_flags_raw.append(bool(raw and age == 0))
            age += 1
            prev_binary = 1

    out["signal_episode_age"] = signal_age
    out["alert_signal"] = persistent_alert.astype(int)
    out["severity_class"] = np.where(out["binary_signal"].astype(int).eq(0), "calm", np.where(out["alert_signal"].eq(1), "alert", "watch"))

    direct_flags = []
    for snapshot, g in out.groupby("snapshot", sort=False):
        prev_binary = 0
        current_episode_had_watch = False
        for row in g.itertuples(index=False):
            binary = int(getattr(row, "binary_signal"))
            alert = int(getattr(row, "alert_signal"))
            if binary == 0:
                prev_binary = 0
                current_episode_had_watch = False
                direct_flags.append(False)
            else:
                new_episode = prev_binary == 0
                direct_flags.append(bool(alert == 1 and new_episode and not current_episode_had_watch))
                if alert == 0:
                    current_episode_had_watch = True
                prev_binary = 1
    out["direct_alert_flag"] = direct_flags
    out["alert_family"] = cand.alert_family
    out["alert_method"] = cand.alert_method
    out["alert_score_col"] = cand.alert_score_col
    out["alert_cap"] = cand.alert_cap
    out["alert_threshold"] = cand.threshold
    out["min_signal_age"] = cand.min_signal_age
    out["persistent_alert_months"] = cand.persistent_alert_months
    return out

def metrics_for_snapshot(scored: pd.DataFrame, cand: AlertCandidate) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    y12 = scored["target_h12"].astype(int).to_numpy()
    y6 = scored["target_h6"].astype(int).to_numpy() if "target_h6" in scored.columns else np.zeros(len(scored), dtype=int)
    alert = scored["alert_signal"].astype(int).to_numpy()
    binary = scored["binary_signal"].astype(int).to_numpy()
    alert_rate = float(alert.mean()) if len(alert) else 0.0
    binary_rate = float(binary.mean()) if len(binary) else 0.0
    watch_only_rate = float(((binary == 1) & (alert == 0)).mean()) if len(binary) else 0.0

    if float(alert_rate) > cand.alert_cap + 1e-12:
        return {"status": "REJECT_ALERT_CAP", "alert_signal_rate": alert_rate, "binary_signal_rate": binary_rate}, pd.DataFrame(), pd.DataFrame()

    try:
        tn, fp, fn, tp = confusion_matrix(y12, alert, labels=[0, 1]).ravel()
    except Exception:
        tn = fp = fn = tp = 0
    precision_h12 = precision_score(y12, alert, zero_division=0)
    recall_h12 = recall_score(y12, alert, zero_division=0)
    f1_h12 = f1_score(y12, alert, zero_division=0)
    specificity_h12 = tn / (tn + fp) if (tn + fp) else 0.0
    bal_h12 = balanced_accuracy_score(y12, alert) if len(np.unique(y12)) == 2 else float("nan")
    mcc_h12 = matthews_corrcoef(y12, alert) if len(np.unique(y12)) == 2 and len(np.unique(alert)) == 2 else 0.0

    event_rows: list[dict[str, Any]] = []
    path_rows: list[dict[str, Any]] = []
    for event_id, group in scored[scored["is_event_month"].eq(True)].groupby("event_id", sort=True):
        g = group.sort_values("date").copy()
        watch = g[g["binary_signal"].astype(int).eq(1)]
        al = g[g["alert_signal"].astype(int).eq(1)]
        onset = pd.Timestamp(g["onset_date"].dropna().iloc[0]) if g["onset_date"].notna().any() else pd.NaT
        first_watch = pd.Timestamp(watch["date"].iloc[0]) if len(watch) else pd.NaT
        first_alert = pd.Timestamp(al["date"].iloc[0]) if len(al) else pd.NaT
        watch_lead = month_diff(onset, first_watch) if pd.notna(first_watch) and pd.notna(onset) else np.nan
        alert_lead = month_diff(onset, first_alert) if pd.notna(first_alert) and pd.notna(onset) else np.nan
        watch_months = int(len(watch))
        alert_months = int(len(al))
        covered_watch = watch_months >= MIN_WATCH_EVENT_MONTHS
        covered_alert = alert_months >= MIN_ALERT_EVENT_MONTHS
        covered_alert_2plus = alert_months >= MIN_ALERT_EVENT_MONTHS_ROBUST
        useful_alert_6 = bool(covered_alert and np.isfinite(alert_lead) and 0 <= alert_lead <= 6)
        useful_alert_12 = bool(covered_alert and np.isfinite(alert_lead) and 0 <= alert_lead <= 12)
        useful_alert_18 = bool(covered_alert and np.isfinite(alert_lead) and 0 <= alert_lead <= 18)
        alert_after_watch_or_same = bool(covered_alert and covered_watch and pd.notna(first_alert) and pd.notna(first_watch) and first_alert >= first_watch)
        alert_after_watch_strict = bool(covered_alert and covered_watch and pd.notna(first_alert) and pd.notna(first_watch) and first_alert > first_watch)
        # Strict proximity: alert must be genuinely closer to onset than the first watch.
        # Equality is useful as order-consistent, but not counted as closer.
        alert_closer_than_watch = bool(np.isfinite(alert_lead) and np.isfinite(watch_lead) and alert_lead < watch_lead)
        alert_same_as_watch = bool(np.isfinite(alert_lead) and np.isfinite(watch_lead) and alert_lead == watch_lead)
        direct_event_alert = bool(covered_alert and (not covered_watch or first_alert <= first_watch))
        alert_too_early_gt18 = bool(covered_alert and np.isfinite(alert_lead) and alert_lead > 18)
        alert_too_early_gt12 = bool(covered_alert and np.isfinite(alert_lead) and alert_lead > 12)
        severity_path = "".join(g["severity_class"].map({"calm": "C", "watch": "W", "alert": "A"}).fillna("?").tolist())
        event_rows.append({
            "event_id": event_id,
            "positive_months": int(len(g)),
            "watch_months": watch_months,
            "alert_months": alert_months,
            "covered_watch": bool(covered_watch),
            "covered_alert": bool(covered_alert),
            "covered_alert_2plus": bool(covered_alert_2plus),
            "first_watch_date": str(first_watch.date()) if pd.notna(first_watch) else "",
            "first_alert_date": str(first_alert.date()) if pd.notna(first_alert) else "",
            "onset_date": str(onset.date()) if pd.notna(onset) else "",
            "watch_lead_months": watch_lead,
            "alert_lead_months": alert_lead,
            "lead_gap_watch_minus_alert": (watch_lead - alert_lead) if np.isfinite(watch_lead) and np.isfinite(alert_lead) else np.nan,
            "useful_alert_6m": useful_alert_6,
            "useful_alert_12m": useful_alert_12,
            "useful_alert_18m": useful_alert_18,
            "alert_after_watch_or_same": alert_after_watch_or_same,
            "alert_after_watch_strict": alert_after_watch_strict,
            "alert_closer_than_watch": alert_closer_than_watch,
            "alert_same_as_watch": alert_same_as_watch,
            "direct_event_alert": direct_event_alert,
            "alert_too_early_gt12": alert_too_early_gt12,
            "alert_too_early_gt18": alert_too_early_gt18,
            "severity_path": severity_path,
        })
        path_rows.append({
            "event_id": event_id,
            "severity_path": severity_path,
            "path_legend": "C=calm, W=watch, A=alert within event-positive months",
            "first_watch_date": str(first_watch.date()) if pd.notna(first_watch) else "",
            "first_alert_date": str(first_alert.date()) if pd.notna(first_alert) else "",
            "watch_lead_months": watch_lead,
            "alert_lead_months": alert_lead,
        })

    event_df = pd.DataFrame(event_rows)
    path_df = pd.DataFrame(path_rows)
    event_count = int(len(event_df))
    alert_events = int(event_df["covered_alert"].sum()) if event_count else 0
    alert_events_2plus = int(event_df["covered_alert_2plus"].sum()) if event_count else 0
    watch_events = int(event_df["covered_watch"].sum()) if event_count else 0
    useful6 = int(event_df["useful_alert_6m"].sum()) if event_count else 0
    useful12 = int(event_df["useful_alert_12m"].sum()) if event_count else 0
    useful18 = int(event_df["useful_alert_18m"].sum()) if event_count else 0
    order_ok = float(event_df["alert_after_watch_or_same"].mean()) if event_count and alert_events else 0.0
    order_strict_ok = float(event_df.loc[event_df["covered_alert"], "alert_after_watch_strict"].mean()) if event_count and alert_events else 0.0
    closer_ok = float(event_df.loc[event_df["covered_alert"], "alert_closer_than_watch"].mean()) if event_count and alert_events else 0.0
    same_as_watch_rate = float(event_df.loc[event_df["covered_alert"], "alert_same_as_watch"].mean()) if event_count and alert_events else 0.0
    direct_event_alert_events = int(event_df["direct_event_alert"].sum()) if event_count else 0
    direct_event_alert_rate = float(direct_event_alert_events / event_count) if event_count else 0.0
    too_early_gt12_events = int(event_df["alert_too_early_gt12"].sum()) if event_count else 0
    too_early_gt18_events = int(event_df["alert_too_early_gt18"].sum()) if event_count else 0
    too_early_gt12_rate = float(too_early_gt12_events / event_count) if event_count else 0.0
    too_early_gt18_rate = float(too_early_gt18_events / event_count) if event_count else 0.0
    mean_alert_lead = float(pd.to_numeric(event_df.loc[event_df["covered_alert"], "alert_lead_months"], errors="coerce").mean()) if event_count and alert_events else float("nan")
    median_alert_lead = float(pd.to_numeric(event_df.loc[event_df["covered_alert"], "alert_lead_months"], errors="coerce").median()) if event_count and alert_events else float("nan")
    mean_watch_lead = float(pd.to_numeric(event_df.loc[event_df["covered_watch"], "watch_lead_months"], errors="coerce").mean()) if event_count and watch_events else float("nan")
    mean_gap = float(pd.to_numeric(event_df.loc[event_df["covered_alert"], "lead_gap_watch_minus_alert"], errors="coerce").mean()) if event_count and alert_events else float("nan")

    metric = {
        "status": "PASS",
        "snapshot": str(scored["snapshot"].iloc[0]) if len(scored) else "?",
        "alert_family": cand.alert_family,
        "alert_method": cand.alert_method,
        "alert_score_col": cand.alert_score_col,
        "alert_cap": cand.alert_cap,
        "alert_threshold": cand.threshold,
        "min_signal_age": cand.min_signal_age,
        "persistent_alert_months": cand.persistent_alert_months,
        "candidate_key": cand.candidate_key,
        "n_rows": int(len(scored)),
        "binary_signal_rate": binary_rate,
        "watch_only_rate": watch_only_rate,
        "alert_signal_rate": alert_rate,
        "alert_share_of_binary_signals": float(alert.sum() / binary.sum()) if int(binary.sum()) else 0.0,
        "direct_alert_months": int(scored["direct_alert_flag"].sum()) if "direct_alert_flag" in scored.columns else 0,
        "tn_h12": int(tn), "fp_h12": int(fp), "fn_h12": int(fn), "tp_h12": int(tp),
        "precision_h12": float(precision_h12),
        "recall_h12": float(recall_h12),
        "f1_h12": float(f1_h12),
        "specificity_h12": float(specificity_h12),
        "balanced_accuracy_h12": float(bal_h12),
        "mcc_h12": float(mcc_h12),
        "pr_auc_h12": safe_auc(y12, scored["alert_trigger_score"].fillna(-1), "pr"),
        "roc_auc_h12": safe_auc(y12, scored["alert_trigger_score"].fillna(-1), "roc"),
        "precision_h6": float(precision_score(y6, alert, zero_division=0)) if len(y6) else 0.0,
        "recall_h6": float(recall_score(y6, alert, zero_division=0)) if len(y6) else 0.0,
        "event_count": event_count,
        "watch_events": watch_events,
        "event_watch_recall": float(watch_events / event_count) if event_count else 0.0,
        "alert_events": alert_events,
        "alert_events_2plus": alert_events_2plus,
        "event_alert_recall": float(alert_events / event_count) if event_count else 0.0,
        "event_alert_recall_2plus": float(alert_events_2plus / event_count) if event_count else 0.0,
        "useful_alert_events_6m": useful6,
        "useful_alert_events_12m": useful12,
        "useful_alert_events_18m": useful18,
        "event_alert_useful_recall_12m": float(useful12 / event_count) if event_count else 0.0,
        "event_alert_useful_recall_18m": float(useful18 / event_count) if event_count else 0.0,
        "alert_after_watch_or_same_rate": order_ok,
        "alert_after_watch_strict_rate": order_strict_ok,
        "alert_closer_than_watch_rate": closer_ok,
        "alert_same_as_watch_rate": same_as_watch_rate,
        "direct_event_alert_events": direct_event_alert_events,
        "direct_event_alert_rate": direct_event_alert_rate,
        "too_early_gt12_events": too_early_gt12_events,
        "too_early_gt18_events": too_early_gt18_events,
        "too_early_gt12_rate": too_early_gt12_rate,
        "too_early_gt18_rate": too_early_gt18_rate,
        "mean_watch_lead_months": mean_watch_lead,
        "mean_alert_lead_months": mean_alert_lead,
        "median_alert_lead_months": median_alert_lead,
        "mean_lead_gap_watch_minus_alert": mean_gap,
        "notes": cand.notes,
    }
    event_df["snapshot"] = metric["snapshot"]
    event_df["candidate_key"] = cand.candidate_key
    event_df["alert_family"] = cand.alert_family
    event_df["alert_method"] = cand.alert_method
    event_df["alert_cap"] = cand.alert_cap
    event_df["alert_threshold"] = cand.threshold
    event_df["min_signal_age"] = cand.min_signal_age
    event_df["persistent_alert_months"] = cand.persistent_alert_months
    path_df["snapshot"] = metric["snapshot"]
    path_df["candidate_key"] = cand.candidate_key
    path_df["alert_family"] = cand.alert_family
    path_df["alert_method"] = cand.alert_method
    path_df["min_signal_age"] = cand.min_signal_age
    path_df["persistent_alert_months"] = cand.persistent_alert_months
    return metric, event_df, path_df


def evaluate_alert_candidates(df: pd.DataFrame, candidates: list[AlertCandidate]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    event_rows: list[pd.DataFrame] = []
    path_rows: list[pd.DataFrame] = []
    monthly_exports: list[pd.DataFrame] = []
    errors: list[dict[str, Any]] = []

    for i, cand in enumerate(candidates, start=1):
        try:
            scored = apply_alert_candidate(df, cand)
            cand_rows: list[dict[str, Any]] = []
            cand_event_parts: list[pd.DataFrame] = []
            cand_path_parts: list[pd.DataFrame] = []
            rejected_all = True
            for snapshot, g in scored.groupby("snapshot", sort=True):
                m, edf, pdf = metrics_for_snapshot(g.copy(), cand)
                if m.get("status") == "PASS":
                    rejected_all = False
                    rows.append(m)
                    cand_rows.append(m)
                    cand_event_parts.append(edf)
                    cand_path_parts.append(pdf)
                else:
                    rows.append({**m, "snapshot": snapshot, "alert_family": cand.alert_family, "alert_method": cand.alert_method, "alert_score_col": cand.alert_score_col, "alert_cap": cand.alert_cap, "alert_threshold": cand.threshold, "candidate_key": cand.candidate_key})
            if not rejected_all and cand_event_parts:
                event_rows.extend(cand_event_parts)
                path_rows.extend(cand_path_parts)
        except Exception as exc:
            errors.append({"stage": "evaluate_alert_candidate", "candidate_key": cand.candidate_key, "error": repr(exc), "traceback": traceback.format_exc()})

    metrics = pd.DataFrame(rows)
    metrics_pass = metrics[metrics.get("status", "").astype(str).eq("PASS")].copy() if not metrics.empty and "status" in metrics.columns else pd.DataFrame()
    events = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame()
    paths = pd.concat(path_rows, ignore_index=True) if path_rows else pd.DataFrame()

    if metrics_pass.empty:
        return metrics, pd.DataFrame(), events, paths, errors

    # Cross-snapshot aggregation. Only candidates with both A and B are eligible
    # for selected policy status.
    cross = metrics_pass.groupby(["candidate_key", "alert_family", "alert_method", "alert_score_col", "alert_cap", "alert_threshold", "min_signal_age", "persistent_alert_months"], dropna=False).agg(
        snapshots=("snapshot", "nunique"),
        min_event_alert_recall=("event_alert_recall", "min"),
        min_event_alert_recall_2plus=("event_alert_recall_2plus", "min"),
        min_useful_alert_events_6m=("useful_alert_events_6m", "min"),
        min_useful_alert_events_12m=("useful_alert_events_12m", "min"),
        min_useful_alert_events_18m=("useful_alert_events_18m", "min"),
        mean_event_alert_recall=("event_alert_recall", "mean"),
        mean_precision_h12=("precision_h12", "mean"),
        mean_recall_h12=("recall_h12", "mean"),
        mean_f1_h12=("f1_h12", "mean"),
        mean_balanced_accuracy_h12=("balanced_accuracy_h12", "mean"),
        mean_mcc_h12=("mcc_h12", "mean"),
        max_alert_signal_rate=("alert_signal_rate", "max"),
        mean_alert_signal_rate=("alert_signal_rate", "mean"),
        mean_binary_signal_rate=("binary_signal_rate", "mean"),
        mean_alert_share_of_binary=("alert_share_of_binary_signals", "mean"),
        mean_alert_after_watch_or_same_rate=("alert_after_watch_or_same_rate", "mean"),
        mean_alert_after_watch_strict_rate=("alert_after_watch_strict_rate", "mean"),
        mean_alert_closer_than_watch_rate=("alert_closer_than_watch_rate", "mean"),
        mean_alert_same_as_watch_rate=("alert_same_as_watch_rate", "mean"),
        mean_direct_event_alert_rate=("direct_event_alert_rate", "mean"),
        max_direct_event_alert_events=("direct_event_alert_events", "max"),
        mean_too_early_gt12_rate=("too_early_gt12_rate", "mean"),
        mean_too_early_gt18_rate=("too_early_gt18_rate", "mean"),
        mean_watch_lead_months=("mean_watch_lead_months", "mean"),
        mean_alert_lead_months=("mean_alert_lead_months", "mean"),
        median_alert_lead_months=("median_alert_lead_months", "mean"),
        mean_lead_gap_watch_minus_alert=("mean_lead_gap_watch_minus_alert", "mean"),
        max_direct_alert_months=("direct_alert_months", "max"),
        mean_pr_auc_h12=("pr_auc_h12", "mean"),
        mean_roc_auc_h12=("roc_auc_h12", "mean"),
    ).reset_index()

    cross = cross[cross["snapshots"].eq(len(SNAPSHOTS))].copy()
    if not cross.empty:
        # Rank objective v2.2: target the user's desired severity role more
        # directly. Alert should be a narrower 6-12 month warning layer, not an
        # 18-month re-labelling of the first watch month. We still allow direct
        # alert behaviour, but it must pay a penalty unless it buys timing quality.
        cross["rate_gap_binary_minus_alert"] = cross["mean_binary_signal_rate"] - cross["max_alert_signal_rate"]
        cross["lead_gap_score"] = (cross["mean_lead_gap_watch_minus_alert"].clip(lower=0, upper=8) / 8.0).fillna(0.0)
        cross["proximity_quality_score_v22"] = (
            0.15 * (cross["min_useful_alert_events_6m"] / 6.0)
            + 0.45 * (cross["min_useful_alert_events_12m"] / 6.0)
            + 0.10 * (cross["min_useful_alert_events_18m"] / 6.0)
            + 0.20 * cross["mean_alert_closer_than_watch_rate"]
            + 0.10 * cross["lead_gap_score"]
        )
        cross["severity_rank_score_v22"] = (
            55.0 * cross["min_event_alert_recall"]
            + 35.0 * (cross["min_useful_alert_events_6m"] / 6.0)
            + 95.0 * (cross["min_useful_alert_events_12m"] / 6.0)
            + 12.0 * (cross["min_useful_alert_events_18m"] / 6.0)
            + 22.0 * cross["mean_precision_h12"]
            + 14.0 * cross["mean_mcc_h12"]
            + 16.0 * cross["rate_gap_binary_minus_alert"].clip(lower=0)
            + 14.0 * cross["lead_gap_score"]
            + 8.0 * cross["mean_alert_after_watch_strict_rate"]
            - 28.0 * cross["mean_too_early_gt12_rate"]
            - 22.0 * cross["mean_direct_event_alert_rate"]
            - 18.0 * cross["mean_alert_same_as_watch_rate"]
            - 5.0 * cross["max_alert_signal_rate"]
        )
        cross = cross.sort_values([
            "severity_rank_score_v22",
            "min_event_alert_recall",
            "min_useful_alert_events_12m",
            "min_useful_alert_events_6m",
            "mean_precision_h12",
            "mean_mcc_h12",
            "max_alert_signal_rate",
        ], ascending=[False, False, False, False, False, False, True]).reset_index(drop=True)
        cross["selected_alert_policy"] = False
        if len(cross):
            cross.loc[0, "selected_alert_policy"] = True

        # Export monthly severity only for selected cross-snapshot candidate and
        # one best-by-family candidate for auditability.
        selected_keys = set(cross.head(1)["candidate_key"].astype(str))
        family_best = cross.sort_values("severity_rank_score_v22", ascending=False).groupby("alert_family").head(1)
        selected_keys.update(family_best["candidate_key"].astype(str).tolist())
        for key in selected_keys:
            if not key:
                continue
            rec = cross[cross["candidate_key"].astype(str).eq(key)].head(1)
            if rec.empty:
                continue
            cand = AlertCandidate(
                alert_family=str(rec["alert_family"].iloc[0]),
                alert_method=str(rec["alert_method"].iloc[0]),
                alert_score_col=str(rec["alert_score_col"].iloc[0]),
                alert_cap=float(rec["alert_cap"].iloc[0]),
                threshold=float(rec["alert_threshold"].iloc[0]),
                min_signal_age=int(rec["min_signal_age"].iloc[0]) if "min_signal_age" in rec.columns and pd.notna(rec["min_signal_age"].iloc[0]) else 0,
                persistent_alert_months=int(rec["persistent_alert_months"].iloc[0]) if "persistent_alert_months" in rec.columns and pd.notna(rec["persistent_alert_months"].iloc[0]) else 1,
            )
            m = apply_alert_candidate(df, cand)
            m["monthly_export_role"] = "SELECTED" if key in selected_keys and bool(rec.get("selected_alert_policy", pd.Series([False])).iloc[0]) else "BEST_BY_FAMILY"
            monthly_exports.append(m)

    monthly = pd.concat(monthly_exports, ignore_index=True) if monthly_exports else pd.DataFrame()
    return metrics, cross, events, paths, errors


def summarize_selected_event_matrix(events: pd.DataFrame, cross: pd.DataFrame) -> pd.DataFrame:
    if events.empty or cross.empty:
        return pd.DataFrame()
    selected_key = str(cross[cross["selected_alert_policy"].eq(True)]["candidate_key"].iloc[0]) if cross["selected_alert_policy"].any() else str(cross["candidate_key"].iloc[0])
    e = events[events["candidate_key"].astype(str).eq(selected_key)].copy()
    if e.empty:
        return e
    group_keys = ["event_id", "alert_family", "alert_method", "alert_cap", "alert_threshold"]
    for extra in ["min_signal_age", "persistent_alert_months"]:
        if extra in e.columns:
            group_keys.append(extra)
    summary = e.groupby(group_keys).agg(
        snapshots=("snapshot", "nunique"),
        min_watch_months=("watch_months", "min"),
        max_watch_months=("watch_months", "max"),
        min_alert_months=("alert_months", "min"),
        max_alert_months=("alert_months", "max"),
        covered_alert_all_snapshots=("covered_alert", "all"),
        useful_alert_12m_all=("useful_alert_12m", "all"),
        useful_alert_18m_all=("useful_alert_18m", "all"),
        first_watch_min=("first_watch_date", "min"),
        first_alert_min=("first_alert_date", "min"),
        watch_lead_min=("watch_lead_months", "min"),
        watch_lead_max=("watch_lead_months", "max"),
        alert_lead_min=("alert_lead_months", "min"),
        alert_lead_max=("alert_lead_months", "max"),
        alert_after_watch_or_same_all=("alert_after_watch_or_same", "all"),
        alert_closer_than_watch_all=("alert_closer_than_watch", "all"),
        alert_same_as_watch_any=("alert_same_as_watch", "any"),
        any_direct_event_alert=("direct_event_alert", "any"),
        alert_too_early_gt12_any=("alert_too_early_gt12", "any"),
        severity_path_example=("severity_path", "first"),
    ).reset_index()
    return summary


def write_report(
    base_frame: pd.DataFrame,
    component_scores: pd.DataFrame,
    metrics: pd.DataFrame,
    cross: pd.DataFrame,
    event_matrix: pd.DataFrame,
    registry: pd.DataFrame,
    errors: pd.DataFrame,
    binary_threshold: float,
    oof_source: str,
) -> Path:
    OUT.mkdir(exist_ok=True)
    lines: list[str] = []
    lines.append("# Run 03 global severity layer v2.2")
    lines.append("")
    lines.append("Purpose: split the already selected global binary EWS signal into `calm / watch / alert` without re-opening the binary model tournament.")
    lines.append("")
    lines.append("Important status: development severity audit. `global_binary_layer_closed = true`; `final_model_lock = false`.")
    lines.append("")
    lines.append("## Fixed binary layer")
    lines.append("")
    lines.append(f"- Selected binary score: `{SELECTED_SCORE_NAME}`")
    lines.append(f"- Selected binary policy: cap `{SELECTED_POLICY_CAP}`, variant `{SELECTED_POLICY_VARIANT}`, criterion `{SELECTED_CRITERION}`")
    lines.append(f"- Binary threshold used: `{binary_threshold:g}`")
    lines.append(f"- OOF source: `{oof_source}`")
    if not base_frame.empty:
        bin_summary = base_frame.groupby("snapshot").agg(
            rows=("date", "count"),
            binary_signal_rate=("binary_signal", "mean"),
            positives=("y", "sum"),
            events=("event_id", lambda s: int(s[s.astype(str).ne("NO_EVENT")].nunique())),
        ).reset_index()
        lines.append("")
        lines.append("Binary denominator summary:")
        lines.append(md_table(bin_summary))
    lines.append("")
    lines.append("## Severity design")
    lines.append("")
    lines.append("- `calm` = no selected binary signal.")
    lines.append("- `watch` = selected binary signal with no alert trigger.")
    lines.append("- `alert` = selected binary signal plus an alert trigger.")
    lines.append("- Alert is evaluated as higher intensity / proximity of unrealized systemic risk. It is not forced to carry a market/banking/macro label at this stage.")
    lines.append(f"- Alert caps tested: {', '.join(map(str, ALERT_CAPS))}.")
    lines.append("- Tested families: focused V2.2 parameter sweep around the V2.1 winner. The sweep tests 5 PCA×H12 alert score definitions, 5 thresholds, and 5 cap/gating/persistence policy variants, for 125 candidate definitions before A/B snapshots. V2.2 uses a timing-focused ranking: 6-12 month useful alerts are heavily rewarded; same-month watch/alert, direct event alerts, and alert leads above 12 months are penalized but not hard-rejected.")
    lines.append("")
    lines.append("## Event registry")
    lines.append("")
    lines.append(md_table(registry))
    lines.append("")
    lines.append("## Cross-snapshot severity leaderboard")
    lines.append("")
    show_cols = [
        "selected_alert_policy", "alert_family", "alert_method", "alert_cap", "alert_threshold",
        "min_signal_age", "persistent_alert_months",
        "min_event_alert_recall", "min_useful_alert_events_6m", "min_useful_alert_events_12m", "min_useful_alert_events_18m",
        "mean_precision_h12", "mean_recall_h12", "mean_f1_h12", "mean_mcc_h12",
        "max_alert_signal_rate", "mean_binary_signal_rate", "rate_gap_binary_minus_alert",
        "mean_alert_lead_months", "mean_watch_lead_months", "mean_lead_gap_watch_minus_alert",
        "mean_alert_closer_than_watch_rate", "mean_alert_same_as_watch_rate", "mean_direct_event_alert_rate",
        "mean_alert_after_watch_or_same_rate", "severity_rank_score_v22",
    ]
    lines.append(md_table(cross[[c for c in show_cols if c in cross.columns]].head(30) if not cross.empty else cross))
    lines.append("")
    lines.append("## Selected alert event matrix")
    lines.append("")
    lines.append(md_table(event_matrix, max_rows=30))
    lines.append("")
    lines.append("## Best candidate by alert family")
    lines.append("")
    if not cross.empty:
        fam = cross.sort_values("severity_rank_score_v22", ascending=False).groupby("alert_family").head(1).copy()
        lines.append(md_table(fam[[c for c in show_cols if c in fam.columns]]))
    else:
        lines.append("_No selected candidates._")
    lines.append("")
    lines.append("## Component availability")
    lines.append("")
    if not component_scores.empty:
        comp_cols = [c for c in component_scores.columns if c not in {"snapshot", "date", "event_id"}]
        availability = pd.DataFrame({
            "component": comp_cols,
            "non_missing_rows": [int(component_scores[c].notna().sum()) for c in comp_cols],
            "mean": [float(pd.to_numeric(component_scores[c], errors="coerce").mean()) if pd.to_numeric(component_scores[c], errors="coerce").notna().any() else np.nan for c in comp_cols],
        })
        lines.append(md_table(availability))
    else:
        lines.append("_No component score table._")
    lines.append("")
    lines.append("## Errors and warnings")
    lines.append("")
    if errors.empty:
        lines.append("No blocking errors recorded.")
    else:
        lines.append(md_table(errors[[c for c in ["stage", "snapshot", "candidate_key", "error"] if c in errors.columns]].head(30)))
    lines.append("")
    lines.append("## Chapter-ready interpretation draft")
    lines.append("")
    if not cross.empty:
        sel = cross[cross["selected_alert_policy"].eq(True)].head(1)
        if sel.empty:
            sel = cross.head(1)
        s = sel.iloc[0]
        lines.append(
            "The global severity layer keeps the binary EWS model fixed and classifies positive binary months into watch and alert states. "
            f"The selected alert policy is `{s['alert_family']} / {s['alert_method']}` with cap {float(s['alert_cap']):.2f} and threshold {float(s['alert_threshold']):.3f}. "
            f"Across snapshots it reaches minimum event-alert recall {float(s['min_event_alert_recall']):.3f}, maximum alert signal rate {float(s['max_alert_signal_rate']):.3f}, "
            f"and mean H=12 alert precision {float(s['mean_precision_h12']):.3f}. "
            "This layer should be interpreted as a severity/proximity policy above the closed binary model, not as a new binary-model search or as a channel-of-transmission explanation."
        )
    else:
        lines.append("No alert policy passed the cross-snapshot severity filters. The severity layer remains open.")
    lines.append("")
    lines.append("## What remains outside this layer")
    lines.append("")
    lines.append("- Transmission channel labels.")
    lines.append("- Materialization channel labels.")
    lines.append("- Country/regional scope models.")
    lines.append("- New binary model search.")
    lines.append("")
    lines.append("## Output files")
    lines.append("")
    for name in [
        "severity_policy_leaderboard.csv",
        "severity_cross_snapshot_summary.csv",
        "monthly_global_severity.csv",
        "event_severity_matrix.csv",
        "severity_event_paths.csv",
        "severity_component_scores.csv",
        "severity_errors.csv",
        "RUN03_GLOBAL_SEVERITY_LAYER_V22_LOCK.json",
    ]:
        lines.append(f"- `{name}`")

    path = OUT / "RUN03_GLOBAL_SEVERITY_LAYER_V22_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    OUT.mkdir(exist_ok=True)
    errors: list[dict[str, Any]] = []

    onsets, registry = discover_event_onsets()
    binary_threshold, threshold_source = load_selected_policy_threshold()
    oof, oof_errors, oof_source = load_selected_oof()
    errors.extend(oof_errors)
    if oof.empty:
        raise RuntimeError("Could not load or rebuild the selected binary OOF. Run selection_binary_architecture.py first or keep its oof_top*.csv exports.")

    oof = oof.copy()
    oof["date"] = pd.to_datetime(oof["date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    oof = oof[oof["snapshot"].astype(str).isin(SNAPSHOTS)].copy()
    oof = oof.drop_duplicates(["snapshot", "date"], keep="first")
    base_frame = smooth_and_apply_binary(oof, binary_threshold)
    base_frame = annotate_event_leads(base_frame, onsets)

    scored, component_scores, component_errors = add_component_scores(base_frame, onsets)
    errors.extend(component_errors)
    candidates = build_alert_candidates(scored)
    if not candidates:
        raise RuntimeError("No alert candidates were generated; component scores are missing or empty.")

    metrics, cross, events, paths, eval_errors = evaluate_alert_candidates(scored, candidates)
    errors.extend(eval_errors)
    event_matrix = summarize_selected_event_matrix(events, cross)

    # Keep outputs compact. Full monthly export is only for selected/best-by-family policies.
    metrics.to_csv(OUT / "severity_policy_leaderboard.csv", index=False)
    cross.to_csv(OUT / "severity_cross_snapshot_summary.csv", index=False)
    component_scores.to_csv(OUT / "severity_component_scores.csv", index=False)
    events.to_csv(OUT / "severity_event_details_long.csv", index=False)
    event_matrix.to_csv(OUT / "event_severity_matrix.csv", index=False)
    paths.to_csv(OUT / "severity_event_paths.csv", index=False)

    # Recreate monthly selected exports from selected policy if not already built in evaluate.
    monthly = pd.DataFrame()
    if not cross.empty:
        selected = cross[cross["selected_alert_policy"].eq(True)].head(1)
        if selected.empty:
            selected = cross.head(1)
        s = selected.iloc[0]
        cand = AlertCandidate(
            alert_family=str(s["alert_family"]),
            alert_method=str(s["alert_method"]),
            alert_score_col=str(s["alert_score_col"]),
            alert_cap=float(s["alert_cap"]),
            threshold=float(s["alert_threshold"]),
            min_signal_age=int(s.get("min_signal_age", 0)) if pd.notna(s.get("min_signal_age", 0)) else 0,
            persistent_alert_months=int(s.get("persistent_alert_months", 1)) if pd.notna(s.get("persistent_alert_months", 1)) else 1,
        )
        monthly = apply_alert_candidate(scored, cand)
        export_cols = [
            "snapshot", "date", "event_id", "onset_date", "lead_months", "y",
            "risk_score", "smoothed_risk", "binary_signal", "severity_class", "alert_signal",
            "alert_family", "alert_method", "alert_score_col", "alert_trigger_score", "alert_threshold", "alert_cap",
            "min_signal_age", "persistent_alert_months", "signal_episode_age",
            "direct_alert_flag", "target_h6", "target_h12", "target_h18", "target_pre24",
        ]
        monthly[[c for c in export_cols if c in monthly.columns]].to_csv(OUT / "monthly_global_severity.csv", index=False)
    else:
        pd.DataFrame().to_csv(OUT / "monthly_global_severity.csv", index=False)

    error_df = pd.DataFrame(errors)
    error_df.to_csv(OUT / "severity_errors.csv", index=False)

    report_path = write_report(
        base_frame=base_frame,
        component_scores=component_scores,
        metrics=metrics,
        cross=cross,
        event_matrix=event_matrix,
        registry=registry,
        errors=error_df,
        binary_threshold=binary_threshold,
        oof_source=oof_source,
    )

    selected_payload: dict[str, Any] = {}
    severity_complete = False
    proceed_to_transmission = False
    if not cross.empty:
        selected = cross[cross["selected_alert_policy"].eq(True)].head(1)
        if selected.empty:
            selected = cross.head(1)
        selected_payload = selected.iloc[0].to_dict()
        severity_complete = bool(
            selected_payload.get("snapshots", 0) == len(SNAPSHOTS)
            and selected_payload.get("min_event_alert_recall", 0) > 0
            and selected_payload.get("max_alert_signal_rate", 1) < float(base_frame["binary_signal"].mean())
        )
        # We allow proceeding even if alert does not cover every event, but it
        # must be narrower than watch and produce at least majority event alert recall.
        proceed_to_transmission = bool(
            severity_complete
            and selected_payload.get("min_event_alert_recall", 0) >= (4 / 6)
            and selected_payload.get("max_alert_signal_rate", 1) <= 0.25 + 1e-12
        )

    lock = {
        "status": "RUN03_GLOBAL_SEVERITY_LAYER_V22_COMPLETE" if severity_complete else "RUN03_GLOBAL_SEVERITY_LAYER_V22_REVIEW_NEEDED",
        "global_binary_layer_closed": True,
        "final_model_lock": False,
        "severity_layer_complete": bool(severity_complete),
        "proceed_to_transmission_layer": bool(proceed_to_transmission),
        "selected_binary_score": SELECTED_SCORE_NAME,
        "selected_binary_policy_cap": SELECTED_POLICY_CAP,
        "selected_binary_threshold": float(binary_threshold),
        "oof_source": oof_source,
        "alert_caps_tested": list(ALERT_CAPS),
        "short_horizons_tested": list(SHORT_HORIZONS),
        "candidate_rows": int(len(metrics)),
        "cross_snapshot_rows": int(len(cross)),
        "event_matrix_rows": int(len(event_matrix)),
        "component_rows": int(len(component_scores)),
        "error_rows": int(len(error_df)),
        "selected_alert_policy": selected_payload,
        "canonical_variable_groups_for_later_layers": list(CANONICAL_VARIABLE_GROUPS),
        "out_dir": str(OUT.name),
        "report_sha256": sha256_file(report_path),
    }
    (OUT / "RUN03_GLOBAL_SEVERITY_LAYER_V22_LOCK.json").write_text(json.dumps(lock, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(lock, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

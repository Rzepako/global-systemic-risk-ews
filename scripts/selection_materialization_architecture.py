#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run03 materialization prototype-cosine architecture_sweep check v1

Purpose
-------
Run an controlled, focused 150-configuration architecture_sweep check around the selected
independent materialization family:

    event_signature_prototype_cosine

This is NOT a broad blind tournament. It tests sensible variants of the same
idea:

    held-out signal block signature
        -> compare to class prototypes built from training event signatures
        -> MARKET_LED vs INSTITUTIONAL_BALANCE_LED

Key safeguards
--------------
1. Fold-local feature selection only.
2. Fold-local signature feature selection only.
3. No transmission outputs as features.
4. No severity_class as feature.
5. No event_id/event_name/onset/lead/materialization labels as features.
6. Coverage filtering inside each fold.
7. Reports diagnostic LOGO and rolling-prior separately.

What varies in 150 proposals
----------------------------
- fold-local feature selection mode
- base feature budget
- signature feature budget
- signature bins
- coverage thresholds
- signature statistic policy
- prototype aggregation: centroid_mean / centroid_median / medoid
- scaler: standard / robust
- imputation: median / zero

Outputs
-------
run03_materialization_prototype_cosine_architecture_sweep_v1/
  architecture_sweep_150_config_proposals.csv
  architecture_sweep_150_metrics.csv
  architecture_sweep_150_event_predictions.csv
  architecture_sweep_150_config_summary.csv
  architecture_sweep_150_leader_event_predictions.csv
  RUN03_MATERIALIZATION_PROTOTYPE_COSINE_ARCHITECTURE_SWEEP_V1_REPORT.md
  RUN03_MATERIALIZATION_PROTOTYPE_COSINE_ARCHITECTURE_SWEEP_V1_LOCK.json

Usage
-----
python .\run03_materialization_prototype_cosine_architecture_sweep_v1.py

Optional:
python .\run03_materialization_prototype_cosine_architecture_sweep_v1.py --n-configs 150
python .\run03_materialization_prototype_cosine_architecture_sweep_v1.py --include-alert-features
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler


OUTDIR = Path("run03_materialization_prototype_cosine_architecture_sweep_v1")
DEFAULT_PREFIX = Path("run03_materialization_signal_blocks_prep_v2_manifest") / "materialization_signal_block_prefix_dataset.csv"

CLASSES = ["INSTITUTIONAL_BALANCE_LED", "MARKET_LED"]

BANNED_PATTERNS = [
    "linked",
    "event",
    "onset",
    "lead",
    "label",
    "materialization",
    "future",
    "anchor",
    "strict",
    "target",
    "y_",
    "primary_transmission",
    "transmission_channel",
    "transmission_label",
    "severity_class",
    "final_observed",
]
EXPLICIT_BANNED = {
    "binary_signal",
    "is_signal",
    "is_watch",
    "signal_block_id",
    "is_labeled",
    "linked_strict_main_event",
    "linked_anchor_event",
}
ALERT_PATTERNS = ["alert"]


@dataclass(frozen=True)
class Config:
    config_id: str
    selection_mode: str
    max_base_features: int
    max_signature_features: int
    signature_bins: int
    min_base_coverage: float
    min_signature_coverage: float
    signature_policy: str
    prototype_type: str
    scaler: str
    imputer: str


def norm(x: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")


def parse_month(x: Any) -> pd.Timestamp:
    ts = pd.to_datetime(x, errors="coerce")
    if pd.isna(ts):
        return pd.NaT
    return ts.to_period("M").to_timestamp()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md(df: pd.DataFrame, n: int = 80) -> str:
    if df is None or df.empty:
        return "_No rows._"
    sub = df.head(n).copy()
    for c in sub.columns:
        if pd.api.types.is_float_dtype(sub[c]):
            sub[c] = sub[c].map(lambda x: "" if pd.isna(x) else f"{x:.6g}")
    return sub.to_markdown(index=False)


def read_prefix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    for c in ["date", "block_start", "linked_event_onset", "label_available_after"]:
        if c in df.columns:
            df[c] = df[c].map(parse_month)
    return df


def prepare_strict(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out[out.get("is_labeled", 0).eq(1)].copy()
    out = out[out.get("linked_strict_main_event", 0).eq(1)].copy()
    out = out[out["linked_materialization_class"].isin(CLASSES)].copy()
    out["y_market"] = out["linked_materialization_class"].eq("MARKET_LED").astype(int)
    return out.sort_values(["linked_event_onset", "date", "signal_block_id", "block_month_index"]).reset_index(drop=True)


def is_banned_feature(col: str, allow_alert_features: bool) -> Tuple[bool, str]:
    nc = norm(col)
    if col in EXPLICIT_BANNED or nc in {norm(x) for x in EXPLICIT_BANNED}:
        return True, "explicit_ban"
    if not allow_alert_features and any(p in nc for p in ALERT_PATTERNS):
        return True, "alert_feature_disabled"
    for pat in BANNED_PATTERNS:
        if pat in nc:
            return True, f"banned_pattern:{pat}"
    return False, ""


def numeric_candidate_cols(df: pd.DataFrame, allow_alert_features: bool) -> List[str]:
    cols = []
    for c in df.columns:
        banned, _ = is_banned_feature(c, allow_alert_features)
        if banned:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    return cols


def robust_spread(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0:
        return 0.0
    q75, q25 = s.quantile(0.75), s.quantile(0.25)
    spread = float(q75 - q25)
    if not np.isfinite(spread) or spread <= 1e-12:
        spread = float(s.std(skipna=True))
    if not np.isfinite(spread) or spread <= 1e-12:
        return 0.0
    return spread


def select_base_features_fold(
    train_df: pd.DataFrame,
    candidate_cols: List[str],
    cfg: Config,
) -> Tuple[List[str], pd.DataFrame]:
    rows = []
    for c in candidate_cols:
        s = pd.to_numeric(train_df[c], errors="coerce")
        cov = float(s.notna().mean())
        nunique = int(s.nunique(dropna=True))
        spread = robust_spread(s)
        std = float(s.std(skipna=True)) if s.notna().sum() else 0.0
        if cov < cfg.min_base_coverage:
            rows.append({"feature": c, "decision": "drop_low_coverage", "coverage": cov, "spread": spread, "score": np.nan})
            continue
        if nunique <= 1 or spread <= 1e-12:
            rows.append({"feature": c, "decision": "drop_constant_or_zero_spread", "coverage": cov, "spread": spread, "score": np.nan})
            continue

        if cfg.selection_mode == "unsupervised":
            score = cov * 10.0 + math.log1p(abs(std) if np.isfinite(std) else 0.0)
        elif cfg.selection_mode == "fold_local_gap":
            tmp = pd.DataFrame({"x": s, "y": train_df["y_market"]})
            means = tmp.groupby("y")["x"].mean()
            if len(means) < 2:
                score = -np.inf
            else:
                gap = abs(float(means.get(1, np.nan)) - float(means.get(0, np.nan)))
                score = gap / spread + cov * 0.01
        elif cfg.selection_mode == "fold_local_gap_coverage_weighted":
            tmp = pd.DataFrame({"x": s, "y": train_df["y_market"]})
            means = tmp.groupby("y")["x"].mean()
            if len(means) < 2:
                score = -np.inf
            else:
                gap = abs(float(means.get(1, np.nan)) - float(means.get(0, np.nan)))
                score = (gap / spread) * cov
        else:
            raise ValueError(cfg.selection_mode)

        rows.append({"feature": c, "decision": "candidate", "coverage": cov, "spread": spread, "score": score})

    audit = pd.DataFrame(rows)
    if audit.empty:
        return [], audit
    kept = (
        audit[audit["decision"].eq("candidate")]
        .sort_values(["score", "coverage"], ascending=False)
        .head(cfg.max_base_features)["feature"]
        .tolist()
    )
    audit.loc[audit["feature"].isin(kept), "decision"] = "keep"
    audit.loc[audit["decision"].eq("candidate"), "decision"] = "drop_low_rank"
    return kept, audit


def add_signature_stats(row: Dict[str, Any], name: str, vals: np.ndarray, bins: int, policy: str):
    vals = vals.astype(float)
    finite = np.isfinite(vals)
    x_index = np.arange(len(vals), dtype=float)

    def safe_nanmean(a):
        return float(np.nanmean(a)) if len(a) and np.isfinite(a).any() else np.nan

    if finite.any():
        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))
        first = float(vals[0]) if np.isfinite(vals[0]) else np.nan
        last = float(vals[-1]) if np.isfinite(vals[-1]) else np.nan
        median = float(np.nanmedian(vals))
        q25 = float(np.nanquantile(vals, 0.25))
        q75 = float(np.nanquantile(vals, 0.75))
        iqr = q75 - q25
    else:
        mean = std = vmin = vmax = first = last = median = q25 = q75 = iqr = np.nan

    if finite.sum() >= 2:
        try:
            slope = float(np.polyfit(x_index[finite], vals[finite], 1)[0])
        except Exception:
            slope = np.nan
    else:
        slope = 0.0 if finite.sum() == 1 else np.nan

    if policy in {"core", "all"}:
        row[f"{name}__mean"] = mean
        row[f"{name}__std"] = std
        row[f"{name}__min"] = vmin
        row[f"{name}__max"] = vmax
        row[f"{name}__last"] = last
        row[f"{name}__slope"] = slope

    if policy in {"level_trend", "all"}:
        row[f"{name}__mean"] = mean
        row[f"{name}__first"] = first
        row[f"{name}__last"] = last
        row[f"{name}__range"] = vmax - vmin if np.isfinite(vmax) and np.isfinite(vmin) else np.nan
        row[f"{name}__slope"] = slope

    if policy in {"robust", "all"}:
        row[f"{name}__median"] = median
        row[f"{name}__q25"] = q25
        row[f"{name}__q75"] = q75
        row[f"{name}__iqr"] = iqr
        row[f"{name}__last_minus_median"] = last - median if np.isfinite(last) and np.isfinite(median) else np.nan

    if policy in {"binned", "all"}:
        row[f"{name}__mean"] = mean
        row[f"{name}__last"] = last
        row[f"{name}__slope"] = slope
        parts = np.array_split(np.arange(len(vals)), bins)
        for bi, idx in enumerate(parts, start=1):
            part = vals[idx] if len(idx) else np.array([])
            row[f"{name}__bin{bi}_mean"] = safe_nanmean(part)


def make_event_signatures(df: pd.DataFrame, base_features: List[str], cfg: Config) -> pd.DataFrame:
    rows = []
    for eid, g in df.groupby("linked_event_id"):
        g = g.sort_values("date").copy()
        row = {
            "linked_event_id": eid,
            "linked_event_name": str(g["linked_event_name"].iloc[0]),
            "linked_event_onset": g["linked_event_onset"].iloc[0],
            "true_class": str(g["linked_materialization_class"].iloc[0]),
            "y_market": int(g["y_market"].iloc[0]),
            "prefix_rows": int(len(g)),
            "signal_blocks": int(g["signal_block_id"].nunique()),
            "first_prefix_date": g["date"].min(),
            "last_prefix_date": g["date"].max(),
        }
        for c in base_features:
            vals = pd.to_numeric(g[c], errors="coerce").astype(float).to_numpy()
            add_signature_stats(row, c, vals, cfg.signature_bins, cfg.signature_policy)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("linked_event_onset").reset_index(drop=True)


def select_signature_features_fold(train_sig: pd.DataFrame, cfg: Config) -> Tuple[List[str], pd.DataFrame]:
    meta = {
        "linked_event_id", "linked_event_name", "linked_event_onset",
        "true_class", "y_market", "prefix_rows", "signal_blocks",
        "first_prefix_date", "last_prefix_date",
    }
    rows = []
    for c in train_sig.columns:
        if c in meta or not pd.api.types.is_numeric_dtype(train_sig[c]):
            continue
        s = pd.to_numeric(train_sig[c], errors="coerce")
        cov = float(s.notna().mean())
        spread = robust_spread(s)
        nunique = int(s.nunique(dropna=True))
        std = float(s.std(skipna=True)) if s.notna().sum() else 0.0

        if cov < cfg.min_signature_coverage:
            rows.append({"signature_feature": c, "decision": "drop_low_coverage", "coverage": cov, "spread": spread, "score": np.nan})
            continue
        if nunique <= 1 or spread <= 1e-12:
            rows.append({"signature_feature": c, "decision": "drop_constant_or_zero_spread", "coverage": cov, "spread": spread, "score": np.nan})
            continue

        if cfg.selection_mode == "unsupervised":
            score = cov * 10.0 + math.log1p(abs(std) if np.isfinite(std) else 0.0)
        elif cfg.selection_mode == "fold_local_gap":
            tmp = pd.DataFrame({"x": s, "y": train_sig["y_market"]})
            means = tmp.groupby("y")["x"].mean()
            if len(means) < 2:
                score = -np.inf
            else:
                gap = abs(float(means.get(1, np.nan)) - float(means.get(0, np.nan)))
                score = gap / spread + cov * 0.01
        elif cfg.selection_mode == "fold_local_gap_coverage_weighted":
            tmp = pd.DataFrame({"x": s, "y": train_sig["y_market"]})
            means = tmp.groupby("y")["x"].mean()
            if len(means) < 2:
                score = -np.inf
            else:
                gap = abs(float(means.get(1, np.nan)) - float(means.get(0, np.nan)))
                score = (gap / spread) * cov
        else:
            raise ValueError(cfg.selection_mode)

        rows.append({"signature_feature": c, "decision": "candidate", "coverage": cov, "spread": spread, "score": score})

    audit = pd.DataFrame(rows)
    if audit.empty:
        return [], audit
    kept = (
        audit[audit["decision"].eq("candidate")]
        .sort_values(["score", "coverage"], ascending=False)
        .head(cfg.max_signature_features)["signature_feature"]
        .tolist()
    )
    audit.loc[audit["signature_feature"].isin(kept), "decision"] = "keep"
    audit.loc[audit["decision"].eq("candidate"), "decision"] = "drop_low_rank"
    return kept, audit


def make_preprocessor(cfg: Config) -> Pipeline:
    if cfg.imputer == "median":
        imp = SimpleImputer(strategy="median")
    elif cfg.imputer == "zero":
        imp = SimpleImputer(strategy="constant", fill_value=0.0)
    else:
        raise ValueError(cfg.imputer)

    if cfg.scaler == "standard":
        scaler = StandardScaler()
    elif cfg.scaler == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError(cfg.scaler)

    return Pipeline([("imputer", imp), ("scaler", scaler)])


def cosine_distance(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    An = np.linalg.norm(A, axis=1, keepdims=True)
    Bn = np.linalg.norm(B, axis=1, keepdims=True)
    An[An == 0] = 1.0
    Bn[Bn == 0] = 1.0
    return 1.0 - (A / An) @ (B / Bn).T


def class_prototype(X: np.ndarray, prototype_type: str) -> np.ndarray:
    if prototype_type == "centroid_mean":
        return X.mean(axis=0, keepdims=True)
    if prototype_type == "centroid_median":
        return np.median(X, axis=0, keepdims=True)
    if prototype_type == "medoid":
        if len(X) == 1:
            return X[:1]
        D = cosine_distance(X, X)
        idx = int(np.argmin(D.sum(axis=1)))
        return X[idx:idx+1]
    raise ValueError(prototype_type)


def dist_to_proba_market(d_inst: np.ndarray, d_market: np.ndarray) -> np.ndarray:
    eps = 1e-9
    ai = 1.0 / (d_inst + eps)
    am = 1.0 / (d_market + eps)
    return am / (am + ai)


def predict_prototype_cosine(train_sig: pd.DataFrame, val_sig: pd.DataFrame, features: List[str], cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    pre = make_preprocessor(cfg)
    Xtr = pre.fit_transform(train_sig[features])
    Xva = pre.transform(val_sig[features])
    y = train_sig["y_market"].to_numpy()

    if not ((y == 0).any() and (y == 1).any()):
        raise RuntimeError("one_class_train")

    pi = class_prototype(Xtr[y == 0], cfg.prototype_type)
    pm = class_prototype(Xtr[y == 1], cfg.prototype_type)

    di = cosine_distance(Xva, pi).ravel()
    dm = cosine_distance(Xva, pm).ravel()
    p = dist_to_proba_market(di, dm)
    pred = (p >= 0.5).astype(int)
    return p, pred


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    out = {
        "event_n": int(len(y_true)),
        "event_accuracy": float(accuracy_score(y_true, y_pred)),
        "event_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else np.nan,
        "event_f1_market": float(f1_score(y_true, y_pred, zero_division=0)),
        "event_precision_market": float(precision_score(y_true, y_pred, zero_division=0)),
        "event_recall_market": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    out["event_mcc"] = float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else np.nan
    return out


def event_prediction_row(val_sig: pd.DataFrame, cfg: Config, eval_mode: str, p: np.ndarray, pred: np.ndarray, train_event_count: int, selected_base_n: int, selected_sig_n: int) -> Dict[str, Any]:
    r = val_sig.iloc[0]
    pred_class = "MARKET_LED" if int(pred[0]) == 1 else "INSTITUTIONAL_BALANCE_LED"
    true_class = str(r["true_class"])
    return {
        "config_id": cfg.config_id,
        "eval_mode": eval_mode,
        "linked_event_id": r["linked_event_id"],
        "linked_event_name": r["linked_event_name"],
        "linked_event_onset": r["linked_event_onset"],
        "true_class": true_class,
        "proba_market": float(p[0]),
        "pred_class": pred_class,
        "correct": int(pred_class == true_class),
        "prefix_rows": int(r["prefix_rows"]),
        "signal_blocks": int(r["signal_blocks"]),
        "first_prefix_date": r["first_prefix_date"],
        "last_prefix_date": r["last_prefix_date"],
        "train_event_count": int(train_event_count),
        "selected_base_features_n": int(selected_base_n),
        "selected_signature_features_n": int(selected_sig_n),
    }


def evaluate_config(df: pd.DataFrame, candidate_cols: List[str], cfg: Config, eval_mode: str) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    events = df[["linked_event_id", "linked_event_onset"]].drop_duplicates().sort_values("linked_event_onset")
    pred_rows = []
    audit_rows = []
    skipped = []

    for _, er in events.iterrows():
        eid = er["linked_event_id"]
        onset = er["linked_event_onset"]

        if eval_mode == "diagnostic_leave_one_event_out":
            train_prefix = df[~df["linked_event_id"].eq(eid)].copy()
        elif eval_mode == "prospective_rolling_prior_events":
            train_prefix = df[df["linked_event_onset"] < onset].copy()
        else:
            raise ValueError(eval_mode)

        val_prefix = df[df["linked_event_id"].eq(eid)].copy()

        if train_prefix.empty:
            skipped.append({"event": eid, "reason": "no_train_events"})
            continue
        if train_prefix["y_market"].nunique() < 2:
            skipped.append({"event": eid, "reason": "train_one_class", "train_events": int(train_prefix["linked_event_id"].nunique())})
            continue

        base_features, base_audit = select_base_features_fold(train_prefix, candidate_cols, cfg)
        if not base_features:
            skipped.append({"event": eid, "reason": "no_base_features"})
            continue

        train_sig = make_event_signatures(train_prefix, base_features, cfg)
        val_sig = make_event_signatures(val_prefix, base_features, cfg)

        sig_features, sig_audit = select_signature_features_fold(train_sig, cfg)
        if not sig_features:
            skipped.append({"event": eid, "reason": "no_signature_features"})
            continue

        try:
            p, pred = predict_prototype_cosine(train_sig, val_sig, sig_features, cfg)
            pred_rows.append(event_prediction_row(
                val_sig, cfg, eval_mode, p, pred,
                train_event_count=train_sig["linked_event_id"].nunique(),
                selected_base_n=len(base_features),
                selected_sig_n=len(sig_features),
            ))
            audit_rows.append({
                "config_id": cfg.config_id,
                "eval_mode": eval_mode,
                "val_event": eid,
                "selected_base_features": "|".join(base_features),
                "selected_signature_features_n": len(sig_features),
                "base_keep_n": int(base_audit["decision"].eq("keep").sum()) if not base_audit.empty else 0,
                "sig_keep_n": int(sig_audit["decision"].eq("keep").sum()) if not sig_audit.empty else 0,
            })
        except Exception as e:
            skipped.append({"event": eid, "reason": "predict_failed", "error": str(e)[:300]})

    pred_df = pd.DataFrame(pred_rows)
    row = asdict(cfg)
    row["method"] = "event_signature_prototype_cosine"
    row["family"] = "event_signature_prototype"
    row["eval_mode"] = eval_mode
    row["status"] = "complete" if not pred_df.empty else "skipped"
    row["skipped_json"] = json.dumps(skipped, ensure_ascii=False)
    if not pred_df.empty:
        y = pred_df["true_class"].eq("MARKET_LED").astype(int).to_numpy()
        yp = pred_df["pred_class"].eq("MARKET_LED").astype(int).to_numpy()
        row.update(metric_dict(y, yp))
        row["event_errors"] = ";".join(pred_df.loc[pred_df["correct"].eq(0), "linked_event_id"].astype(str).tolist())
    return row, pred_df, pd.DataFrame(audit_rows)


def generate_configs(n_configs: int) -> List[Config]:
    raw = []
    selection_modes = ["fold_local_gap", "fold_local_gap_coverage_weighted", "unsupervised"]
    base_grid = [4, 6, 8, 10, 12, 16, 20]
    sig_grid = [20, 30, 40, 60, 80, 100]
    bins_grid = [1, 2, 3, 4]
    base_cov_grid = [0.3, 0.5, 0.8]
    sig_cov_grid = [0.5, 0.75]
    policies = ["core", "level_trend", "robust", "binned", "all"]
    prototypes = ["centroid_mean", "centroid_median", "medoid"]
    scalers = ["standard", "robust"]
    imputers = ["median", "zero"]

    for vals in product(selection_modes, base_grid, sig_grid, bins_grid, base_cov_grid, sig_cov_grid, policies, prototypes, scalers, imputers):
        selection, bf, sf, bins, bc, sc, policy, proto, scaler, imputer = vals

        # Sensibility score: prefer compact/interpretable, but allow some variety.
        score = 0
        score += 30 if selection.startswith("fold_local_gap") else 10
        score += {4: 8, 6: 12, 8: 16, 10: 14, 12: 12, 16: 8, 20: 4}[bf]
        score += {20: 8, 30: 10, 40: 12, 60: 16, 80: 12, 100: 8}[sf]
        score += {1: 5, 2: 16, 3: 14, 4: 10}[bins]
        score += {0.3: 10, 0.5: 14, 0.8: 12}[bc]
        score += {0.5: 12, 0.75: 10}[sc]
        score += {"core": 14, "level_trend": 13, "robust": 12, "binned": 11, "all": 8}[policy]
        score += {"centroid_mean": 14, "centroid_median": 12, "medoid": 10}[proto]
        score += {"standard": 12, "robust": 11}[scaler]
        score += {"median": 12, "zero": 8}[imputer]

        # Avoid weird bins for policies with no bins effect.
        if policy not in {"binned", "all"} and bins > 2:
            score -= 8
        # Prefer median imputer unless explicitly exploring zero.
        if imputer == "zero" and policy == "robust":
            score -= 2
        raw.append((score, vals))

    # Deterministic, diverse-ish ordering:
    raw = sorted(raw, key=lambda x: x[0], reverse=True)

    selected = []
    seen_keys = set()
    for score, vals in raw:
        selection, bf, sf, bins, bc, sc, policy, proto, scaler, imputer = vals
        diversity_key = (selection, bf, sf, bins, policy, proto)
        # allow repeats across coverage/scaler/imputer but do not let one small corner dominate too much
        count_similar = sum(1 for c in selected if (c.selection_mode, c.max_base_features, c.max_signature_features, c.signature_bins, c.signature_policy, c.prototype_type) == diversity_key)
        if count_similar >= 2:
            continue
        idx = len(selected) + 1
        config_id = f"abom{idx:03d}_{selection}_bf{bf}_sf{sf}_b{bins}_bc{bc}_sc{sc}_{policy}_{proto}_{scaler}_{imputer}"
        selected.append(Config(
            config_id=config_id,
            selection_mode=selection,
            max_base_features=bf,
            max_signature_features=sf,
            signature_bins=bins,
            min_base_coverage=bc,
            min_signature_coverage=sc,
            signature_policy=policy,
            prototype_type=proto,
            scaler=scaler,
            imputer=imputer,
        ))
        if len(selected) >= n_configs:
            break

    return selected


def add_rank(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    m = metrics.copy()
    for c in ["event_accuracy", "event_balanced_accuracy", "event_n", "event_mcc"]:
        if c not in m.columns:
            m[c] = np.nan
    m["event_accuracy_num"] = pd.to_numeric(m["event_accuracy"], errors="coerce").fillna(-1)
    m["event_balanced_accuracy_num"] = pd.to_numeric(m["event_balanced_accuracy"], errors="coerce").fillna(0)
    m["event_n_num"] = pd.to_numeric(m["event_n"], errors="coerce").fillna(0)
    m["event_mcc_num"] = pd.to_numeric(m["event_mcc"], errors="coerce").fillna(0)
    m["rolling_penalty"] = m["eval_mode"].astype(str).str.contains("rolling", case=False, na=False).astype(int) * 20
    m["rank_score"] = (
        m["event_accuracy_num"] * 1000
        + m["event_balanced_accuracy_num"] * 100
        + m["event_n_num"] * 10
        + m["event_mcc_num"] * 5
        - m["rolling_penalty"]
    )
    return m.sort_values(["rank_score", "event_accuracy_num", "event_balanced_accuracy_num"], ascending=False).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix-csv", default=str(DEFAULT_PREFIX))
    ap.add_argument("--n-configs", type=int, default=150)
    ap.add_argument("--include-alert-features", action="store_true")
    args = ap.parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)

    raw = read_prefix(Path(args.prefix_csv))
    df = prepare_strict(raw)
    candidate_cols = numeric_candidate_cols(df, allow_alert_features=bool(args.include_alert_features))

    configs = generate_configs(int(args.n_configs))
    pd.DataFrame([asdict(c) for c in configs]).to_csv(OUTDIR / "architecture_sweep_150_config_proposals.csv", index=False)

    metric_rows = []
    pred_frames = []
    audit_frames = []

    for cfg in configs:
        for eval_mode in ["diagnostic_leave_one_event_out", "prospective_rolling_prior_events"]:
            row, pred, audit = evaluate_config(df, candidate_cols, cfg, eval_mode)
            metric_rows.append(row)
            if not pred.empty:
                pred_frames.append(pred)
            if not audit.empty:
                audit_frames.append(audit)

    metrics = add_rank(pd.DataFrame(metric_rows))
    metrics.to_csv(OUTDIR / "architecture_sweep_150_metrics.csv", index=False)

    preds = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    preds.to_csv(OUTDIR / "architecture_sweep_150_event_predictions.csv", index=False)

    audits = pd.concat(audit_frames, ignore_index=True) if audit_frames else pd.DataFrame()
    audits.to_csv(OUTDIR / "architecture_sweep_150_feature_audit.csv", index=False)

    summary = pd.DataFrame()
    if not metrics.empty:
        summary = (
            metrics.groupby([
                "eval_mode", "selection_mode", "signature_policy",
                "prototype_type", "scaler", "imputer"
            ], dropna=False)
            .agg(
                runs=("config_id", "size"),
                best_event_accuracy=("event_accuracy_num", "max"),
                mean_event_accuracy=("event_accuracy_num", "mean"),
                best_event_balanced_accuracy=("event_balanced_accuracy_num", "max"),
                mean_event_balanced_accuracy=("event_balanced_accuracy_num", "mean"),
                best_rank_score=("rank_score", "max"),
                five_of_six_or_better=("event_accuracy_num", lambda s: int((s >= 5/6 - 1e-9).sum())),
                perfect_runs=("event_accuracy_num", lambda s: int((s >= 1.0 - 1e-9).sum())),
            )
            .reset_index()
            .sort_values(["best_rank_score", "five_of_six_or_better", "mean_event_accuracy"], ascending=False)
        )
    summary.to_csv(OUTDIR / "architecture_sweep_150_config_summary.csv", index=False)

    leader = metrics.iloc[0].to_dict() if not metrics.empty else {}
    leader_preds = preds[
        preds["config_id"].eq(leader.get("config_id", "")) &
        preds["eval_mode"].eq(leader.get("eval_mode", ""))
    ].copy() if not preds.empty and leader else pd.DataFrame()
    leader_preds.to_csv(OUTDIR / "architecture_sweep_150_leader_event_predictions.csv", index=False)

    decision = pd.DataFrame([{
        "status": "RUN03_MATERIALIZATION_PROTOTYPE_COSINE_ARCHITECTURE_SWEEP_V1_COMPLETE",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prefix_source": str(args.prefix_csv),
        "strict_prefix_rows": int(len(df)),
        "strict_events": int(df["linked_event_id"].nunique()) if not df.empty else 0,
        "class_counts_json": json.dumps(df["linked_materialization_class"].value_counts().to_dict(), ensure_ascii=False) if not df.empty else "{}",
        "candidate_feature_count": int(len(candidate_cols)),
        "include_alert_features": bool(args.include_alert_features),
        "configs_requested": int(args.n_configs),
        "configs_generated": int(len(configs)),
        "metric_rows": int(len(metrics)),
        "leader_config_id": leader.get("config_id", ""),
        "leader_eval_mode": leader.get("eval_mode", ""),
        "leader_selection_mode": leader.get("selection_mode", ""),
        "leader_signature_policy": leader.get("signature_policy", ""),
        "leader_prototype_type": leader.get("prototype_type", ""),
        "leader_scaler": leader.get("scaler", ""),
        "leader_imputer": leader.get("imputer", ""),
        "leader_event_n": leader.get("event_n", ""),
        "leader_event_accuracy": leader.get("event_accuracy", ""),
        "leader_event_balanced_accuracy": leader.get("event_balanced_accuracy", ""),
        "leader_event_mcc": leader.get("event_mcc", ""),
        "leader_event_errors": leader.get("event_errors", ""),
        "recommendation": "Use this as the final focused architecture_sweep check around event_signature_prototype_cosine. Prefer stable 5/6+ diagnostic LOGO results under fold-local selection; report rolling-prior as temporal audit.",
        "errors": [],
    }])
    decision.to_csv(OUTDIR / "architecture_sweep_150_decision.csv", index=False)

    lines = [
        "# Run03 materialization prototype-cosine architecture_sweep check v1\n",
        "Purpose: focused 150-configuration architecture_sweep check around independent event-signature prototype cosine materialization.\n",
        "## Decision\n", md(decision, 10),
        "\n## Top metrics\n", md(metrics, 80),
        "\n## Configuration stability summary\n", md(summary, 80),
        "\n## Leader event predictions\n", md(leader_preds, 20),
        "\n## Config proposals preview\n", md(pd.DataFrame([asdict(c) for c in configs]), 30),
        "\n## Interpretation\n",
        "This script tests only sensible variants of the selected prototype-cosine materialization head. All feature and signature selection is fold-local. Transmission outputs and severity_class are banned as features. Diagnostic LOGO should be read as separability evidence, not external validation; rolling-prior is a stricter temporal audit limited by six strict events.",
    ]
    report = OUTDIR / "RUN03_MATERIALIZATION_PROTOTYPE_COSINE_ARCHITECTURE_SWEEP_V1_REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")

    lock = decision.iloc[0].to_dict()
    lock["report_sha256"] = sha256_file(report)
    (OUTDIR / "RUN03_MATERIALIZATION_PROTOTYPE_COSINE_ARCHITECTURE_SWEEP_V1_LOCK.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(json.dumps(lock, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

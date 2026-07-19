#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run 03 global transmission layer v1
===================================

Purpose
-------
Build a model-derived transmission decomposition after the global binary and
severity layers have been closed.

This script does NOT use preliminary event-level channel/materialization labels as
final thesis claims. It uses the canonical feature registry and the selected
model's rolling coefficients/features to estimate which canonical variable
blocks drive watch/alert months:

    market / banking / macroeconomic

For the selected Run03 global binary model the empirical feature universe is
market_banking_change_mean with fold-local top-pair interactions, so the likely
transmission output is a market/banking decomposition. Macroeconomic remains in
the ontology but may be structurally absent from the selected model.

Status
------
Development audit above closed binary+severity layers. Not independent
external validation and not a causal channel proof.

Main output
-----------
- run03_global_transmission_layer_v1/monthly_model_derived_transmission.csv
- run03_global_transmission_layer_v1/event_model_derived_transmission_matrix.csv
- run03_global_transmission_layer_v1/transmission_feature_weight_audit.csv
- run03_global_transmission_layer_v1/transmission_group_summary.csv
- run03_global_transmission_layer_v1/transmission_method_audit.csv
- run03_global_transmission_layer_v1/RUN03_GLOBAL_TRANSMISSION_LAYER_V1_REPORT.md
- run03_global_transmission_layer_v1/RUN03_GLOBAL_TRANSMISSION_LAYER_V1_LOCK.json
"""

from __future__ import annotations

import importlib
import json
import math
import re
import sys
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run03_global_transmission_layer_v1"
OUT.mkdir(parents=True, exist_ok=True)

SELECTED_SCORE_NAME = "ablogit_market_banking_change_mean_top_pairs_k4_elasticnet_C0.1_r0.8"
SELECTED_FEATURE_SET = "market_banking_change_mean"
SELECTED_POLICY_CAP = 0.40
SELECTED_BINARY_THRESHOLD = 0.675
SELECTED_ALERT_SCORE_FORMULA = "min(pca_signal_anomaly, short_h12_risk)"
SELECTED_ALERT_THRESHOLD = 0.700
CANONICAL_GROUPS = ("market", "banking", "macroeconomic")
SNAPSHOTS = ("A", "B")
H_WINDOW = 24

FALLBACK_EVENT_ONSETS = {
    "EVT_GLB_1990_NORDIC_BANKING": "1990-07-01",
    "EVT_GLB_1994_TEQUILA": "1994-12-01",
    "EVT_GLB_1997_ASIAN": "1997-07-01",
    "EVT_GLB_2007_GFC": "2007-08-01",
    "EVT_GLB_2010_EURO_DEBT": "2010-05-01",
    "EVT_GLB_2023_BANK_STRESS": "2023-03-01",
}

REGISTRY_PATH = ROOT / "registries" / "event_registry_v2.csv"
FEATURE_REGISTRY_PATH = ROOT / "registries" / "feature_registry_v2.csv"
SOURCE_REGISTRY_PATH = ROOT / "registries" / "source_registry_v2.csv"
SEVERITY_MONTHLY_PATH = ROOT / "run03_global_severity_layer_v22" / "monthly_global_severity.csv"
SEVERITY_DECISION_SUMMARY_PATH = ROOT / "run03_global_severity_decision_audit" / "severity_decision_summary.csv"
SEVERITY_EVENT_MATRIX_PATH = ROOT / "run03_global_severity_decision_audit" / "selected_event_matrix.csv"
KB_FOCUSED_LOCK_PATH = ROOT / "run03_kb_focused_repair_audit" / "RUN03_KB_FOCUSED_REPAIR_AUDIT_LOCK.json"
ABOM_DIR = ROOT / "selection_binary_architecture"
ABOM_AUDIT_PATH = ABOM_DIR / "architecture_sweep_fold_audit.csv"


@dataclass
class MethodStatus:
    method: str
    high_fidelity_refit: bool
    coefficient_audit_available: bool
    monthly_rows: int
    feature_weight_rows: int
    errors: list[str]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def md_table(df: pd.DataFrame, index: bool = False, max_rows: int | None = None) -> str:
    if df is None or len(df) == 0:
        return "No rows."
    frame = df.copy()
    if max_rows is not None and len(frame) > max_rows:
        frame = frame.head(max_rows)
    try:
        return frame.to_markdown(index=index)
    except Exception:
        return frame.to_string(index=index)


def norm_group(value: Any) -> str:
    s = str(value or "").strip().lower()
    if s in {"market", "markets", "mkt"}:
        return "market"
    if s in {"bank", "banking", "banks", "financial_intermediary", "financial"}:
        return "banking"
    if s in {"macro", "macroeconomic", "macroeconomics", "macroeconomy"}:
        return "macroeconomic"
    return ""


def load_feature_group_map() -> dict[int, str]:
    fr = read_csv(FEATURE_REGISTRY_PATH)
    mapping: dict[int, str] = {}
    if fr.empty:
        # Known Run03 canonical fallback from focused KB audit: 1-6 market, 7-12 banking, 13-18 macro.
        for i in range(1, 7):
            mapping[i] = "market"
        for i in range(7, 13):
            mapping[i] = "banking"
        for i in range(13, 19):
            mapping[i] = "macroeconomic"
        return mapping
    var_col = "var_id" if "var_id" in fr.columns else fr.columns[0]
    group_col = "block" if "block" in fr.columns else ("group" if "group" in fr.columns else None)
    if group_col is None:
        return mapping
    for _, row in fr.iterrows():
        try:
            var_id = int(str(row[var_col]).replace("v", "").replace("V", ""))
        except Exception:
            continue
        group = norm_group(row[group_col])
        if group:
            mapping[var_id] = group
    return mapping


def parse_feature_groups(feature_name: str, feature_group_map: dict[int, str]) -> tuple[list[str], str, str]:
    """Return canonical groups, interaction_type, parser_note."""
    s = str(feature_name)
    ids: list[int] = []
    for m in re.finditer(r"v(\d{2})", s, flags=re.IGNORECASE):
        try:
            ids.append(int(m.group(1)))
        except Exception:
            pass
    # Some generated terms may contain bare var IDs in separators, e.g. 01__07.
    if not ids:
        for m in re.finditer(r"(?<!\d)(\d{1,2})(?!\d)", s):
            val = int(m.group(1))
            if 1 <= val <= 18:
                ids.append(val)
    groups = [feature_group_map[i] for i in ids if i in feature_group_map]
    # String fallback for block/stack/fixed features.
    low = s.lower()
    if not groups:
        if "market_banking" in low:
            groups = ["market", "banking"]
        elif "market" in low and "bank" in low:
            groups = ["market", "banking"]
        elif "market" in low:
            groups = ["market"]
        elif "bank" in low:
            groups = ["banking"]
        elif "macro" in low:
            groups = ["macroeconomic"]
    uniq = []
    for g in groups:
        if g and g not in uniq:
            uniq.append(g)
    if not uniq:
        return [], "unknown", "no_group_match"
    if len(uniq) == 1:
        return uniq, f"within_{uniq[0]}", "parsed"
    return uniq, " x ".join(uniq), "parsed"


def selected_global_events() -> pd.DataFrame:
    reg = read_csv(REGISTRY_PATH)
    rows = []
    if not reg.empty and "event_id" in reg.columns:
        sub = reg[reg["event_id"].isin(FALLBACK_EVENT_ONSETS)].copy()
        if not sub.empty:
            onset_col = "onset_canonical" if "onset_canonical" in sub.columns else "onset_date" if "onset_date" in sub.columns else None
            acute_col = "acute_end" if "acute_end" in sub.columns else None
            for _, r in sub.iterrows():
                rows.append({
                    "event_id": r.get("event_id"),
                    "event_name": r.get("event_name", r.get("event_id")),
                    "onset_date": pd.to_datetime(r.get(onset_col), errors="coerce") if onset_col else pd.NaT,
                    "acute_end": pd.to_datetime(r.get(acute_col), errors="coerce") if acute_col else pd.NaT,
                    "source_name": r.get("source_name", ""),
                    "source_url": r.get("source_url", ""),
                    "crisis_family": r.get("crisis_family", ""),
                    "target_role": r.get("target_role", ""),
                })
    if not rows:
        for eid, onset in FALLBACK_EVENT_ONSETS.items():
            rows.append({
                "event_id": eid,
                "event_name": eid,
                "onset_date": pd.to_datetime(onset),
                "acute_end": pd.NaT,
                "source_name": "fallback",
                "source_url": "",
                "crisis_family": "",
                "target_role": "PRIMARY_CRISIS",
            })
    out = pd.DataFrame(rows)
    out["onset_date"] = pd.to_datetime(out["onset_date"], errors="coerce")
    return out.sort_values("onset_date").reset_index(drop=True)


def load_severity_monthly() -> pd.DataFrame:
    df = read_csv(SEVERITY_MONTHLY_PATH)
    if df.empty:
        return df
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Normalize useful columns if names changed slightly.
    if "severity_class" not in df.columns:
        if "severity" in df.columns:
            df["severity_class"] = df["severity"]
        elif "alert" in df.columns and "binary_signal" in df.columns:
            df["severity_class"] = np.where(df["binary_signal"].astype(int).eq(0), "calm", np.where(df["alert"].astype(int).eq(1), "alert", "watch"))
    if "binary_signal" not in df.columns:
        if "selected_binary_signal" in df.columns:
            df["binary_signal"] = df["selected_binary_signal"]
        else:
            df["binary_signal"] = df.get("severity_class", "calm").astype(str).isin(["watch", "alert"]).astype(int)
    return df


def find_selected_oof() -> pd.DataFrame:
    rows = []
    for path in sorted(ABOM_DIR.glob("oof_top*.csv")):
        df = read_csv(path)
        if not df.empty and "score_name" in df.columns:
            if df["score_name"].astype(str).eq(SELECTED_SCORE_NAME).any():
                df["oof_source_file"] = str(path.relative_to(ROOT))
                rows.append(df)
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame()


def make_logit_kwargs(candidate: Any) -> dict[str, Any]:
    penalty = getattr(candidate, "penalty")
    solver = "saga" if penalty in {"elasticnet", "l1", "l2"} else "lbfgs"
    kwargs: dict[str, Any] = {
        "penalty": penalty,
        "C": float(getattr(candidate, "C")),
        "solver": solver,
        "class_weight": getattr(candidate, "class_weight"),
        "max_iter": 15000,
        "random_state": 42,
        "n_jobs": 1,
    }
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = float(getattr(candidate, "l1_ratio") if getattr(candidate, "l1_ratio") is not None else 0.5)
    return kwargs


def contribution_decomposition_from_refit(feature_group_map: dict[int, str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """High-fidelity path: refit selected rolling candidate and compute per-month coefficient*standardized-value group contributions."""
    errors: list[str] = []
    monthly_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    sys.path.insert(0, str(ROOT))
    try:
        abom = importlib.import_module("selection_binary_architecture")
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), [f"import_architecture_sweep_failed: {exc}"]

    try:
        candidates = [c for c in abom.make_candidates() if c.score_name == SELECTED_SCORE_NAME]
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), [f"make_candidates_failed: {exc}"]
    if not candidates:
        return pd.DataFrame(), pd.DataFrame(), ["selected_candidate_not_found_in_architecture_sweep_grid"]

    for candidate in candidates:
        try:
            pool = abom.load_feature_pool(candidate.snapshot)
            calendar = abom.fc.normalize_calendar(pool["variable_directional_v1"])
            blocks = abom.fc.make_rolling_blocks(pool["variable_directional_v1"], calendar)
            usable = blocks[blocks["status"].eq("usable")].copy()
            idx = pool["variable_directional_v1"].index
        except Exception as exc:
            errors.append(f"{candidate.snapshot}: load_pool_or_blocks_failed: {exc}")
            continue

        for row in usable.itertuples(index=False):
            try:
                train_start = pd.Timestamp(row.training_start)
                train_end = pd.Timestamp(row.training_end)
                val_start = pd.Timestamp(row.validation_start)
                val_end = pd.Timestamp(row.validation_end)
                elig = calendar.reindex(idx)["eligible"].eq(1).to_numpy()
                train_mask = (idx >= train_start) & (idx <= train_end) & elig
                val_mask = (idx >= val_start) & (idx <= val_end) & elig
                train_index = idx[train_mask]
                val_index = idx[val_mask]
                if len(train_index) < abom.MIN_TRAIN_ROWS or len(val_index) == 0:
                    continue
                y_train = calendar.reindex(train_index)["y"].astype(int).to_numpy()
                if int(y_train.sum()) < abom.MIN_TRAIN_POSITIVE or int((y_train == 0).sum()) < abom.MIN_TRAIN_NEGATIVE:
                    continue
                X_train, X_val, design_audit = abom.build_design_matrices(candidate, pool, train_index, val_index, y_train)
                pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(**make_logit_kwargs(candidate))),
                ])
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    pipe.fit(X_train, y_train)
                Xv = pipe.named_steps["imputer"].transform(X_val)
                Xv = pipe.named_steps["scaler"].transform(Xv)
                coefs = np.asarray(pipe.named_steps["model"].coef_).ravel()
                cols = list(map(str, X_train.columns))
                contrib = Xv * coefs.reshape(1, -1)
                raw = pipe.predict_proba(X_val)[:, 1]
                # Keep feature audit for all non-zero-ish features, not every noise coefficient.
                nz_mask = np.abs(coefs) > 1e-10
                for col, coef in zip(np.array(cols)[nz_mask], coefs[nz_mask]):
                    groups, interaction_type, parser_note = parse_feature_groups(str(col), feature_group_map)
                    feature_rows.append({
                        "snapshot": candidate.snapshot,
                        "block_id": getattr(row, "block_id"),
                        "training_start": train_start.date().isoformat(),
                        "training_end": train_end.date().isoformat(),
                        "validation_start": val_start.date().isoformat(),
                        "validation_end": val_end.date().isoformat(),
                        "feature_name": str(col),
                        "coefficient": float(coef),
                        "abs_coefficient": float(abs(coef)),
                        "parsed_groups": "|".join(groups),
                        "interaction_type": interaction_type,
                        "parser_note": parser_note,
                    })
                for i, date in enumerate(val_index):
                    group_signed = {g: 0.0 for g in CANONICAL_GROUPS}
                    group_abs = {g: 0.0 for g in CANONICAL_GROUPS}
                    unknown_abs = 0.0
                    interaction_abs: dict[str, float] = {}
                    total_abs = 0.0
                    for j, col in enumerate(cols):
                        c = float(contrib[i, j])
                        if not math.isfinite(c) or abs(c) <= 1e-14:
                            continue
                        groups, interaction_type, _ = parse_feature_groups(str(col), feature_group_map)
                        ac = abs(c)
                        total_abs += ac
                        interaction_abs[interaction_type] = interaction_abs.get(interaction_type, 0.0) + ac
                        if groups:
                            share = 1.0 / len(groups)
                            for g in groups:
                                group_signed[g] += c * share
                                group_abs[g] += ac * share
                        else:
                            unknown_abs += ac
                    total_known_abs = sum(group_abs.values())
                    denom = total_known_abs if total_known_abs > 0 else np.nan
                    shares = {f"{g}_share_abs": (group_abs[g] / denom if denom and math.isfinite(denom) else np.nan) for g in CANONICAL_GROUPS}
                    sorted_groups = sorted(CANONICAL_GROUPS, key=lambda g: group_abs[g], reverse=True)
                    top_group = sorted_groups[0] if total_known_abs > 0 else "unknown"
                    second_group = sorted_groups[1] if total_known_abs > 0 else "unknown"
                    top_share = shares.get(f"{top_group}_share_abs", np.nan) if top_group != "unknown" else np.nan
                    second_share = shares.get(f"{second_group}_share_abs", np.nan) if second_group != "unknown" else np.nan
                    if top_group != "unknown" and math.isfinite(top_share) and math.isfinite(second_share) and (top_share - second_share) < 0.15:
                        primary_channel = "mixed_" + "_".join(sorted([top_group, second_group]))
                    else:
                        primary_channel = top_group
                    top_interaction = max(interaction_abs.items(), key=lambda kv: kv[1])[0] if interaction_abs else "unknown"
                    monthly_rows.append({
                        "date": pd.Timestamp(date),
                        "snapshot": candidate.snapshot,
                        "block_id": getattr(row, "block_id"),
                        "score_name": candidate.score_name,
                        "raw_score_refit": float(raw[i]),
                        "total_abs_contribution": float(total_abs),
                        "known_abs_contribution": float(total_known_abs),
                        "unknown_abs_contribution": float(unknown_abs),
                        "market_signed_contribution": group_signed["market"],
                        "banking_signed_contribution": group_signed["banking"],
                        "macroeconomic_signed_contribution": group_signed["macroeconomic"],
                        "market_abs_contribution": group_abs["market"],
                        "banking_abs_contribution": group_abs["banking"],
                        "macroeconomic_abs_contribution": group_abs["macroeconomic"],
                        **shares,
                        "top_group": top_group,
                        "second_group": second_group,
                        "top_group_share_abs": top_share,
                        "second_group_share_abs": second_share,
                        "primary_transmission_channel": primary_channel,
                        "top_interaction_type": top_interaction,
                        "decomposition_method": "coefficient_x_standardized_value_refit",
                    })
            except Exception as exc:
                errors.append(f"{candidate.snapshot}/{getattr(row, 'block_id', '?')}: {exc}")
                continue
    return pd.DataFrame(monthly_rows), pd.DataFrame(feature_rows), errors


def contribution_decomposition_from_audit(feature_group_map: dict[int, str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Fallback: use top_weights_json in fold audit, block-level only."""
    audit = read_csv(ABOM_AUDIT_PATH)
    oof = find_selected_oof()
    errors: list[str] = []
    if audit.empty:
        return pd.DataFrame(), pd.DataFrame(), ["architecture_sweep_fold_audit_missing"]
    if oof.empty:
        return pd.DataFrame(), pd.DataFrame(), ["selected_oof_missing"]
    a = audit[audit.get("score_name", "").astype(str).eq(SELECTED_SCORE_NAME)].copy()
    if a.empty:
        return pd.DataFrame(), pd.DataFrame(), ["selected_score_missing_in_fold_audit"]
    feature_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    for _, r in a.iterrows():
        try:
            weights = json.loads(r.get("top_weights_json", "{}") or "{}")
        except Exception:
            weights = {}
        group_abs = {g: 0.0 for g in CANONICAL_GROUPS}
        interaction_abs: dict[str, float] = {}
        unknown_abs = 0.0
        for feat, coef in weights.items():
            coef = float(coef)
            groups, interaction_type, parser_note = parse_feature_groups(feat, feature_group_map)
            ac = abs(coef)
            interaction_abs[interaction_type] = interaction_abs.get(interaction_type, 0.0) + ac
            if groups:
                for g in groups:
                    group_abs[g] += ac / len(groups)
            else:
                unknown_abs += ac
            feature_rows.append({
                "snapshot": r.get("snapshot"),
                "block_id": r.get("block_id"),
                "training_start": r.get("training_start"),
                "training_end": r.get("training_end"),
                "validation_start": r.get("validation_start"),
                "validation_end": r.get("validation_end"),
                "feature_name": feat,
                "coefficient": coef,
                "abs_coefficient": ac,
                "parsed_groups": "|".join(groups),
                "interaction_type": interaction_type,
                "parser_note": parser_note,
            })
        known = sum(group_abs.values())
        shares = {f"{g}_share_abs": group_abs[g] / known if known > 0 else np.nan for g in CANONICAL_GROUPS}
        sorted_groups = sorted(CANONICAL_GROUPS, key=lambda g: group_abs[g], reverse=True)
        top_group = sorted_groups[0] if known > 0 else "unknown"
        second_group = sorted_groups[1] if known > 0 else "unknown"
        top_share = shares.get(f"{top_group}_share_abs", np.nan) if top_group != "unknown" else np.nan
        second_share = shares.get(f"{second_group}_share_abs", np.nan) if second_group != "unknown" else np.nan
        primary = "mixed_" + "_".join(sorted([top_group, second_group])) if top_group != "unknown" and math.isfinite(top_share) and math.isfinite(second_share) and top_share - second_share < 0.15 else top_group
        block_rows.append({
            "snapshot": r.get("snapshot"),
            "block_id": r.get("block_id"),
            "market_abs_contribution": group_abs["market"],
            "banking_abs_contribution": group_abs["banking"],
            "macroeconomic_abs_contribution": group_abs["macroeconomic"],
            **shares,
            "top_group": top_group,
            "second_group": second_group,
            "top_group_share_abs": top_share,
            "second_group_share_abs": second_share,
            "primary_transmission_channel": primary,
            "top_interaction_type": max(interaction_abs.items(), key=lambda kv: kv[1])[0] if interaction_abs else "unknown",
            "decomposition_method": "fold_top_weight_proxy",
        })
    block_df = pd.DataFrame(block_rows)
    if block_df.empty:
        return pd.DataFrame(), pd.DataFrame(feature_rows), ["fold_top_weight_proxy_empty"]
    if "date" in oof.columns:
        oof["date"] = pd.to_datetime(oof["date"], errors="coerce")
    join_cols = [c for c in ["snapshot", "block_id"] if c in oof.columns and c in block_df.columns]
    if not join_cols:
        return pd.DataFrame(), pd.DataFrame(feature_rows), ["cannot_join_oof_to_fold_audit"]
    monthly = oof.merge(block_df, on=join_cols, how="left")
    return monthly, pd.DataFrame(feature_rows), errors


def merge_severity(monthly: pd.DataFrame) -> pd.DataFrame:
    sev = load_severity_monthly()
    m = monthly.copy()
    if m.empty:
        return m
    m["date"] = pd.to_datetime(m["date"], errors="coerce")
    if not sev.empty and "date" in sev.columns and "snapshot" in sev.columns:
        sev_cols = [c for c in [
            "date", "snapshot", "severity_class", "binary_signal", "alert", "alert_signal", "selected_alert", "score_selected",
            "risk_score", "smoothed_risk", "short_h12_risk", "pca_signal_anomaly", "alert_trigger_score", "event_id",
        ] if c in sev.columns]
        sev_small = sev[sev_cols].copy()
        rename = {}
        for c in sev_small.columns:
            if c not in {"date", "snapshot"} and c in m.columns:
                rename[c] = f"severity_{c}"
        sev_small = sev_small.rename(columns=rename)
        m = m.merge(sev_small, on=["date", "snapshot"], how="left")
    if "severity_class" not in m.columns:
        if "severity_severity_class" in m.columns:
            m["severity_class"] = m["severity_severity_class"]
        elif "binary_signal" in m.columns:
            m["severity_class"] = np.where(m["binary_signal"].astype(float).fillna(0).eq(0), "calm", "watch")
        elif "y" in m.columns:
            m["severity_class"] = "unknown"
    return m


def attach_event_windows(monthly: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if monthly.empty:
        return monthly
    rows = []
    m = monthly.copy()
    m["date"] = pd.to_datetime(m["date"], errors="coerce")
    for _, ev in events.iterrows():
        onset = pd.Timestamp(ev["onset_date"])
        start = onset - pd.DateOffset(months=H_WINDOW)
        end = onset - pd.DateOffset(months=1)
        sub = m[(m["date"] >= start) & (m["date"] <= end)].copy()
        if sub.empty:
            continue
        sub["event_id_window"] = ev["event_id"]
        sub["event_name_window"] = ev.get("event_name", ev["event_id"])
        sub["onset_date_window"] = onset
        sub["lead_months_window"] = ((onset.year - sub["date"].dt.year) * 12 + (onset.month - sub["date"].dt.month)).astype(int)
        rows.append(sub)
    if not rows:
        return m
    return pd.concat(rows, ignore_index=True)


def summarize_events(event_monthly: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if event_monthly.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["event_id_window", "snapshot"]
    signal_classes = {"watch", "alert"}
    for (eid, snap), sub in event_monthly.groupby(group_cols, dropna=False):
        sig = sub[sub["severity_class"].astype(str).isin(signal_classes)].copy()
        alert = sub[sub["severity_class"].astype(str).eq("alert")].copy()
        if sig.empty:
            rows.append({"event_id": eid, "snapshot": snap, "signal_months": 0, "alert_months": 0})
            continue
        group_abs_sum = {g: float(sig[f"{g}_abs_contribution"].fillna(0).sum()) for g in CANONICAL_GROUPS if f"{g}_abs_contribution" in sig.columns}
        total = sum(group_abs_sum.values())
        shares = {f"{g}_signal_share_abs": group_abs_sum.get(g, 0.0) / total if total > 0 else np.nan for g in CANONICAL_GROUPS}
        alert_abs_sum = {g: float(alert[f"{g}_abs_contribution"].fillna(0).sum()) for g in CANONICAL_GROUPS if f"{g}_abs_contribution" in alert.columns}
        atotal = sum(alert_abs_sum.values())
        alert_shares = {f"{g}_alert_share_abs": alert_abs_sum.get(g, 0.0) / atotal if atotal > 0 else np.nan for g in CANONICAL_GROUPS}
        primary = max(CANONICAL_GROUPS, key=lambda g: shares.get(f"{g}_signal_share_abs", -1)) if total > 0 else "unknown"
        aprimary = max(CANONICAL_GROUPS, key=lambda g: alert_shares.get(f"{g}_alert_share_abs", -1)) if atotal > 0 else "none"
        top_interaction = sig["top_interaction_type"].mode().iat[0] if "top_interaction_type" in sig.columns and not sig["top_interaction_type"].dropna().empty else "unknown"
        rows.append({
            "event_id": eid,
            "snapshot": snap,
            "event_name": sig.get("event_name_window", pd.Series([eid])).iloc[0],
            "onset_date": sig.get("onset_date_window", pd.Series([pd.NaT])).iloc[0],
            "signal_months": int(len(sig)),
            "watch_months": int(sig["severity_class"].astype(str).eq("watch").sum()),
            "alert_months": int(sig["severity_class"].astype(str).eq("alert").sum()),
            "first_signal_date": sig["date"].min(),
            "first_alert_date": alert["date"].min() if not alert.empty else pd.NaT,
            "min_signal_lead": int(sig["lead_months_window"].min()) if "lead_months_window" in sig.columns else np.nan,
            "max_signal_lead": int(sig["lead_months_window"].max()) if "lead_months_window" in sig.columns else np.nan,
            "primary_signal_transmission": primary,
            "primary_alert_transmission": aprimary,
            "top_interaction_type_mode": top_interaction,
            **shares,
            **alert_shares,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Cross-snapshot compact.
    agg = df.groupby("event_id", dropna=False).agg(
        event_name=("event_name", "first"),
        onset_date=("onset_date", "first"),
        snapshots=("snapshot", "nunique"),
        min_signal_months=("signal_months", "min"),
        max_signal_months=("signal_months", "max"),
        min_alert_months=("alert_months", "min"),
        max_alert_months=("alert_months", "max"),
        primary_signal_transmission_mode=("primary_signal_transmission", lambda s: s.mode().iat[0] if not s.dropna().empty else "unknown"),
        primary_alert_transmission_mode=("primary_alert_transmission", lambda s: s.mode().iat[0] if not s.dropna().empty else "none"),
        top_interaction_type_mode=("top_interaction_type_mode", lambda s: s.mode().iat[0] if not s.dropna().empty else "unknown"),
        market_signal_share_abs=("market_signal_share_abs", "mean"),
        banking_signal_share_abs=("banking_signal_share_abs", "mean"),
        macroeconomic_signal_share_abs=("macroeconomic_signal_share_abs", "mean"),
        market_alert_share_abs=("market_alert_share_abs", "mean"),
        banking_alert_share_abs=("banking_alert_share_abs", "mean"),
        macroeconomic_alert_share_abs=("macroeconomic_alert_share_abs", "mean"),
    ).reset_index()
    return agg


def summarize_group(monthly: pd.DataFrame) -> pd.DataFrame:
    if monthly.empty:
        return pd.DataFrame()
    rows = []
    for severity, sub in monthly.groupby("severity_class", dropna=False):
        row = {"severity_class": severity, "months": int(len(sub))}
        for g in CANONICAL_GROUPS:
            col = f"{g}_share_abs"
            row[f"mean_{g}_share_abs"] = float(sub[col].mean()) if col in sub.columns else np.nan
            row[f"sum_{g}_abs_contribution"] = float(sub.get(f"{g}_abs_contribution", pd.Series(dtype=float)).sum())
        if "primary_transmission_channel" in sub.columns and not sub["primary_transmission_channel"].dropna().empty:
            row["primary_channel_mode"] = sub["primary_transmission_channel"].mode().iat[0]
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(status: MethodStatus, monthly: pd.DataFrame, event_matrix: pd.DataFrame, group_summary: pd.DataFrame, feature_audit: pd.DataFrame, events: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append("# Run 03 global transmission layer v1")
    lines.append("")
    lines.append("Purpose: build a model-derived transmission decomposition after the closed binary and severity layers.")
    lines.append("")
    lines.append("Important status: development decomposition audit. This is not an independent validation result and not a causal proof of crisis channels.")
    lines.append("")
    lines.append("## Fixed upstream layers")
    lines.append("")
    lines.append(f"- Binary score: `{SELECTED_SCORE_NAME}`")
    lines.append(f"- Binary policy: cap `{SELECTED_POLICY_CAP}`, threshold `{SELECTED_BINARY_THRESHOLD}`")
    lines.append(f"- Severity alert rule: `{SELECTED_ALERT_SCORE_FORMULA} >= {SELECTED_ALERT_THRESHOLD}`")
    lines.append("- Canonical transmission ontology: `market / banking / macroeconomic`")
    lines.append("")
    lines.append("## Method status")
    lines.append("")
    method_df = pd.DataFrame([{
        "method": status.method,
        "high_fidelity_refit": status.high_fidelity_refit,
        "coefficient_audit_available": status.coefficient_audit_available,
        "monthly_rows": status.monthly_rows,
        "feature_weight_rows": status.feature_weight_rows,
        "error_count": len(status.errors),
    }])
    lines.append(md_table(method_df))
    lines.append("")
    lines.append("Interpretation: the preferred method is coefficient-by-standardized-value decomposition from a refit of the already selected rolling candidate. If that path failed, the script falls back to fold top-weight proxy and reports it explicitly.")
    lines.append("")
    lines.append("## Evaluated events")
    lines.append("")
    lines.append(md_table(events[[c for c in ["event_id", "event_name", "onset_date", "crisis_family", "source_name"] if c in events.columns]]))
    lines.append("")
    lines.append("## Severity-level transmission summary")
    lines.append("")
    lines.append(md_table(group_summary))
    lines.append("")
    lines.append("## Event-level model-derived transmission matrix")
    lines.append("")
    show_cols = [c for c in [
        "event_id", "event_name", "min_signal_months", "max_signal_months", "min_alert_months", "max_alert_months",
        "primary_signal_transmission_mode", "primary_alert_transmission_mode", "top_interaction_type_mode",
        "market_signal_share_abs", "banking_signal_share_abs", "macroeconomic_signal_share_abs",
        "market_alert_share_abs", "banking_alert_share_abs", "macroeconomic_alert_share_abs",
    ] if c in event_matrix.columns]
    lines.append(md_table(event_matrix[show_cols] if show_cols else event_matrix))
    lines.append("")
    lines.append("## Feature-weight parsing audit")
    lines.append("")
    if not feature_audit.empty:
        parse_summary = feature_audit.groupby(["parser_note", "interaction_type"], dropna=False).size().reset_index(name="rows").sort_values("rows", ascending=False)
        lines.append(md_table(parse_summary, max_rows=30))
    else:
        lines.append("No feature rows.")
    lines.append("")
    lines.append("## Methodological interpretation")
    lines.append("")
    lines.append("This layer is model-derived. It decomposes the selected model's active rolling signal into canonical feature groups. It does not reuse preliminary event-level transmission/materialization labels as final claims. Those labels remain a separate preliminary review queue.")
    lines.append("")
    lines.append("The selected binary model uses the `market_banking_change_mean` universe with fold-local top-pair interactions. Therefore, a weak or absent macroeconomic contribution in this layer does not mean that macroeconomic factors are irrelevant in reality; it means the selected winning binary model did not use macroeconomic variables in its final feature universe.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- The decomposition is based on the selected development model, not on an independent external validation lock.")
    lines.append("- Coefficient-based decomposition is diagnostic and predictive, not causal.")
    lines.append("- Interaction features are allocated across their canonical groups; this is an attribution convention, not a structural equation.")
    lines.append("- Source-backed historical materialization labels remain outside this layer until manually confirmed.")
    if status.errors:
        lines.append("")
        lines.append("## Errors / fallbacks")
        lines.append("")
        for err in status.errors[:30]:
            lines.append(f"- `{err}`")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    ready = status.monthly_rows > 0 and not event_matrix.empty
    lines.append(f"**Transmission model-derived decomposition ready:** `{ready}`")
    lines.append("")
    if ready:
        lines.append("Proceed to transmission decision audit or to materialization-label manual review. Do not treat event-level preliminary expert labels as final source-backed claims yet.")
    else:
        lines.append("Do not proceed; inspect errors and feature parsing.")
    lines.append("")
    lines.append("## Output files")
    lines.append("")
    for name in [
        "monthly_model_derived_transmission.csv",
        "event_model_derived_transmission_matrix.csv",
        "transmission_feature_weight_audit.csv",
        "transmission_group_summary.csv",
        "transmission_method_audit.csv",
        "RUN03_GLOBAL_TRANSMISSION_LAYER_V1_LOCK.json",
    ]:
        lines.append(f"- `{name}`")
    return "\n".join(lines)


def main() -> None:
    feature_group_map = load_feature_group_map()
    events = selected_global_events()
    errors: list[str] = []
    monthly, feature_audit, refit_errors = contribution_decomposition_from_refit(feature_group_map)
    high_fidelity = not monthly.empty
    if not high_fidelity:
        monthly, feature_audit, fallback_errors = contribution_decomposition_from_audit(feature_group_map)
        errors.extend(refit_errors)
        errors.extend(fallback_errors)
        method = "fold_top_weight_proxy"
    else:
        errors.extend(refit_errors)
        method = "coefficient_x_standardized_value_refit"
    monthly = merge_severity(monthly)
    event_monthly = attach_event_windows(monthly, events)
    event_matrix = summarize_events(event_monthly, events)
    group_summary = summarize_group(monthly)

    status = MethodStatus(
        method=method,
        high_fidelity_refit=bool(high_fidelity),
        coefficient_audit_available=not feature_audit.empty,
        monthly_rows=int(len(monthly)),
        feature_weight_rows=int(len(feature_audit)),
        errors=errors,
    )

    # Exports
    monthly.to_csv(OUT / "monthly_model_derived_transmission.csv", index=False)
    event_monthly.to_csv(OUT / "event_window_monthly_transmission_long.csv", index=False)
    event_matrix.to_csv(OUT / "event_model_derived_transmission_matrix.csv", index=False)
    feature_audit.to_csv(OUT / "transmission_feature_weight_audit.csv", index=False)
    group_summary.to_csv(OUT / "transmission_group_summary.csv", index=False)
    method_df = pd.DataFrame([{
        "method": status.method,
        "high_fidelity_refit": status.high_fidelity_refit,
        "coefficient_audit_available": status.coefficient_audit_available,
        "monthly_rows": status.monthly_rows,
        "feature_weight_rows": status.feature_weight_rows,
        "error_count": len(status.errors),
        "global_binary_layer_closed": True,
        "global_severity_layer_closed": True,
        "canonical_groups": "market|banking|macroeconomic",
        "transmission_layer_model_derived_ready": bool(status.monthly_rows > 0 and not event_matrix.empty),
        "event_label_materialization_final_claims_ready": False,
    }])
    method_df.to_csv(OUT / "transmission_method_audit.csv", index=False)
    report = write_report(status, monthly, event_matrix, group_summary, feature_audit, events)
    (OUT / "RUN03_GLOBAL_TRANSMISSION_LAYER_V1_REPORT.md").write_text(report, encoding="utf-8")
    lock = {
        "status": "RUN03_GLOBAL_TRANSMISSION_LAYER_V1_COMPLETE",
        "global_binary_layer_closed": True,
        "global_severity_layer_closed": True,
        "selected_binary_score": SELECTED_SCORE_NAME,
        "selected_alert_formula": SELECTED_ALERT_SCORE_FORMULA,
        "canonical_variable_groups": list(CANONICAL_GROUPS),
        "method": status.method,
        "high_fidelity_refit": status.high_fidelity_refit,
        "monthly_rows": status.monthly_rows,
        "event_matrix_rows": int(len(event_matrix)),
        "feature_weight_rows": status.feature_weight_rows,
        "error_rows": len(status.errors),
        "transmission_layer_model_derived_ready": bool(status.monthly_rows > 0 and not event_matrix.empty),
        "transmission_layer_ready_for_final_claims": bool(status.monthly_rows > 0 and not event_matrix.empty),
        "materialization_layer_ready_for_final_claims": False,
        "recommendation": "Proceed with model-derived transmission decision audit; keep preliminary event-level materialization labels preliminary until manual confirmation.",
    }
    (OUT / "RUN03_GLOBAL_TRANSMISSION_LAYER_V1_LOCK.json").write_text(json.dumps(lock, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(lock, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        err = {
            "status": "RUN03_GLOBAL_TRANSMISSION_LAYER_V1_FAILED",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "RUN03_GLOBAL_TRANSMISSION_LAYER_V1_ERROR.json").write_text(json.dumps(err, indent=2), encoding="utf-8")
        print(json.dumps(err, indent=2))
        raise

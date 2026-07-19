from __future__ import annotations

"""
Run 03 sparse logit architecture_sweep bracket.

Purpose
-------
One final controlled development bracket for structured logistic improvements after:
- fixed indices,
- structured ML,
- broader ML bracket,
- Prophet-like and real Prophet fuel tests,
- final duel pre-lock.

This script tests, separately and in combinations:
1. Elastic-net / L1 / L2 sparse logistic penalties.
2. Causal fold-safe interaction-lite feature engineering.
3. Fold-safe-ish stacked score features based only on the training window for each rolling block.

Important: development audit only. This is NOT an independent outer validation and NOT a final model lock.
"""

import hashlib
import itertools
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import run03_structured_ml as base
import run03_fullcalendar_score_policy_retest as fc

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run03_sparse_logit_architecture_sweep"

# Default is intentionally wide but not a bottomless blender.
# To include extra raw block candidates, top-6 pair interactions, class_weight='balanced', and C=1.0:
#   PowerShell: $env:RUN03_ARCHITECTURE_SWEEP_SCOPE='max'; python .\run03_sparse_logit_architecture_sweep.py
SCOPE = os.environ.get("RUN03_ARCHITECTURE_SWEEP_SCOPE", "wide").strip().lower()
if SCOPE not in {"wide", "max"}:
    raise ValueError("RUN03_ARCHITECTURE_SWEEP_SCOPE must be 'wide' or 'max'")

SNAPSHOTS = ("A", "B")
MIN_TRAIN_ROWS = fc.MIN_TRAIN_ROWS
MIN_TRAIN_POSITIVE = fc.MIN_TRAIN_POSITIVE
MIN_TRAIN_NEGATIVE = fc.MIN_TRAIN_NEGATIVE
PRIMARY_CAPS = (0.25, 0.35, 0.40, 0.45)
# Reuse full-calendar caps, but add 0.40 because the final-duel question sits between 0.35 and 0.45.
POLICY_CAPS = tuple(sorted(set(fc.POLICY_CAPS + (0.40,))))
THRESHOLD_GRID = tuple(np.round(np.arange(0.00, 1.001, 0.025), 3))

# Two raw universes are the actual logit leaders. Block candidates enter through fixed stacks.
BASE_SPECS_WIDE = [
    ("variable_directional_v1", "variable_change_mean"),
    ("variable_directional_v1", "market_banking_change_mean"),
]
BASE_SPECS_MAX = BASE_SPECS_WIDE + [
    ("block_directional_v1", "block_level_change_mean"),
    ("block_directional_v1", "block_change_temporal_r3"),
    ("block_directional_v1", "block_change_temporal_r12"),
]
BASE_SPECS = BASE_SPECS_MAX if SCOPE == "max" else BASE_SPECS_WIDE

INTERACTION_MODES_WIDE = ("none", "band_products", "top_pairs_k4", "band_plus_top_pairs_k4")
INTERACTION_MODES_MAX = INTERACTION_MODES_WIDE + ("top_pairs_k6", "band_plus_top_pairs_k6")
INTERACTION_MODES = INTERACTION_MODES_MAX if SCOPE == "max" else INTERACTION_MODES_WIDE

STACK_MODES = ("none", "fixed_scores", "fixed_plus_logit_scores")

# Regularization grid. C=1 and class_weight='balanced' are max-only to avoid an unnecessarily broad default search by default.
PENALTY_SPECS_WIDE = [
    {"penalty": "l1", "C": 0.03, "l1_ratio": None, "class_weight": None},
    {"penalty": "l1", "C": 0.10, "l1_ratio": None, "class_weight": None},
    {"penalty": "l1", "C": 0.30, "l1_ratio": None, "class_weight": None},
    {"penalty": "l2", "C": 0.10, "l1_ratio": None, "class_weight": None},
    {"penalty": "l2", "C": 0.30, "l1_ratio": None, "class_weight": None},
]
for ratio in (0.20, 0.50, 0.80):
    for c_value in (0.03, 0.10, 0.30):
        PENALTY_SPECS_WIDE.append({"penalty": "elasticnet", "C": c_value, "l1_ratio": ratio, "class_weight": None})

PENALTY_SPECS_MAX = list(PENALTY_SPECS_WIDE)
for penalty in ("l1", "l2"):
    for c_value in (0.03, 0.10, 0.30, 1.00):
        PENALTY_SPECS_MAX.append({"penalty": penalty, "C": c_value, "l1_ratio": None, "class_weight": "balanced"})
for ratio in (0.20, 0.50, 0.80):
    for c_value in (0.03, 0.10, 0.30, 1.00):
        PENALTY_SPECS_MAX.append({"penalty": "elasticnet", "C": c_value, "l1_ratio": ratio, "class_weight": "balanced"})
        PENALTY_SPECS_MAX.append({"penalty": "elasticnet", "C": c_value, "l1_ratio": ratio, "class_weight": None})

# De-duplicate grid dicts.
def _dedup_dicts(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        key = json.dumps(row, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out

PENALTY_SPECS = _dedup_dicts(PENALTY_SPECS_MAX if SCOPE == "max" else PENALTY_SPECS_WIDE)

FIXED_STACK_SPECS = [
    ("variable_directional_v1", "variable_change_mean"),
    ("variable_directional_v1", "market_banking_change_mean"),
    ("block_directional_v1", "block_change_temporal_r3"),
    ("block_directional_v1", "block_change_temporal_r12"),
    ("block_directional_v1", "block_level_change_mean"),
]

LOGIT_STACK_SPECS = [
    ("variable_directional_v1", "variable_change_mean"),
    ("variable_directional_v1", "market_banking_change_mean"),
]
if SCOPE == "max":
    LOGIT_STACK_SPECS += [
        ("block_directional_v1", "block_level_change_mean"),
        ("block_directional_v1", "block_change_temporal_r3"),
    ]


@dataclass(frozen=True)
class ArchitectureSweepCandidate:
    candidate_id: str
    snapshot: str
    raw_profile: str
    raw_feature_set: str
    include_raw: bool
    interaction_mode: str
    stack_mode: str
    penalty: str
    C: float
    l1_ratio: float | None
    class_weight: str | None

    @property
    def family(self) -> str:
        return "sparse_logit_architecture_sweep"

    @property
    def params(self) -> dict[str, Any]:
        return {
            "include_raw": self.include_raw,
            "interaction_mode": self.interaction_mode,
            "stack_mode": self.stack_mode,
            "penalty": self.penalty,
            "C": self.C,
            "l1_ratio": self.l1_ratio,
            "class_weight": self.class_weight,
            "scope": SCOPE,
        }

    @property
    def score_name(self) -> str:
        parts = ["ablogit", self.raw_feature_set]
        if self.include_raw:
            parts.append("raw")
        if self.interaction_mode != "none":
            parts.append(self.interaction_mode)
        if self.stack_mode != "none":
            parts.append(self.stack_mode)
        parts.append(self.penalty)
        parts.append(f"C{self.C:g}")
        if self.l1_ratio is not None:
            parts.append(f"r{self.l1_ratio:g}")
        if self.class_weight:
            parts.append("balanced")
        return "_".join(parts)


def stable_id(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_auc(y: np.ndarray, score: np.ndarray, metric: str) -> float:
    try:
        if len(np.unique(y)) < 2:
            return float("nan")
        if metric == "pr":
            return float(average_precision_score(y, score))
        if metric == "roc":
            return float(roc_auc_score(y, score))
    except Exception:
        return float("nan")
    raise ValueError(metric)


def make_candidates() -> list[ArchitectureSweepCandidate]:
    rows: list[ArchitectureSweepCandidate] = []
    for snapshot in SNAPSHOTS:
        for raw_profile, raw_feature_set in BASE_SPECS:
            for include_raw in (False, True):
                for interaction_mode in INTERACTION_MODES:
                    for stack_mode in STACK_MODES:
                        if not include_raw and interaction_mode == "none" and stack_mode == "none":
                            continue
                        # Pure interaction with no raw signal is a stress test, but pure top-pairs without raw is very sparse.
                        for penalty_spec in PENALTY_SPECS:
                            payload = {
                                "run": "run03_sparse_logit_architecture_sweep",
                                "snapshot": snapshot,
                                "raw_profile": raw_profile,
                                "raw_feature_set": raw_feature_set,
                                "include_raw": include_raw,
                                "interaction_mode": interaction_mode,
                                "stack_mode": stack_mode,
                                **penalty_spec,
                            }
                            rows.append(ArchitectureSweepCandidate(
                                candidate_id=stable_id(payload),
                                snapshot=snapshot,
                                raw_profile=raw_profile,
                                raw_feature_set=raw_feature_set,
                                include_raw=include_raw,
                                interaction_mode=interaction_mode,
                                stack_mode=stack_mode,
                                penalty=str(penalty_spec["penalty"]),
                                C=float(penalty_spec["C"]),
                                l1_ratio=None if penalty_spec.get("l1_ratio") is None else float(penalty_spec["l1_ratio"]),
                                class_weight=penalty_spec.get("class_weight"),
                            ))
    # de-duplicate by ID just in case max grid overlaps wide rows.
    uniq: dict[str, ArchitectureSweepCandidate] = {}
    for cand in rows:
        uniq[cand.candidate_id] = cand
    return list(uniq.values())


def load_feature_pool(snapshot: str) -> dict[str, pd.DataFrame]:
    return {
        "variable_directional_v1": base.load_features(snapshot, "variable_directional_v1"),
        "block_directional_v1": base.load_features(snapshot, "block_directional_v1"),
    }


def align_calendar(pool: dict[str, pd.DataFrame]) -> pd.DataFrame:
    # Use the widest available feature index. Both profiles should share the same monthly calendar.
    idx = sorted(set().union(*[set(frame.index) for frame in pool.values()]))
    template = pd.DataFrame(index=pd.DatetimeIndex(idx))
    calendar = fc.normalize_calendar(template)
    return calendar


def select_feature_columns(frame: pd.DataFrame, feature_set: str) -> list[str]:
    return base.select_columns(frame.columns, feature_set)


def median_fill_pair(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    med = train.median(axis=0, skipna=True)
    return train.fillna(med).fillna(0.0), val.fillna(med).fillna(0.0)


def variable_band(col: str) -> str | None:
    # Generic bands keep the rule fold-stable without relying on a hidden variable dictionary.
    if not col.startswith("v") or len(col) < 3:
        return None
    try:
        num = int(col[1:3])
    except Exception:
        return None
    if 1 <= num <= 4:
        return "v01_v04"
    if 5 <= num <= 8:
        return "v05_v08"
    if 9 <= num <= 12:
        return "v09_v12"
    if 13 <= num <= 18:
        return "v13_v18"
    return "v19_plus"


def column_group(col: str) -> str | None:
    for prefix in ("market", "banking", "macro"):
        if col.startswith(prefix + "_"):
            return prefix
    return variable_band(col)


def make_band_products(train_raw: pd.DataFrame, val_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_f, val_f = median_fill_pair(train_raw, val_raw)
    groups: dict[str, list[str]] = {}
    for col in train_f.columns:
        group = column_group(col)
        if group is None:
            continue
        groups.setdefault(group, []).append(col)
    train_out = pd.DataFrame(index=train_f.index)
    val_out = pd.DataFrame(index=val_f.index)
    means_train: dict[str, pd.Series] = {}
    means_val: dict[str, pd.Series] = {}
    for group, cols in sorted(groups.items()):
        means_train[group] = train_f[cols].mean(axis=1)
        means_val[group] = val_f[cols].mean(axis=1)
        train_out[f"grp_{group}_mean"] = means_train[group]
        val_out[f"grp_{group}_mean"] = means_val[group]
    for g1, g2 in itertools.combinations(sorted(means_train), 2):
        name = f"int_{g1}_x_{g2}"
        train_out[name] = means_train[g1] * means_train[g2]
        val_out[name] = means_val[g1] * means_val[g2]
    audit = {"band_groups": sorted(groups), "band_product_features": int(train_out.shape[1])}
    return train_out, val_out, audit


def univariate_rank_scores(train_f: pd.DataFrame, y_train: np.ndarray) -> list[tuple[str, float]]:
    y = np.asarray(y_train, dtype=int)
    prevalence = float(np.mean(y)) if len(y) else 0.0
    rows: list[tuple[str, float]] = []
    for col in train_f.columns:
        x = train_f[col].to_numpy(dtype=float)
        if np.nanstd(x) < 1e-12:
            rows.append((col, 0.0))
            continue
        try:
            ap_lift = max(float(average_precision_score(y, x)) - prevalence, 0.0)
        except Exception:
            ap_lift = 0.0
        pos_mean = float(np.nanmean(x[y == 1])) if np.any(y == 1) else 0.0
        neg_mean = float(np.nanmean(x[y == 0])) if np.any(y == 0) else 0.0
        gap = max(pos_mean - neg_mean, 0.0)
        rows.append((col, ap_lift + 0.25 * gap))
    return sorted(rows, key=lambda item: item[1], reverse=True)


def make_top_pair_products(train_raw: pd.DataFrame, val_raw: pd.DataFrame, y_train: np.ndarray, k: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_f, val_f = median_fill_pair(train_raw, val_raw)
    ranked = univariate_rank_scores(train_f, y_train)
    top_cols = [name for name, score in ranked[:k] if score > 0]
    # If all training-univariate scores are zero, still take the first k columns to keep the candidate evaluable.
    if len(top_cols) < 2:
        top_cols = [name for name, _ in ranked[:min(k, len(ranked))]]
    train_out = pd.DataFrame(index=train_f.index)
    val_out = pd.DataFrame(index=val_f.index)
    for c1, c2 in itertools.combinations(top_cols, 2):
        name = f"int_top_{c1}_x_{c2}"
        train_out[name] = train_f[c1] * train_f[c2]
        val_out[name] = val_f[c1] * val_f[c2]
    audit = {"top_pair_k": int(k), "top_pair_selected_json": json.dumps(top_cols), "top_pair_features": int(train_out.shape[1])}
    return train_out, val_out, audit


def fixed_score_from_spec(pool: dict[str, pd.DataFrame], profile: str, feature_set: str, train_index: pd.Index, val_index: pd.Index) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    frame = pool[profile]
    cols = select_feature_columns(frame, feature_set)
    train = frame.reindex(train_index)[cols].copy()
    val = frame.reindex(val_index)[cols].copy()
    train_f, val_f = median_fill_pair(train, val)
    train_raw = train_f.mean(axis=1).to_numpy(dtype=float)
    val_raw = val_f.mean(axis=1).to_numpy(dtype=float)
    train_risk = base.empirical_cdf(train_raw, train_raw)
    val_risk = base.empirical_cdf(train_raw, val_raw)
    return pd.Series(train_risk, index=train_index), pd.Series(val_risk, index=val_index), {"cols": len(cols)}


def fit_aux_logit_score(pool: dict[str, pd.DataFrame], profile: str, feature_set: str, train_index: pd.Index, val_index: pd.Index, y_train: np.ndarray) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    frame = pool[profile]
    cols = select_feature_columns(frame, feature_set)
    train = frame.reindex(train_index)[cols].copy()
    val = frame.reindex(val_index)[cols].copy()
    # Auxiliary score intentionally fixed to the incumbent sparse setting. It is a score feature, not a model search axis.
    model = LogisticRegression(penalty="l1", C=0.10, solver="liblinear", class_weight=None, max_iter=5000, random_state=42)
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        pipe.fit(train, y_train)
    train_raw = pipe.predict_proba(train)[:, 1]
    val_raw = pipe.predict_proba(val)[:, 1]
    train_risk = base.empirical_cdf(train_raw, train_raw)
    val_risk = base.empirical_cdf(train_raw, val_raw)
    coefs = np.asarray(pipe.named_steps["model"].coef_).ravel()
    return pd.Series(train_risk, index=train_index), pd.Series(val_risk, index=val_index), {"cols": len(cols), "nonzero": int((np.abs(coefs) > 1e-10).sum())}


def build_design_matrices(
    candidate: ArchitectureSweepCandidate,
    pool: dict[str, pd.DataFrame],
    train_index: pd.Index,
    val_index: pd.Index,
    y_train: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw_frame = pool[candidate.raw_profile]
    raw_cols = select_feature_columns(raw_frame, candidate.raw_feature_set)
    train_raw = raw_frame.reindex(train_index)[raw_cols].copy()
    val_raw = raw_frame.reindex(val_index)[raw_cols].copy()

    pieces_train: list[pd.DataFrame] = []
    pieces_val: list[pd.DataFrame] = []
    audit: dict[str, Any] = {
        "raw_selected_cols": int(len(raw_cols)),
        "include_raw": bool(candidate.include_raw),
        "interaction_mode": candidate.interaction_mode,
        "stack_mode": candidate.stack_mode,
    }

    if candidate.include_raw:
        pieces_train.append(train_raw.add_prefix("raw__"))
        pieces_val.append(val_raw.add_prefix("raw__"))

    if candidate.interaction_mode != "none":
        if candidate.interaction_mode in {"band_products", "band_plus_top_pairs_k4", "band_plus_top_pairs_k6"}:
            tr, va, au = make_band_products(train_raw, val_raw)
            pieces_train.append(tr.add_prefix("band__"))
            pieces_val.append(va.add_prefix("band__"))
            audit.update({f"band_{k}": v for k, v in au.items()})
        if candidate.interaction_mode in {"top_pairs_k4", "band_plus_top_pairs_k4"}:
            tr, va, au = make_top_pair_products(train_raw, val_raw, y_train, 4)
            pieces_train.append(tr.add_prefix("top4__"))
            pieces_val.append(va.add_prefix("top4__"))
            audit.update({f"top4_{k}": v for k, v in au.items()})
        if candidate.interaction_mode in {"top_pairs_k6", "band_plus_top_pairs_k6"}:
            tr, va, au = make_top_pair_products(train_raw, val_raw, y_train, 6)
            pieces_train.append(tr.add_prefix("top6__"))
            pieces_val.append(va.add_prefix("top6__"))
            audit.update({f"top6_{k}": v for k, v in au.items()})

    if candidate.stack_mode in {"fixed_scores", "fixed_plus_logit_scores"}:
        stack_train = pd.DataFrame(index=train_index)
        stack_val = pd.DataFrame(index=val_index)
        stack_audit: dict[str, Any] = {}
        for profile, feature_set in FIXED_STACK_SPECS:
            name = f"fixedscore__{profile}__{feature_set}"
            tr, va, au = fixed_score_from_spec(pool, profile, feature_set, train_index, val_index)
            stack_train[name] = tr
            stack_val[name] = va
            stack_audit[name] = au
        if candidate.stack_mode == "fixed_plus_logit_scores":
            for profile, feature_set in LOGIT_STACK_SPECS:
                name = f"logitscore__{profile}__{feature_set}"
                tr, va, au = fit_aux_logit_score(pool, profile, feature_set, train_index, val_index, y_train)
                stack_train[name] = tr
                stack_val[name] = va
                stack_audit[name] = au
        pieces_train.append(stack_train)
        pieces_val.append(stack_val)
        audit["stack_features"] = int(stack_train.shape[1])
        audit["stack_audit_json"] = json.dumps(stack_audit, sort_keys=True)

    if not pieces_train:
        raise RuntimeError("Design matrix would be empty")

    X_train = pd.concat(pieces_train, axis=1)
    X_val = pd.concat(pieces_val, axis=1)
    # Remove columns with no training information, after all engineering.
    available = X_train.columns[X_train.notna().any(axis=0)].tolist()
    X_train = X_train[available]
    X_val = X_val[available]
    if X_train.shape[1] == 0:
        raise RuntimeError("No available engineered features")
    audit["engineered_features"] = int(X_train.shape[1])
    audit["engineered_feature_names_json"] = json.dumps(list(map(str, X_train.columns[:80])))
    return X_train, X_val, audit


def fit_sparse_logit(candidate: ArchitectureSweepCandidate, X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    solver = "saga" if candidate.penalty in {"elasticnet", "l1", "l2"} else "lbfgs"
    kwargs: dict[str, Any] = {
        "penalty": candidate.penalty,
        "C": float(candidate.C),
        "solver": solver,
        "class_weight": candidate.class_weight,
        "max_iter": 15000,
        "random_state": 42,
        "n_jobs": 1,
    }
    if candidate.penalty == "elasticnet":
        kwargs["l1_ratio"] = float(candidate.l1_ratio if candidate.l1_ratio is not None else 0.5)
    elif candidate.penalty == "l2":
        kwargs["l1_ratio"] = None
    elif candidate.penalty == "l1":
        kwargs["l1_ratio"] = None
    model = LogisticRegression(**kwargs)
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        pipe.fit(X_train, y_train)
    train_raw = pipe.predict_proba(X_train)[:, 1]
    val_raw = pipe.predict_proba(X_val)[:, 1]
    risk = base.empirical_cdf(train_raw, val_raw)
    coefs = np.asarray(pipe.named_steps["model"].coef_).ravel()
    weights = {col: float(value) for col, value in zip(X_train.columns, coefs)}
    top = dict(sorted(weights.items(), key=lambda item: abs(item[1]), reverse=True)[:12])
    return val_raw, risk, {
        "nonzero_coefficients": int((np.abs(coefs) > 1e-10).sum()),
        "coef_l1_norm": float(np.sum(np.abs(coefs))),
        "coef_l2_norm": float(np.sqrt(np.sum(coefs ** 2))),
        "top_weights_json": json.dumps(top, sort_keys=True),
    }


def build_fullcalendar_oof(candidate: ArchitectureSweepCandidate) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pool = load_feature_pool(candidate.snapshot)
    # Calendar can be built from one profile; all feature matrices are monthly.
    calendar = fc.normalize_calendar(pool["variable_directional_v1"])
    blocks = fc.make_rolling_blocks(pool["variable_directional_v1"], calendar)
    usable = blocks[blocks["status"].eq("usable")].copy()
    outputs: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []

    for row in usable.itertuples(index=False):
        train_start = pd.Timestamp(row.training_start)
        train_end = pd.Timestamp(row.training_end)
        val_start = pd.Timestamp(row.validation_start)
        val_end = pd.Timestamp(row.validation_end)
        idx = pool["variable_directional_v1"].index
        elig = calendar.reindex(idx)["eligible"].eq(1).to_numpy()
        train_mask = (idx >= train_start) & (idx <= train_end) & elig
        val_mask = (idx >= val_start) & (idx <= val_end) & elig
        train_index = idx[train_mask]
        val_index = idx[val_mask]
        if len(train_index) < MIN_TRAIN_ROWS or len(val_index) == 0:
            continue
        y_train = calendar.reindex(train_index)["y"].astype(int).to_numpy()
        y_val = calendar.reindex(val_index)["y"].astype(int).to_numpy()
        if int(y_train.sum()) < MIN_TRAIN_POSITIVE or int((y_train == 0).sum()) < MIN_TRAIN_NEGATIVE:
            continue
        X_train, X_val, design_audit = build_design_matrices(candidate, pool, train_index, val_index, y_train)
        raw, risk, model_audit = fit_sparse_logit(candidate, X_train, y_train, X_val)
        if not np.isfinite(risk).all():
            raise RuntimeError(f"{candidate.candidate_id}/{row.block_id} produced non-finite risk")
        cal_val = calendar.reindex(val_index)
        outputs.append(pd.DataFrame({
            "date": val_index,
            "snapshot": candidate.snapshot,
            "candidate_id": candidate.candidate_id,
            "family": candidate.family,
            "profile": candidate.raw_profile,
            "feature_set": candidate.raw_feature_set,
            "score_name": candidate.score_name,
            "params_json": json.dumps(candidate.params, sort_keys=True),
            "include_raw": candidate.include_raw,
            "interaction_mode": candidate.interaction_mode,
            "stack_mode": candidate.stack_mode,
            "penalty": candidate.penalty,
            "C": candidate.C,
            "l1_ratio": candidate.l1_ratio,
            "class_weight": candidate.class_weight,
            "selected_features": int(X_train.shape[1]),
            "block_id": row.block_id,
            "event_origin": cal_val["event_origin"].astype(str).to_numpy(),
            "state": cal_val["state"].astype(str).to_numpy() if "state" in cal_val.columns else "",
            "y": y_val.astype(int),
            "raw_score": raw,
            "risk_score": risk,
        }))
        audits.append({
            "candidate_id": candidate.candidate_id,
            "snapshot": candidate.snapshot,
            "family": candidate.family,
            "profile": candidate.raw_profile,
            "feature_set": candidate.raw_feature_set,
            "score_name": candidate.score_name,
            "params_json": json.dumps(candidate.params, sort_keys=True),
            "block_id": row.block_id,
            "training_start": row.training_start,
            "training_end": row.training_end,
            "validation_start": row.validation_start,
            "validation_end": row.validation_end,
            "training_rows": int(len(train_index)),
            "training_positive": int(y_train.sum()),
            "training_negative": int((y_train == 0).sum()),
            "validation_rows": int(len(val_index)),
            "validation_positive": int(y_val.sum()),
            "validation_negative": int((y_val == 0).sum()),
            **design_audit,
            **model_audit,
        })

    if not outputs:
        raise RuntimeError("No rolling OOF outputs were produced")
    oof = pd.concat(outputs, ignore_index=True).sort_values(["date", "block_id"]).reset_index(drop=True)
    if oof.duplicated(["date"]).any():
        dup = oof.loc[oof.duplicated(["date"], keep=False), "date"].astype(str).head().tolist()
        raise RuntimeError(f"Rolling OOF dates overlap: {dup}")
    y = oof["y"].astype(int).to_numpy()
    score = oof["risk_score"].to_numpy(dtype=float)
    score_metrics = {
        "candidate_id": candidate.candidate_id,
        "snapshot": candidate.snapshot,
        "family": candidate.family,
        "profile": candidate.raw_profile,
        "feature_set": candidate.raw_feature_set,
        "score_name": candidate.score_name,
        "params_json": json.dumps(candidate.params, sort_keys=True),
        "include_raw": bool(candidate.include_raw),
        "interaction_mode": candidate.interaction_mode,
        "stack_mode": candidate.stack_mode,
        "penalty": candidate.penalty,
        "C": float(candidate.C),
        "l1_ratio": candidate.l1_ratio,
        "class_weight": candidate.class_weight,
        "selected_features_median": float(oof["selected_features"].median()),
        "oof_rows": int(len(oof)),
        "oof_positive": int(y.sum()),
        "oof_negative": int((y == 0).sum()),
        "prevalence": float(np.mean(y)),
        "always_positive_f1": float(2 * np.mean(y) / (1 + np.mean(y))) if np.mean(y) > 0 else 0.0,
        "pr_auc": safe_auc(y, score, "pr"),
        "roc_auc": safe_auc(y, score, "roc"),
        "risk_mean": float(np.mean(score)),
        "risk_std": float(np.std(score)),
        "blocks_used": int(oof["block_id"].nunique()),
        "nonzero_coefficients_median": float(pd.DataFrame(audits)["nonzero_coefficients"].median()) if audits else float("nan"),
    }
    return oof, pd.DataFrame(audits), blocks, score_metrics


def optimize_policies_architecture_sweep(oof: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    # Same logic as fc.optimize_policies, but with 0.40 primary cap included.
    frame = fc.smooth_risk(oof)
    criteria = ("ews_event_first_under_cap", "balanced_month_event_under_cap", "precision_event_under_cap")
    rows: list[dict[str, Any]] = []
    exports: dict[str, pd.DataFrame] = {}
    for cap in POLICY_CAPS:
        best: dict[str, tuple[dict[str, Any], pd.DataFrame] | None] = {c: None for c in criteria}
        for threshold in THRESHOLD_GRID:
            for variant_func in (fc.apply_single_threshold, fc.apply_persistent_threshold):
                scored = variant_func(frame, float(threshold))
                if float(scored["signal"].mean()) > cap + 1e-12:
                    continue
                template = fc.policy_metrics(scored, cap, float(threshold), "")
                for criterion in criteria:
                    m = dict(template)
                    m["criterion"] = criterion
                    current = best[criterion]
                    if current is None or fc.rank_key(m, criterion) > fc.rank_key(current[0], criterion):
                        best[criterion] = (m, scored.copy())
        for criterion, value in best.items():
            if value is None:
                rows.append({"criterion": criterion, "policy_cap": float(cap), "status": "NO_POLICY_SATISFIES_CAP"})
            else:
                m, scored = value
                m["status"] = "PASS"
                rows.append(m)
                if cap in PRIMARY_CAPS and criterion == "ews_event_first_under_cap":
                    exports[f"{criterion}_cap_{cap:g}"] = scored
    return pd.DataFrame(rows), exports


def compact_params(params_json: str) -> str:
    try:
        p = json.loads(params_json)
        return json.dumps({
            "raw": p.get("include_raw"),
            "int": p.get("interaction_mode"),
            "stack": p.get("stack_mode"),
            "pen": p.get("penalty"),
            "C": p.get("C"),
            "r": p.get("l1_ratio"),
            "cw": p.get("class_weight"),
        }, sort_keys=True)
    except Exception:
        return str(params_json)


def md_table(frame: pd.DataFrame, index: bool = False) -> str:
    if frame is None or len(frame) == 0:
        return "No rows."
    try:
        return frame.to_markdown(index=index)
    except Exception:
        return frame.to_string(index=index)


def add_policy_identity(policy: pd.DataFrame, candidate: ArchitectureSweepCandidate) -> pd.DataFrame:
    p = policy.copy()
    for key, value in {
        "candidate_id": candidate.candidate_id,
        "snapshot": candidate.snapshot,
        "family": candidate.family,
        "profile": candidate.raw_profile,
        "feature_set": candidate.raw_feature_set,
        "score_name": candidate.score_name,
        "params_json": json.dumps(candidate.params, sort_keys=True),
        "include_raw": candidate.include_raw,
        "interaction_mode": candidate.interaction_mode,
        "stack_mode": candidate.stack_mode,
        "penalty": candidate.penalty,
        "C": candidate.C,
        "l1_ratio": candidate.l1_ratio,
        "class_weight": candidate.class_weight,
    }.items():
        p[key] = value
    return p


def event_detail_rows(policy_table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    p = policy_table[(policy_table["status"].eq("PASS")) & (policy_table["policy_cap"].isin(PRIMARY_CAPS)) & (policy_table["criterion"].eq("ews_event_first_under_cap"))].copy()
    for row in p.itertuples(index=False):
        details = json.loads(getattr(row, "event_details_json", "[]") or "[]")
        for d in details:
            rows.append({
                "snapshot": row.snapshot,
                "candidate_id": row.candidate_id,
                "feature_set": row.feature_set,
                "score_name": row.score_name,
                "policy_cap": row.policy_cap,
                "policy_variant": row.policy_variant,
                "threshold": row.threshold,
                "event_id": d.get("event_id"),
                "positive_months": d.get("positive_months"),
                "signal_months": d.get("signal_months"),
                "covered_3plus": d.get("covered_3plus"),
                "first_signal": d.get("first_signal"),
                "lead_months": d.get("lead_months"),
            })
    return pd.DataFrame(rows)


def merge_baseline_references(score_table: pd.DataFrame, policy_table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    score = score_table.copy()
    # Reference incumbent is the known current leader: raw variable_change_mean L1 C=0.1 no interactions/no stack.
    ref_mask = (
        score["feature_set"].eq("variable_change_mean")
        & score["include_raw"].eq(True)
        & score["interaction_mode"].eq("none")
        & score["stack_mode"].eq("none")
        & score["penalty"].eq("l1")
        & np.isclose(score["C"].astype(float), 0.10)
        & score["class_weight"].isna()
    )
    refs = score[ref_mask].groupby("snapshot").agg(ref_pr_auc=("pr_auc", "max"), ref_roc_auc=("roc_auc", "max")).reset_index()
    score = score.merge(refs, on="snapshot", how="left")
    score["delta_pr_auc_vs_incumbent"] = score["pr_auc"] - score["ref_pr_auc"]
    score["delta_roc_auc_vs_incumbent"] = score["roc_auc"] - score["ref_roc_auc"]

    pol = policy_table.copy()
    if len(pol):
        ref_pol = pol[
            pol["status"].eq("PASS")
            & pol["criterion"].eq("ews_event_first_under_cap")
            & pol["feature_set"].eq("variable_change_mean")
            & pol["include_raw"].eq(True)
            & pol["interaction_mode"].eq("none")
            & pol["stack_mode"].eq("none")
            & pol["penalty"].eq("l1")
            & np.isclose(pol["C"].astype(float), 0.10)
            & pol["class_weight"].isna()
        ].copy()
        ref_pol = ref_pol.groupby(["snapshot", "policy_cap"]).agg(
            ref_event_recall=("event_recall", "max"),
            ref_balanced_accuracy=("balanced_accuracy", "max"),
            ref_mcc=("mcc", "max"),
            ref_f1=("f1", "max"),
        ).reset_index()
        pol = pol.merge(ref_pol, on=["snapshot", "policy_cap"], how="left")
        for metric in ("event_recall", "balanced_accuracy", "mcc", "f1"):
            pol[f"delta_{metric}_vs_incumbent"] = pol[metric] - pol[f"ref_{metric}"]
    return score, pol


def write_report(score_table: pd.DataFrame, policy_table: pd.DataFrame, audit_table: pd.DataFrame, block_table: pd.DataFrame, errors: pd.DataFrame) -> None:
    lines: list[str] = []
    lines.append("# Run 03 sparse logit architecture_sweep bracket")
    lines.append("")
    lines.append("Purpose: final controlled structured-logit enhancement bracket. This tests elastic-net penalties, interaction-lite features, stacked score features, and their combinations.")
    lines.append("")
    lines.append("Important status: development audit only. `final_model_lock = false`.")
    lines.append("")
    lines.append("## Design")
    lines.append("")
    lines.append(f"- Scope: `{SCOPE}`.")
    lines.append(f"- Base raw specs: {', '.join([p + '/' + fs for p, fs in BASE_SPECS])}.")
    lines.append(f"- Interaction modes: {', '.join(INTERACTION_MODES)}.")
    lines.append(f"- Stack modes: {', '.join(STACK_MODES)}.")
    lines.append(f"- Penalty specs: {len(PENALTY_SPECS)} combinations of L1/L2/elastic-net/C/l1_ratio/class_weight.")
    lines.append(f"- Rolling annual validation blocks, {fc.EMBARGO_MONTHS}-month embargo; training starts {fc.TRAIN_START.date()}.")
    lines.append(f"- Policy caps: {', '.join(map(str, POLICY_CAPS))}; primary caps: {', '.join(map(str, PRIMARY_CAPS))}.")
    lines.append("- Interaction selection and stack components are fitted/selected inside each rolling training window only.")
    lines.append("- Auxiliary stacked logit scores use in-sample training scores for the meta-logit, but validation scores remain out-of-sample relative to each rolling block. Treat stack winners conservatively.")
    lines.append("")
    lines.append("## Accounting")
    lines.append("")
    lines.append(f"- Score candidates PASS: {len(score_table)}")
    lines.append(f"- Candidate errors: {len(errors)}")
    lines.append(f"- Policy rows: {len(policy_table)}")
    lines.append(f"- Audit rows: {len(audit_table)}")
    if len(score_table):
        lines.append(f"- Candidate snapshots: {', '.join(sorted(score_table['snapshot'].unique()))}")
        lines.append(f"- Median OOF rows: {score_table['oof_rows'].median():.0f}")
        lines.append(f"- Median prevalence: {score_table['prevalence'].median():.3f}")
    lines.append("")

    if len(block_table):
        lines.append("## Rolling denominator summary")
        lines.append("")
        b = block_table.copy()
        summary = b.groupby("snapshot").agg(
            blocks_total=("block_id", "count"),
            blocks_usable=("status", lambda s: int((s == "usable").sum())),
            validation_rows=("validation_rows", "sum"),
            validation_positive=("validation_positive", "sum"),
            validation_negative=("validation_negative", "sum"),
        ).reset_index()
        summary["validation_prevalence"] = summary["validation_positive"] / summary["validation_rows"].replace(0, np.nan)
        lines.append(md_table(summary, index=False))
        lines.append("")

    if len(score_table):
        lines.append("## Score ranking")
        lines.append("")
        s = score_table.copy()
        s["params_short"] = s["params_json"].map(compact_params)
        s = s.sort_values(["snapshot", "pr_auc", "roc_auc"], ascending=[True, False, False])
        cols = ["snapshot", "feature_set", "score_name", "pr_auc", "roc_auc", "delta_pr_auc_vs_incumbent", "delta_roc_auc_vs_incumbent", "selected_features_median", "nonzero_coefficients_median", "params_short"]
        lines.append(md_table(s.groupby("snapshot", as_index=False).head(20)[cols], index=False))
        lines.append("")

        lines.append("## Best by enhancement family, score view")
        lines.append("")
        enh = s.copy()
        enh["enhancement_signature"] = enh.apply(lambda r: f"raw={r['include_raw']}|int={r['interaction_mode']}|stack={r['stack_mode']}", axis=1)
        best_enh = enh.sort_values(["snapshot", "enhancement_signature", "pr_auc", "roc_auc"], ascending=[True, True, False, False])
        best_enh = best_enh.groupby(["snapshot", "enhancement_signature"], as_index=False).head(1)
        cols = ["snapshot", "enhancement_signature", "feature_set", "score_name", "pr_auc", "roc_auc", "delta_pr_auc_vs_incumbent", "params_short"]
        lines.append(md_table(best_enh.sort_values(["snapshot", "pr_auc"], ascending=[True, False]).groupby("snapshot", as_index=False).head(25)[cols], index=False))
        lines.append("")

    if len(policy_table):
        p = policy_table[policy_table["status"].eq("PASS")].copy()
        p["params_short"] = p["params_json"].map(compact_params)
        primary = p[p["policy_cap"].isin(PRIMARY_CAPS)].copy()
        lines.append("## Best policies at primary caps")
        lines.append("")
        primary = primary.sort_values([
            "snapshot", "policy_cap", "criterion", "event_recall", "useful_lead_events", "balanced_accuracy", "mcc", "precision", "signal_rate"
        ], ascending=[True, True, True, False, False, False, False, False, True])
        best = primary.groupby(["snapshot", "policy_cap", "criterion"], as_index=False).head(12)
        cols = ["snapshot", "policy_cap", "criterion", "feature_set", "score_name", "policy_variant", "threshold", "f1", "precision", "recall", "specificity", "balanced_accuracy", "mcc", "signal_rate", "event_recall", "covered_events", "event_count", "useful_lead_events", "delta_event_recall_vs_incumbent", "delta_balanced_accuracy_vs_incumbent", "delta_mcc_vs_incumbent", "params_short"]
        lines.append(md_table(best[cols], index=False))
        lines.append("")

        lines.append("## Cross-snapshot stability, event-first criterion")
        lines.append("")
        ews = p[(p["criterion"].eq("ews_event_first_under_cap")) & (p["policy_cap"].isin(PRIMARY_CAPS))].copy()
        if len(ews):
            group_cols = ["policy_cap", "feature_set", "score_name", "params_json"]
            stable = ews.groupby(group_cols).agg(
                snapshots=("snapshot", "nunique"),
                min_event_recall=("event_recall", "min"),
                min_useful_lead_events=("useful_lead_events", "min"),
                mean_balanced_accuracy=("balanced_accuracy", "mean"),
                mean_mcc=("mcc", "mean"),
                mean_f1=("f1", "mean"),
                mean_precision=("precision", "mean"),
                mean_recall=("recall", "mean"),
                max_signal_rate=("signal_rate", "max"),
                mean_pr_auc=("pr_auc", "mean"),
                mean_roc_auc=("roc_auc", "mean"),
                mean_delta_mcc_vs_incumbent=("delta_mcc_vs_incumbent", "mean"),
                mean_delta_event_recall_vs_incumbent=("delta_event_recall_vs_incumbent", "mean"),
            ).reset_index()
            stable = stable[stable["snapshots"].eq(len(SNAPSHOTS))].copy()
            stable["params_short"] = stable["params_json"].map(compact_params)
            stable = stable.sort_values(["policy_cap", "min_event_recall", "min_useful_lead_events", "mean_balanced_accuracy", "mean_mcc", "mean_precision", "max_signal_rate"], ascending=[True, False, False, False, False, False, True])
            cols = ["policy_cap", "feature_set", "score_name", "snapshots", "min_event_recall", "min_useful_lead_events", "mean_balanced_accuracy", "mean_mcc", "mean_f1", "mean_precision", "mean_recall", "max_signal_rate", "mean_pr_auc", "mean_roc_auc", "mean_delta_mcc_vs_incumbent", "mean_delta_event_recall_vs_incumbent", "params_short"]
            lines.append(md_table(stable.groupby("policy_cap", as_index=False).head(20)[cols], index=False))
            lines.append("")

    if len(errors):
        lines.append("## Candidate errors")
        lines.append("")
        lines.append(md_table(errors.head(50), index=False))
        lines.append("")

    lines.append("## Interpretation guardrails")
    lines.append("")
    lines.append("- A candidate must beat or clearly complement the incumbent, not merely win one noisy configuration.")
    lines.append("- Stack winners require extra caution because auxiliary logit stack features use in-sample training scores for the meta-logit. Validation is still rolling out-of-sample, but the architecture is more flexible.")
    lines.append("- A defensible winner should be stable across A/B snapshots and should not improve only by increasing signal rate.")
    lines.append("- This bracket may justify a final duel update; it must not directly create a final model lock.")
    lines.append("")
    lines.append("## Files written")
    lines.append("")
    for name in [
        "architecture_sweep_score_ranking.csv",
        "architecture_sweep_policy_frontier.csv",
        "architecture_sweep_primary_leaderboard.csv",
        "architecture_sweep_cross_snapshot_stability.csv",
        "architecture_sweep_event_details.csv",
        "architecture_sweep_fold_audit.csv",
        "architecture_sweep_errors.csv",
        "RUN03_SPARSE_LOGIT_ARCHITECTURE_SWEEP_LOCK.json",
    ]:
        lines.append(f"- `{name}`")

    report_path = OUT / "RUN03_SPARSE_LOGIT_ARCHITECTURE_SWEEP_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = make_candidates()
    print(f"RUN03 sparse logit architecture_sweep scope={SCOPE}; candidates={len(candidates)}")
    score_rows: list[dict[str, Any]] = []
    policy_rows: list[pd.DataFrame] = []
    audits: list[pd.DataFrame] = []
    blocks_all: list[pd.DataFrame] = []
    errors: list[dict[str, Any]] = []
    best_oofs: list[tuple[float, str, pd.DataFrame]] = []

    for i, candidate in enumerate(candidates, start=1):
        try:
            oof, audit, blocks, score_metrics = build_fullcalendar_oof(candidate)
            policy, exports = optimize_policies_architecture_sweep(oof)
            policy = add_policy_identity(policy, candidate)
            score_rows.append(score_metrics)
            policy_rows.append(policy)
            audits.append(audit)
            b = blocks.copy()
            b["snapshot"] = candidate.snapshot
            b["candidate_id"] = candidate.candidate_id
            blocks_all.append(b)
            pr = float(score_metrics.get("pr_auc", float("nan")))
            best_oofs.append((pr if np.isfinite(pr) else -1.0, candidate.candidate_id, oof.copy()))
            print(f"PASS {i}/{len(candidates)} {candidate.snapshot} {candidate.raw_feature_set} raw={candidate.include_raw} int={candidate.interaction_mode} stack={candidate.stack_mode} {candidate.penalty} C={candidate.C:g} r={candidate.l1_ratio} cw={candidate.class_weight}: PR-AUC={score_metrics['pr_auc']:.3f} ROC-AUC={score_metrics['roc_auc']:.3f} rows={score_metrics['oof_rows']} nz_med={score_metrics['nonzero_coefficients_median']:.1f}")
        except Exception as exc:
            errors.append({
                "candidate_id": candidate.candidate_id,
                "snapshot": candidate.snapshot,
                "feature_set": candidate.raw_feature_set,
                "score_name": candidate.score_name,
                "params_json": json.dumps(candidate.params, sort_keys=True),
                "error": repr(exc),
            })
            print(f"FAIL {i}/{len(candidates)} {candidate.snapshot} {candidate.score_name}: {exc}")

    score_table = pd.DataFrame(score_rows)
    policy_table = pd.concat(policy_rows, ignore_index=True) if policy_rows else pd.DataFrame()
    audit_table = pd.concat(audits, ignore_index=True) if audits else pd.DataFrame()
    block_table = pd.concat(blocks_all, ignore_index=True) if blocks_all else pd.DataFrame()
    error_table = pd.DataFrame(errors)

    score_table, policy_table = merge_baseline_references(score_table, policy_table)

    score_table.to_csv(OUT / "architecture_sweep_score_ranking.csv", index=False)
    policy_table.to_csv(OUT / "architecture_sweep_policy_frontier.csv", index=False)
    audit_table.to_csv(OUT / "architecture_sweep_fold_audit.csv", index=False)
    block_table.to_csv(OUT / "architecture_sweep_rolling_block_audit.csv", index=False)
    error_table.to_csv(OUT / "architecture_sweep_errors.csv", index=False)

    if len(policy_table):
        primary = policy_table[(policy_table["status"].eq("PASS")) & (policy_table["policy_cap"].isin(PRIMARY_CAPS))].copy()
        primary = primary.sort_values(["snapshot", "policy_cap", "criterion", "event_recall", "useful_lead_events", "balanced_accuracy", "mcc", "precision", "signal_rate"], ascending=[True, True, True, False, False, False, False, False, True])
        primary.to_csv(OUT / "architecture_sweep_primary_leaderboard.csv", index=False)
        details = event_detail_rows(policy_table)
        details.to_csv(OUT / "architecture_sweep_event_details.csv", index=False)
        ews = policy_table[(policy_table["status"].eq("PASS")) & (policy_table["criterion"].eq("ews_event_first_under_cap")) & (policy_table["policy_cap"].isin(PRIMARY_CAPS))].copy()
        if len(ews):
            stable = ews.groupby(["policy_cap", "feature_set", "score_name", "params_json"]).agg(
                snapshots=("snapshot", "nunique"),
                min_event_recall=("event_recall", "min"),
                min_useful_lead_events=("useful_lead_events", "min"),
                mean_balanced_accuracy=("balanced_accuracy", "mean"),
                mean_mcc=("mcc", "mean"),
                mean_f1=("f1", "mean"),
                mean_precision=("precision", "mean"),
                mean_recall=("recall", "mean"),
                max_signal_rate=("signal_rate", "max"),
                mean_pr_auc=("pr_auc", "mean"),
                mean_roc_auc=("roc_auc", "mean"),
            ).reset_index()
            stable.to_csv(OUT / "architecture_sweep_cross_snapshot_stability.csv", index=False)

    # Export only top OOF files to keep the folder sane.
    for rank, (pr, cid, oof) in enumerate(sorted(best_oofs, reverse=True)[:30], start=1):
        oof.to_csv(OUT / f"oof_top{rank:02d}_{cid}.csv", index=False)

    write_report(score_table, policy_table, audit_table, block_table, error_table)
    report_path = OUT / "RUN03_SPARSE_LOGIT_ARCHITECTURE_SWEEP_REPORT.md"
    lock = {
        "status": "RUN03_SPARSE_LOGIT_ARCHITECTURE_SWEEP_COMPLETE",
        "scope": SCOPE,
        "final_model_lock": False,
        "candidate_count_planned": len(candidates),
        "score_candidates_pass": int(len(score_table)),
        "candidate_errors": int(len(error_table)),
        "policy_rows": int(len(policy_table)),
        "primary_caps": list(PRIMARY_CAPS),
        "all_caps": list(POLICY_CAPS),
        "out_dir": str(OUT.name),
        "report_sha256": sha256_file(report_path),
    }
    (OUT / "RUN03_SPARSE_LOGIT_ARCHITECTURE_SWEEP_LOCK.json").write_text(json.dumps(lock, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(lock, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Run the corrected Snapshot A/B benchmark and KLR substitution protocols.

Snapshot A uses the 108-column availability profile; Snapshot B uses the
120-column profile that additionally admits v18. The script covers XGBoost,
CatBoost, literature-inspired systems and the full-panel KLR replacement audit.
These are controlled post-hoc comparisons, not external validations.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from repo_paths import ARTIFACTS_DIR, DATA_DIR, REPO_ROOT, REPRODUCED_DIR

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover
    CatBoostClassifier = None


OUT = REPRODUCED_DIR / "07_snapshot_aware_benchmarks"
SRC_FEATURES = DATA_DIR / "features"
BUNDLE = REPO_ROOT
BENCH = ARTIFACTS_DIR / "benchmarks_simple"
RUNNER = REPO_ROOT / "scripts" / "01_binary_watch.py"
PROTOCOL = ARTIFACTS_DIR / "run04" / "RUN04_GLOBAL_FROZEN_OOF_PROTOCOL_LOCK_V1.json"
ORIGINAL_BENCH = REPO_ROOT / "scripts" / "06_simple_benchmarks.py"

SNAPSHOT_FEATURE_PANEL = {
    "SNAPSHOT_A": SRC_FEATURES / "variable_directional_v1_A.pkl",
    "SNAPSHOT_B": SRC_FEATURES / "variable_directional_v1_B.pkl",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_features(snapshot_id: str) -> pd.DataFrame:
    path = SNAPSHOT_FEATURE_PANEL[snapshot_id]
    frame = pd.read_pickle(path).replace([np.inf, -np.inf], np.nan).sort_index()
    frame.index = pd.to_datetime(frame.index).to_period("M").to_timestamp()
    return frame


def scenario_columns(protocol: dict, features: pd.DataFrame, scenario: str) -> list[str]:
    if scenario == "COMMON_10":
        cols = list(protocol["feature_contract"]["selected_columns"])
    elif scenario == "FULL_SNAPSHOT_AVAILABLE":
        cols = list(features.columns)
    else:
        raise ValueError(scenario)
    missing = [c for c in cols if c not in features.columns]
    if missing:
        raise RuntimeError(f"Missing columns for {scenario}: {missing}")
    return cols


def utility(y, signal, theta=.5) -> float:
    y = np.asarray(y, int)
    signal = np.asarray(signal, int)
    pos = max(1, int(y.sum()))
    neg = max(1, int((y == 0).sum()))
    fnr = int(((y == 1) & (signal == 0)).sum()) / pos
    fpr = int(((y == 0) & (signal == 1)).sum()) / neg
    return min(theta, 1 - theta) - (theta * fnr + (1 - theta) * fpr)


def nts(y, signal) -> float:
    y = np.asarray(y, int)
    signal = np.asarray(signal, int)
    good = int(((y == 1) & (signal == 1)).sum()) / max(1, int((y == 1).sum()))
    noise = int(((y == 0) & (signal == 1)).sum()) / max(1, int((y == 0).sum()))
    return noise / max(good, 1e-9)


def fit_klr(x: np.ndarray, y: np.ndarray, cols: list[str]) -> list[dict]:
    choices = []
    for j, col in enumerate(cols):
        options = []
        for q in [80, 85, 90, 95]:
            threshold = np.percentile(x[:, j], q)
            options.append((nts(y, x[:, j] >= threshold), q, threshold))
        n, q, threshold = min(options)
        choices.append({
            "feature": col,
            "quantile": int(q),
            "threshold": float(threshold),
            "nts": float(n),
            "weight": float(1 / max(n, .05)),
        })
    return choices


def klr_evidence(x: np.ndarray, choices: list[dict]) -> np.ndarray:
    return np.column_stack([
        (x[:, j] >= choice["threshold"]).astype(float) * choice["weight"]
        for j, choice in enumerate(choices)
    ])


def klr_score(train_evidence: np.ndarray, other_evidence: np.ndarray, exact) -> tuple[np.ndarray, np.ndarray]:
    train_score = train_evidence.sum(axis=1)
    other_score = other_evidence.sum(axis=1)
    risk = exact.empirical_cdf(train_score, other_score)
    return risk, (risk >= .675).astype(int)


def empirical_cdf(ref, val) -> np.ndarray:
    ref = np.sort(np.asarray(ref, float)[np.isfinite(ref)])
    if len(ref) < 2:
        return np.full(len(val), np.nan)
    return np.searchsorted(ref, np.asarray(val, float), side="right") / len(ref)


def rank_columns(train: pd.DataFrame, y: np.ndarray) -> list[str]:
    prevalence = float(np.mean(y))
    ranked = []
    for column in train.columns:
        x = train[column].to_numpy(float)
        if np.nanstd(x) < 1e-12:
            ranked.append((column, 0.0))
            continue
        ap = max(float(average_precision_score(y, x)) - prevalence, 0.0)
        gap = float(np.nanmean(x[y == 1]) - np.nanmean(x[y == 0]))
        ranked.append((column, ap + .25 * max(gap, 0.0)))
    ranked.sort(key=lambda item: item[1], reverse=True)
    top = [name for name, score in ranked[:4] if score > 0]
    return top if len(top) >= 2 else [name for name, _ in ranked[:4]]


def pair_design(train_raw: pd.DataFrame, score_raw: pd.DataFrame, y: np.ndarray):
    medians = train_raw.median().fillna(0)
    train = train_raw.fillna(medians).fillna(0)
    score = score_raw.fillna(medians).fillna(0)
    top = rank_columns(train, y)
    train_out = pd.DataFrame(index=train.index)
    score_out = pd.DataFrame(index=score.index)
    for i, left in enumerate(top):
        for right in top[i + 1:]:
            name = f"{left}__x__{right}"
            train_out[name] = train[left] * train[right]
            score_out[name] = score[left] * score[right]
    return train_out, score_out, {"top": top, "medians": medians.to_dict(), "columns": list(train_out.columns)}


def pca_errors(ref: pd.DataFrame, train_all: pd.DataFrame, score: pd.DataFrame):
    n_components = max(1, min(5, ref.shape[1], ref.shape[0] - 1))
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_components, random_state=42)),
    ])
    pipe.fit(ref)

    def err(frame: pd.DataFrame) -> np.ndarray:
        z = pipe.named_steps["scale"].transform(pipe.named_steps["imputer"].transform(frame))
        pca = pipe.named_steps["pca"]
        return np.mean((z - pca.inverse_transform(pca.transform(z))) ** 2, axis=1)

    return pipe, err(train_all), err(score)


def group_of(feature: str) -> str:
    if feature.startswith("market_"):
        return "market"
    if feature.startswith("banking_"):
        return "banking"
    if feature.startswith("macro_"):
        return "macro"
    match = re.match(r"v(\d{2})_", feature)
    if not match:
        return "unresolved"
    number = int(match.group(1))
    if 1 <= number <= 6:
        return "market"
    if 7 <= number <= 12:
        return "banking"
    if 13 <= number <= 18:
        return "macro"
    return "unresolved"


def signature(frame: pd.DataFrame, cols: list[str]) -> np.ndarray | None:
    if frame.empty:
        return None
    arr = frame[cols].to_numpy(float)
    parts = [
        np.median(arr, axis=0),
        np.quantile(arr, .25, axis=0),
        np.quantile(arr, .75, axis=0),
        np.quantile(arr, .75, axis=0) - np.quantile(arr, .25, axis=0),
        arr[-1] - np.median(arr, axis=0),
    ]
    return np.concatenate(parts)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denom) if denom > 0 else np.nan


def write_feature_panel_inventory(protocol: dict) -> None:
    rows = []
    frames = {}
    for sid, path in SNAPSHOT_FEATURE_PANEL.items():
        features = load_features(sid)
        frames[sid] = features
        rows.append({
            "snapshot": sid,
            "feature_panel_path": str(path),
            "sha256": sha(path),
            "rows": int(features.shape[0]),
            "columns": int(features.shape[1]),
            "v18_columns": int(sum(c.startswith("v18_") for c in features.columns)),
            "full_scenario_name": "FULL_SNAPSHOT_AVAILABLE",
        })
    common = list(protocol["feature_contract"]["selected_columns"])
    common_ok = all(c in frames["SNAPSHOT_A"].columns and c in frames["SNAPSHOT_B"].columns for c in common)
    common_equal = bool(frames["SNAPSHOT_A"][common].equals(frames["SNAPSHOT_B"][common])) if common_ok else False
    simple_unaffected = common_ok and common_equal
    if not common_ok or not common_equal or not simple_unaffected:
        raise RuntimeError("The common 10-column feature contract is inconsistent across snapshots")
    pd.DataFrame(rows).to_csv(OUT / "SNAPSHOT_AWARE_FEATURE_PANEL_AUDIT.csv", index=False)


def run_xgb_catboost(exact, benchmark, protocol, calendar, events):
    candidates = {
        "xgboost_fixed_i150_d4": {
            "class": "xgboost.XGBClassifier",
            "available": XGBClassifier is not None,
            "params": {
                "n_estimators": 150, "max_depth": 4, "learning_rate": 0.03,
                "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
                "reg_alpha": 0.0, "reg_lambda": 1.0, "objective": "binary:logistic",
                "eval_metric": "logloss", "random_state": 42, "n_jobs": 1,
            },
        },
        "catboost_fixed_i150_d4": {
            "class": "catboost.CatBoostClassifier",
            "available": CatBoostClassifier is not None,
            "params": {
                "iterations": 150, "depth": 4, "learning_rate": 0.03,
                "loss_function": "Logloss", "l2_leaf_reg": 3.0, "random_seed": 42,
                "verbose": False, "allow_writing_files": False, "thread_count": 1,
            },
        },
    }
    rows, event_rows, predictions = [], [], []
    for sid in ["SNAPSHOT_A", "SNAPSHOT_B"]:
        features = load_features(sid)
        train_x, y_train, score_x, score_cal = exact.snapshot_frames(protocol, sid, features, calendar)
        evaluated = exact.apply_evaluation_masks(protocol, sid, score_cal).reset_index()
        for scenario in ["COMMON_10", "FULL_SNAPSHOT_AVAILABLE"]:
            cols = scenario_columns(protocol, features, scenario)
            imputer = SimpleImputer(strategy="median")
            tr = imputer.fit_transform(train_x[cols])
            sc = imputer.transform(score_x[cols])
            for base_name, cfg in candidates.items():
                name = f"{base_name}__{scenario.lower()}"
                if not cfg["available"]:
                    rows.append({"candidate": name, "snapshot": sid, "status": "SKIPPED_PACKAGE_NOT_AVAILABLE"})
                    continue
                model = XGBClassifier(**cfg["params"]) if base_name.startswith("xgboost") else CatBoostClassifier(**cfg["params"])
                model.fit(tr, y_train.astype(int))
                train_prob = model.predict_proba(tr)[:, 1]
                score_prob = model.predict_proba(sc)[:, 1]
                out = evaluated.copy()
                out["risk_score"] = exact.empirical_cdf(train_prob, score_prob)
                out["signal"] = (out["risk_score"] >= protocol["score_policy"]["threshold"]).astype(int)
                metric, ev = benchmark.evaluate(out, name, sid, protocol, events)
                metric["status"] = "EXECUTED"
                metric["feature_scenario"] = scenario
                metric["feature_count"] = len(cols)
                rows.append(metric)
                ev.insert(2, "feature_scenario", scenario)
                event_rows.append(ev)
                keep = [c for c in ["date", "y", "eligible", "evaluation_state", "state", "risk_score", "signal"] if c in out]
                pred = out[keep].copy()
                pred.insert(0, "feature_count", len(cols))
                pred.insert(0, "feature_scenario", scenario)
                pred.insert(0, "snapshot", sid)
                pred.insert(0, "candidate", name)
                predictions.append(pred)
    pd.DataFrame(rows).to_csv(OUT / "SNAPSHOT_AWARE_XGB_CATBOOST_RESULTS.csv", index=False)
    if event_rows:
        pd.concat(event_rows, ignore_index=True).to_csv(OUT / "SNAPSHOT_AWARE_XGB_CATBOOST_EVENT_RESULTS.csv", index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(OUT / "SNAPSHOT_AWARE_XGB_CATBOOST_PREDICTIONS.csv", index=False)
    write_json(OUT / "SNAPSHOT_AWARE_XGB_CATBOOST_PROTOCOL_LOCK.json", {
        "status": "LOCKED_AND_EXECUTED_SNAPSHOT_AWARE_RERUN",
        "feature_policy": "COMMON_10 unchanged; FULL_SNAPSHOT_AVAILABLE uses A=108, B=120",
        "protocol_sha256": sha(PROTOCOL),
        "exact_runner_sha256": sha(RUNNER),
        "feature_panel_sha256": {sid: sha(path) for sid, path in SNAPSHOT_FEATURE_PANEL.items()},
        "candidates": candidates,
        "threshold": protocol["score_policy"]["threshold"],
        "holdout_tuning": False,
    })


def run_literature(exact, benchmark, protocol, calendar, events):
    rows, evrows, choices = [], [], []
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    for scenario in ["COMMON_10", "FULL_SNAPSHOT_AVAILABLE"]:
        for sid in ["SNAPSHOT_A", "SNAPSHOT_B"]:
            features = load_features(sid)
            cols = scenario_columns(protocol, features, scenario)
            train_x, y_train, score_x, score_cal = exact.snapshot_frames(protocol, sid, features, calendar)
            evaluated = exact.apply_evaluation_masks(protocol, sid, score_cal).reset_index()
            imp = SimpleImputer(strategy="median")
            tr = imp.fit_transform(train_x[cols])
            sc = imp.transform(score_x[cols])

            tr_sigs, sc_sigs, weights = [], [], []
            for j, col in enumerate(cols):
                options = []
                for q in [80, 85, 90, 95]:
                    threshold = np.percentile(tr[:, j], q)
                    options.append((nts(y_train, tr[:, j] >= threshold), q, threshold))
                n, q, threshold = min(options)
                tr_sigs.append((tr[:, j] >= threshold).astype(float))
                sc_sigs.append((sc[:, j] >= threshold).astype(float))
                weights.append(1 / max(n, .05))
                choices.append({"feature_scenario": scenario, "snapshot": sid, "method": "KLR", "feature": col, "choice": f"q={q}", "value": threshold, "criterion": n})
            tr_score = np.average(np.column_stack(tr_sigs), axis=1, weights=weights)
            sc_score = np.average(np.column_stack(sc_sigs), axis=1, weights=weights)
            out = evaluated.copy()
            out["risk_score"] = exact.empirical_cdf(tr_score, sc_score)
            out["signal"] = (out.risk_score >= .675).astype(int)
            metric, ev = benchmark.evaluate(out, f"klr_signals_adaptation__{scenario.lower()}", sid, protocol, events)
            metric["feature_scenario"] = scenario
            metric["feature_count"] = len(cols)
            rows.append(metric)
            evrows.append(ev)

            snap = protocol["snapshots"][sid]
            fit_idx = features.index[features.index.to_series().between(pd.Timestamp(snap["fit_start"]), pd.Timestamp(snap["fit_end"])).to_numpy()]
            cal = calendar.reindex(fit_idx)
            usable = ~cal["state"].astype(str).str.startswith("hard_exclusion")
            idx = fit_idx[usable.to_numpy()]
            states = cal.loc[usable, "state"].map({"calm": 0, "precrisis_positive": 1, "active_crisis": 2, "recovery": 2})
            valid = states.notna().to_numpy()
            idx = idx[valid]
            y_multi = states.dropna().astype(int).to_numpy()
            bf = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=1.0, solver="lbfgs", max_iter=10000, random_state=42)),
            ])
            bf.fit(features.reindex(idx)[cols], y_multi)
            classes = list(bf.named_steps["model"].classes_)
            if 1 in classes:
                pre_idx = classes.index(1)
                ptrain = bf.predict_proba(features.reindex(idx)[cols])[:, pre_idx]
                pscore = bf.predict_proba(score_x[cols])[:, pre_idx]
                out = evaluated.copy()
                out["risk_score"] = exact.empirical_cdf(ptrain, pscore)
                out["signal"] = (out.risk_score >= .675).astype(int)
                metric, ev = benchmark.evaluate(out, f"bussiere_fratzscher_multistate_adaptation__{scenario.lower()}", sid, protocol, events)
                metric["feature_scenario"] = scenario
                metric["feature_count"] = len(cols)
                rows.append(metric)
                evrows.append(ev)

            ad_options = []
            for j, col in enumerate(cols):
                for q in range(50, 100, 5):
                    threshold = np.percentile(tr[:, j], q)
                    ad_options.append((utility(y_train, tr[:, j] >= threshold), col, j, q, threshold))
            u, col, j, q, threshold = max(ad_options)
            out = evaluated.copy()
            out["risk_score"] = (sc[:, j] >= threshold).astype(float)
            out["signal"] = out["risk_score"].astype(int)
            choices.append({"feature_scenario": scenario, "snapshot": sid, "method": "Alessi-Detken", "feature": col, "choice": f"q={q}", "value": threshold, "criterion": u})
            metric, ev = benchmark.evaluate(out, f"alessi_detken_usefulness_adaptation__{scenario.lower()}", sid, protocol, events)
            metric["feature_scenario"] = scenario
            metric["feature_count"] = len(cols)
            rows.append(metric)
            evrows.append(ev)

            grid = [(c, r) for c in [.01, .1, 1.0] for r in [.2, .8]]
            tscv = TimeSeriesSplit(n_splits=3, gap=24)
            lang_options = []
            for c, ratio in grid:
                oof = np.full(len(y_train), np.nan)
                for ti, vi in tscv.split(train_x):
                    if len(np.unique(y_train[ti])) < 2:
                        continue
                    pipe = Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                        ("model", LogisticRegression(C=c, l1_ratio=ratio, penalty="elasticnet", solver="saga", max_iter=15000, random_state=42)),
                    ])
                    pipe.fit(train_x.iloc[ti][cols], y_train[ti])
                    p_tr = pipe.predict_proba(train_x.iloc[ti][cols])[:, 1]
                    p_va = pipe.predict_proba(train_x.iloc[vi][cols])[:, 1]
                    oof[vi] = exact.empirical_cdf(p_tr, p_va)
                ok = np.isfinite(oof)
                if ok.sum() == 0 or len(np.unique(y_train[ok])) < 2:
                    continue
                ap = average_precision_score(y_train[ok], oof[ok])
                for threshold_q in [.70, .80, .90, .95]:
                    lang_options.append((utility(y_train[ok], oof[ok] >= threshold_q), ap, c, ratio, threshold_q))
            if lang_options:
                u, ap, c, ratio, threshold_q = max(lang_options)
                lang = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(C=c, l1_ratio=ratio, penalty="elasticnet", solver="saga", max_iter=15000, random_state=42)),
                ])
                lang.fit(train_x[cols], y_train)
                p_tr = lang.predict_proba(train_x[cols])[:, 1]
                p_sc = lang.predict_proba(score_x[cols])[:, 1]
                out = evaluated.copy()
                out["risk_score"] = exact.empirical_cdf(p_tr, p_sc)
                out["signal"] = (out.risk_score >= threshold_q).astype(int)
                choices.append({"feature_scenario": scenario, "snapshot": sid, "method": "Lang-Peltonen-Sarlin", "feature": f"all_{len(cols)}", "choice": f"C={c};l1={ratio};threshold={threshold_q}", "value": ap, "criterion": u})
                metric, ev = benchmark.evaluate(out, f"lang_peltonen_sarlin_regularized_adaptation__{scenario.lower()}", sid, protocol, events)
                metric["feature_scenario"] = scenario
                metric["feature_count"] = len(cols)
                rows.append(metric)
                evrows.append(ev)
    pd.DataFrame(rows).to_csv(OUT / "SNAPSHOT_AWARE_LITERATURE_EWS_RESULTS.csv", index=False)
    if evrows:
        pd.concat(evrows, ignore_index=True).to_csv(OUT / "SNAPSHOT_AWARE_LITERATURE_EWS_EVENT_RESULTS.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "SNAPSHOT_AWARE_LITERATURE_EWS_TRAINING_CHOICES.csv", index=False)
    write_json(OUT / "SNAPSHOT_AWARE_LITERATURE_EWS_PROTOCOL_LOCK.json", {
        "status": "LOCKED_AND_EXECUTED_SNAPSHOT_AWARE_RERUN",
        "feature_policy": "COMMON_10 unchanged; FULL_SNAPSHOT_AVAILABLE uses A=108, B=120",
        "protocol_sha256": sha(PROTOCOL),
        "feature_panel_sha256": {sid: sha(path) for sid, path in SNAPSHOT_FEATURE_PANEL.items()},
        "holdout_tuning": False,
    })


def run_klr_layered(exact, benchmark, protocol, calendar, events):
    out_dir = OUT / "KLR_SNAPSHOT_AVAILABLE_LAYERED_BRANCH_V1"
    out_dir.mkdir(exist_ok=True)
    prototype_events = {
        "EVT_GLB_1990_NORDIC_BANKING": "INSTITUTIONAL_BALANCE_LED",
        "EVT_GLB_1994_TEQUILA": "MARKET_LED",
        "EVT_GLB_1997_ASIAN": "MARKET_LED",
    }
    lock = {
        "branch": "KLR_SNAPSHOT_AVAILABLE_LAYERED_BRANCH_V1",
        "status": "LOCKED_POST_HOC_EXPERIMENT_BEFORE_LAYER_EXECUTION",
        "created_after_binary_holdout_inspection": True,
        "claim_ceiling": "post-hoc architecture substitution audit; never untouched validation",
        "binary": {
            "method": "KLR signals",
            "features": {"SNAPSHOT_A": 108, "SNAPSHOT_B": 120},
            "quantiles": [80, 85, 90, 95],
            "selection": "training-only minimum NTS",
            "score": "inverse-NTS evidence composite -> training CDF",
            "threshold": .675,
        },
        "severity": {"method": "pca_short_h_v22 adapted to snapshot-available full pool", "threshold": .700, "selection": "training only"},
        "transmission": {"method": "weighted active KLR indicator evidence", "groups": ["market", "banking", "macro", "mixed", "unresolved"], "v18_group": "macro", "labels_are_outputs_only": True},
        "materialization": {"method": "event_signature_prototype_cosine in KLR evidence space", "prototypes": prototype_events, "holdout_labels_in_prototypes": False},
        "protocol_sha256": sha(PROTOCOL),
        "feature_panel_sha256": {sid: sha(path) for sid, path in SNAPSHOT_FEATURE_PANEL.items()},
        "runner_sha256_pre_execution": sha(Path(__file__)),
    }
    write_json(out_dir / "KLR_LAYERED_BRANCH_PROTOCOL_LOCK.json", lock)
    binary_metrics, severity_metrics, transmission_rows, material_rows = [], [], [], []
    layer_details = {}
    for sid in ["SNAPSHOT_A", "SNAPSHOT_B"]:
        features = load_features(sid)
        cols = list(features.columns)
        train_x, y_train, score_x, score_cal = exact.snapshot_frames(protocol, sid, features, calendar)
        evaluated = exact.apply_evaluation_masks(protocol, sid, score_cal).reset_index()
        imputer = SimpleImputer(strategy="median")
        tr = imputer.fit_transform(train_x[cols])
        sc = imputer.transform(score_x[cols])
        choices = fit_klr(tr, y_train, cols)
        tr_ev = klr_evidence(tr, choices)
        sc_ev = klr_evidence(sc, choices)
        risk, sig = klr_score(tr_ev, sc_ev, exact)
        binary = evaluated.copy()
        binary["risk_score"] = risk
        binary["signal"] = sig
        binary["snapshot"] = sid
        binary.to_csv(out_dir / f"{sid.lower()}_binary_monthly.csv", index=False)
        pd.DataFrame(choices).to_csv(out_dir / f"{sid.lower()}_klr_feature_lock.csv", index=False)
        metric, _ = benchmark.evaluate(binary, "klr_snapshot_available_layered_binary", sid, protocol, events)
        metric["feature_count"] = len(cols)
        binary_metrics.append(metric)

        train_idx = train_x.index
        origins = calendar.reindex(train_idx).event_id.fillna("")
        y_h12 = np.zeros(len(train_idx), int)
        onset_map = events.onset_canonical.map(pd.Timestamp).to_dict()
        for i, (date, event_id) in enumerate(zip(train_idx, origins)):
            if event_id in onset_map:
                y_h12[i] = int(0 <= (onset_map[event_id].to_period("M") - date.to_period("M")).n <= 12)
        xd_tr, xd_sc, design = pair_design(train_x[cols], score_x[cols], y_h12)
        short = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(penalty="elasticnet", C=.1, l1_ratio=.8, solver="saga", max_iter=15000, random_state=42)),
        ])
        short.fit(xd_tr, y_h12)
        p_tr = short.predict_proba(xd_tr)[:, 1]
        short_score = empirical_cdf(p_tr, short.predict_proba(xd_sc)[:, 1])
        y_h24 = calendar.reindex(train_idx).y.fillna(0).astype(int).to_numpy()
        pca, pca_train, pca_score = pca_errors(train_x.loc[y_h24 == 1, cols], train_x[cols], score_x[cols])
        anomaly = empirical_cdf(pca_train, pca_score)
        severity_score = np.minimum(short_score, anomaly)
        binary["severity_score"] = severity_score
        binary["alert_signal"] = ((binary.signal == 1) & (binary.severity_score >= .7)).astype(int)
        binary["severity_class"] = np.where(binary.signal == 0, "calm", np.where(binary.alert_signal == 1, "alert", "watch"))
        binary.to_csv(out_dir / f"{sid.lower()}_layered_monthly.csv", index=False)
        joblib.dump({"short": short, "pca": pca, "design": design, "imputer": imputer, "klr_choices": choices}, out_dir / f"{sid.lower()}_layer_models.joblib")
        alert_eval = binary.copy()
        alert_eval["signal"] = alert_eval.alert_signal
        alert_eval["risk_score"] = alert_eval.severity_score.fillna(0)
        sev_metric, _ = benchmark.evaluate(alert_eval, "klr_snapshot_available_severity_alert", sid, protocol, events)
        sev_metric["feature_count"] = len(cols)
        severity_metrics.append(sev_metric)

        evidence = pd.DataFrame(sc_ev, columns=cols, index=score_x.index)
        groups = {g: [c for c in cols if group_of(c) == g] for g in ["market", "banking", "macro"]}
        monthly = []
        for row in binary.itertuples(index=False):
            date = pd.Timestamp(row.date)
            values = evidence.loc[date]
            sums = {g: float(values[cs].sum()) for g, cs in groups.items()}
            total = sum(sums.values())
            shares = {g: (v / total if total else 0.0) for g, v in sums.items()}
            if row.signal == 0:
                channel = "none"
            elif total == 0:
                channel = "unresolved"
            else:
                top = max(shares, key=shares.get)
                channel = top if shares[top] >= .60 else "mixed"
            monthly.append({
                "snapshot": sid, "date": date, "eligible": int(row.eligible), "state": row.state,
                "binary_signal": int(row.signal), "alert_signal": int(row.alert_signal),
                **{f"{g}_evidence": sums[g] for g in sums},
                **{f"{g}_share": shares[g] for g in shares},
                "primary_transmission_channel": channel,
            })
        transmission = pd.DataFrame(monthly)
        transmission.to_csv(out_dir / f"{sid.lower()}_transmission_monthly.csv", index=False)

        train_risk, train_sig = klr_score(tr_ev, tr_ev, exact)
        train_evidence = pd.DataFrame(tr_ev, columns=cols, index=train_idx)
        train_evidence["signal"] = train_sig
        prototypes = []
        for event_id, klass in prototype_events.items():
            onset = pd.Timestamp(events.loc[event_id, "onset_canonical"])
            window = train_evidence.loc[
                (train_evidence.index >= onset - pd.DateOffset(months=24))
                & (train_evidence.index <= onset - pd.DateOffset(months=1))
                & train_evidence.signal.eq(1),
                cols,
            ]
            sig_vec = signature(window, cols)
            if sig_vec is not None:
                prototypes.append((event_id, klass, sig_vec, len(window)))
        centroids = {}
        for klass in ["MARKET_LED", "INSTITUTIONAL_BALANCE_LED"]:
            arr = [sig_vec for _, cls, sig_vec, _ in prototypes if cls == klass]
            if arr:
                centroids[klass] = np.mean(arr, axis=0)
        for event_id in protocol["snapshots"][sid]["test_events"]:
            onset = pd.Timestamp(events.loc[event_id, "onset_canonical"])
            mask = (
                (pd.to_datetime(binary.date) >= onset - pd.DateOffset(months=24))
                & (pd.to_datetime(binary.date) <= onset - pd.DateOffset(months=1))
                & binary.eligible.eq(1)
                & binary.signal.eq(1)
            )
            dates = pd.to_datetime(binary.loc[mask, "date"])
            window = evidence.loc[evidence.index.isin(dates), cols]
            sig_vec = signature(window, cols)
            if sig_vec is None or len(centroids) < 2:
                predicted = "MATERIALIZATION_NOT_EVALUABLE_NO_SIGNAL_SIGNATURE"
                cm = ci = np.nan
            else:
                cm = cosine(sig_vec, centroids["MARKET_LED"])
                ci = cosine(sig_vec, centroids["INSTITUTIONAL_BALANCE_LED"])
                predicted = "MARKET_LED" if cm >= ci else "INSTITUTIONAL_BALANCE_LED"
            material_rows.append({"snapshot": sid, "event_id": event_id, "onset": onset, "signal_months": len(window), "cosine_market": cm, "cosine_institutional": ci, "predicted_class": predicted})
        for event_id in protocol["snapshots"][sid]["test_events"]:
            onset = pd.Timestamp(events.loc[event_id, "onset_canonical"])
            mask = (
                (pd.to_datetime(transmission.date) >= onset - pd.DateOffset(months=24))
                & (pd.to_datetime(transmission.date) <= onset - pd.DateOffset(months=1))
                & transmission.eligible.eq(1)
                & transmission.binary_signal.eq(1)
            )
            q = transmission.loc[mask]
            transmission_rows.append({
                "snapshot": sid,
                "event_id": event_id,
                "signal_months": int(len(q)),
                "dominant_channel": q.primary_transmission_channel.mode().iloc[0] if len(q) else "not_evaluable",
                "mean_market_share": q.market_share.mean() if len(q) else np.nan,
                "mean_banking_share": q.banking_share.mean() if len(q) else np.nan,
                "mean_macro_share": q.macro_share.mean() if len(q) else np.nan,
            })
        layer_details[sid] = {
            "feature_count": len(cols),
            "prototype_sources": [{"event_id": e, "class": c, "signal_months": n} for e, c, _, n in prototypes],
            "severity_top_features": design["top"],
        }
    pd.DataFrame(binary_metrics).to_csv(out_dir / "KLR_LAYERED_BINARY_METRICS.csv", index=False)
    pd.DataFrame(severity_metrics).to_csv(out_dir / "KLR_LAYERED_SEVERITY_METRICS.csv", index=False)
    pd.DataFrame(transmission_rows).to_csv(out_dir / "KLR_LAYERED_TRANSMISSION_EVENT_SUMMARY.csv", index=False)
    pd.DataFrame(material_rows).to_csv(out_dir / "KLR_LAYERED_MATERIALIZATION_EVENT_RESULTS.csv", index=False)
    write_json(out_dir / "KLR_LAYERED_BRANCH_RESULT_LOCK.json", {
        "status": "POST_HOC_LAYERED_BRANCH_COMPLETE_SNAPSHOT_AWARE",
        "claim_ceiling": lock["claim_ceiling"],
        "binary_metrics": binary_metrics,
        "severity_metrics": severity_metrics,
        "layer_details": layer_details,
        "output_hashes": {p.name: sha(p) for p in out_dir.iterdir() if p.is_file()},
    })


def run_klr_robustness(exact, benchmark, protocol, calendar, events):
    seed = 20260713
    null_reps = 500
    rng = np.random.default_rng(seed)
    holdout_rows, oof_rows, stability, null_rows = [], [], [], []
    for sid in ["SNAPSHOT_A", "SNAPSHOT_B"]:
        features = load_features(sid)
        allcols = list(features.columns)
        common = list(protocol["feature_contract"]["selected_columns"])
        families = {
            "FULL_SNAPSHOT_AVAILABLE": allcols,
            "COMMON_10": common,
            "LEVEL_BASE": [c for c in allcols if "_level_" in c and "__" not in c],
            "CHANGE_BASE": [c for c in allcols if "_change_" in c and "__" not in c],
            "AGGREGATE_LAGS": [c for c in allcols if "__" in c],
            "NO_AGGREGATE": [c for c in allcols if "__" not in c],
        }
        train_x, y_train, score_x, score_cal = exact.snapshot_frames(protocol, sid, features, calendar)
        evaluated = exact.apply_evaluation_masks(protocol, sid, score_cal).reset_index()
        for family, cols in families.items():
            imputer = SimpleImputer(strategy="median")
            tr = imputer.fit_transform(train_x[cols])
            sc = imputer.transform(score_x[cols])
            choices = fit_klr(tr, y_train, cols)
            risk, sig = klr_score(klr_evidence(tr, choices), klr_evidence(sc, choices), exact)
            out = evaluated.copy()
            out["risk_score"] = risk
            out["signal"] = sig
            metric, _ = benchmark.evaluate(out, f"klr_{family.lower()}", sid, protocol, events)
            metric["feature_family"] = family
            metric["feature_count"] = len(cols)
            holdout_rows.append(metric)

        imputer = SimpleImputer(strategy="median")
        full = imputer.fit_transform(train_x[allcols])
        tscv = TimeSeriesSplit(n_splits=3, gap=24)
        oof = np.full(len(y_train), np.nan)
        for fold, (ti, vi) in enumerate(tscv.split(full), 1):
            if len(np.unique(y_train[ti])) < 2:
                continue
            choices = fit_klr(full[ti], y_train[ti], allcols)
            risk, _ = klr_score(klr_evidence(full[ti], choices), klr_evidence(full[vi], choices), exact)
            oof[vi] = risk
            for choice in choices:
                stability.append({
                    "snapshot": sid,
                    "fold": fold,
                    "feature": choice["feature"],
                    "quantile": choice["quantile"],
                    "threshold": choice["threshold"],
                    "weight": choice["weight"],
                    "nts": choice["nts"],
                })
        ok = np.isfinite(oof)
        yy = y_train[ok]
        pred = (oof[ok] >= .675).astype(int)
        oof_rows.append({
            "snapshot": sid,
            "evaluated_rows": int(ok.sum()),
            "positive_rows": int(yy.sum()),
            "signal_rate": float(pred.mean()) if len(pred) else np.nan,
            "f1": f1_score(yy, pred, zero_division=0) if len(pred) else np.nan,
            "mcc": matthews_corrcoef(yy, pred) if len(np.unique(pred)) > 1 else 0,
            "pr_auc": average_precision_score(yy, oof[ok]) if len(np.unique(yy)) > 1 else np.nan,
            "roc_auc": roc_auc_score(yy, oof[ok]) if len(np.unique(yy)) > 1 else np.nan,
        })

        eligible = evaluated.eligible.eq(1).to_numpy()
        y_eval = evaluated.loc[eligible, "y"].astype(int).to_numpy()
        tr_imp = full
        sc_imp = imputer.transform(score_x[allcols])
        observed = [row for row in holdout_rows if row["snapshot"] == sid and row["feature_family"] == "FULL_SNAPSHOT_AVAILABLE"][0]
        for rep in range(null_reps):
            y_perm = rng.permutation(y_train)
            choices = fit_klr(tr_imp, y_perm, allcols)
            risk, sig = klr_score(klr_evidence(tr_imp, choices), klr_evidence(sc_imp, choices), exact)
            rr = risk[eligible]
            ss = sig[eligible]
            rep_f1 = f1_score(y_eval, ss, zero_division=0)
            rep_mcc = matthews_corrcoef(y_eval, ss) if len(np.unique(ss)) > 1 else 0
            rep_pr = average_precision_score(y_eval, rr)
            null_rows.append({
                "snapshot": sid,
                "replication": rep,
                "f1": rep_f1,
                "mcc": rep_mcc,
                "pr_auc": rep_pr,
                "signal_rate": float(ss.mean()),
                "match_f1": int(rep_f1 >= observed["f1"]),
                "match_mcc": int(rep_mcc >= observed["mcc"]),
                "match_pr_auc": int(rep_pr >= observed["pr_auc"]),
            })
    holdout = pd.DataFrame(holdout_rows)
    oof = pd.DataFrame(oof_rows)
    stable = pd.DataFrame(stability)
    null = pd.DataFrame(null_rows)
    holdout.to_csv(OUT / "KLR_SNAPSHOT_AVAILABLE_FEATURE_FAMILY_ROBUSTNESS.csv", index=False)
    oof.to_csv(OUT / "KLR_SNAPSHOT_AVAILABLE_TRAINING_OOF_ROBUSTNESS.csv", index=False)
    stable.to_csv(OUT / "KLR_SNAPSHOT_AVAILABLE_FOLD_SELECTION_STABILITY.csv", index=False)
    null.to_csv(OUT / "KLR_SNAPSHOT_AVAILABLE_PERMUTATION_NULL.csv", index=False)
    summary = null.groupby("snapshot").agg(
        p_f1=("match_f1", "mean"),
        p_mcc=("match_mcc", "mean"),
        p_pr_auc=("match_pr_auc", "mean"),
        null_f1_mean=("f1", "mean"),
        null_mcc_mean=("mcc", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "KLR_SNAPSHOT_AVAILABLE_PERMUTATION_SUMMARY.csv", index=False)
    write_json(OUT / "KLR_SNAPSHOT_AVAILABLE_ROBUSTNESS_PROTOCOL_LOCK.json", {
        "status": "LOCKED_AND_EXECUTED_SNAPSHOT_AWARE_KLR_ROBUSTNESS_RERUN",
        "seed": seed,
        "null_repetitions": null_reps,
        "feature_policy": "FULL_SNAPSHOT_AVAILABLE uses A=108, B=120",
        "algorithm": "per-feature q80/85/90/95 minimizes training noise-to-signal; inverse-NTS composite; training CDF; threshold .675",
        "protocol_sha256": sha(PROTOCOL),
        "feature_panel_sha256": {sid: sha(path) for sid, path in SNAPSHOT_FEATURE_PANEL.items()},
        "holdout_tuning": False,
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exact = load_module(RUNNER, "run04_exact_snapshot_aware")
    benchmark = load_module(ORIGINAL_BENCH, "ch4_benchmark_snapshot_aware")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    contracts = DATA_DIR / "registries"
    policy = json.loads((contracts / "registry_policy_v2.json").read_text(encoding="utf-8"))
    events = pd.read_csv(contracts / "registries_event_registry_v2.csv", low_memory=False).set_index("event_id", drop=False)
    calendar = exact.build_calendar("1980-01-01", "2025-12-01", policy, events)
    write_feature_panel_inventory(protocol)
    run_xgb_catboost(exact, benchmark, protocol, calendar, events)
    run_literature(exact, benchmark, protocol, calendar, events)
    run_klr_layered(exact, benchmark, protocol, calendar, events)
    run_klr_robustness(exact, benchmark, protocol, calendar, events)
    print("SNAPSHOT_AWARE_PROTOCOL_RERUN_COMPLETE")
    print(f"output_dir = {OUT}")


if __name__ == "__main__":
    main()

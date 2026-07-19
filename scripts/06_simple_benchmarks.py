"""Evaluate Run04 against simple benchmarks under identical time masks."""

import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from repo_paths import ARTIFACTS_DIR, DATA_DIR, REPO_ROOT, REPRODUCED_DIR


OUT = REPRODUCED_DIR / "06_simple_benchmarks"
RUNNER = REPO_ROOT / "scripts" / "01_binary_watch.py"
PROTOCOL = ARTIFACTS_DIR / "run04" / "RUN04_GLOBAL_FROZEN_OOF_PROTOCOL_LOCK_V1.json"
SEED = 20260706
RANDOM_REPS = 2000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runner():
    spec = importlib.util.spec_from_file_location("run04_exact", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def blocks(frame, signal_col="signal", false_only=False):
    x = frame.copy().sort_values("date")
    mask = x[signal_col].eq(1) & x["eligible"].eq(1)
    if false_only:
        mask &= x["y"].eq(0)
    dates = pd.to_datetime(x.loc[mask, "date"]).tolist()
    out = []
    for date in dates:
        if not out or date != out[-1][-1] + pd.DateOffset(months=1):
            out.append([date])
        else:
            out[-1].append(date)
    return out


def event_metrics(scored, protocol, events, snapshot_id):
    rows = []
    for event_id in protocol["snapshots"][snapshot_id]["test_events"]:
        onset = pd.Timestamp(events.loc[event_id, "onset_canonical"])
        start = onset - pd.DateOffset(months=24)
        end = onset - pd.DateOffset(months=1)
        w = scored[pd.to_datetime(scored["date"]).between(start, end) & scored["eligible"].eq(1)]
        sig = w[w["signal"].eq(1)].sort_values("date")
        first = pd.Timestamp(sig.iloc[0]["date"]) if len(sig) else pd.NaT
        lead = ((onset.year - first.year) * 12 + onset.month - first.month) if pd.notna(first) else np.nan
        rows.append({"snapshot": snapshot_id, "event_id": event_id, "onset": onset.date(),
                     "evaluable_months": len(w), "hit": int(len(sig) > 0),
                     "first_signal": first.date() if pd.notna(first) else "", "lead_months": lead})
    return pd.DataFrame(rows)


def evaluate(scored, candidate, snapshot_id, protocol, events):
    e = scored[scored["eligible"].eq(1)].copy()
    y = e["y"].astype(int).to_numpy()
    s = e["signal"].astype(int).to_numpy()
    risk = e["risk_score"].astype(float).to_numpy()
    ev = event_metrics(scored, protocol, events, snapshot_id)
    sig_blocks = blocks(scored)
    false_blocks = blocks(scored, false_only=True)
    row = {
        "candidate": candidate, "snapshot": snapshot_id, "eligible_months": len(e),
        "positive_months": int(y.sum()), "signal_months": int(s.sum()), "signal_rate": float(s.mean()),
        "precision": precision_score(y, s, zero_division=0), "recall": recall_score(y, s, zero_division=0),
        "f1": f1_score(y, s, zero_division=0), "balanced_accuracy": balanced_accuracy_score(y, s),
        "mcc": matthews_corrcoef(y, s) if len(np.unique(s)) > 1 else 0.0,
        "pr_auc": average_precision_score(y, risk), "roc_auc": roc_auc_score(y, risk),
        "event_coverage": float(ev["hit"].mean()), "events_hit": int(ev["hit"].sum()),
        "events_total": len(ev), "median_lead": float(ev.loc[ev.hit.eq(1), "lead_months"].median()) if ev.hit.any() else np.nan,
        "signal_blocks": len(sig_blocks), "false_alert_months": int(((s == 1) & (y == 0)).sum()),
        "false_alert_blocks": len(false_blocks),
        "median_signal_block_length": float(np.median([len(b) for b in sig_blocks])) if sig_blocks else 0.0,
        "max_signal_block_length": max([len(b) for b in sig_blocks], default=0),
    }
    ev.insert(0, "candidate", candidate)
    return row, ev


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exact = load_runner()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    contract_dir = DATA_DIR / "registries"
    policy = json.loads((contract_dir / "registry_policy_v2.json").read_text(encoding="utf-8"))
    events = pd.read_csv(contract_dir / "registries_event_registry_v2.csv", low_memory=False).set_index("event_id", drop=False)
    features = pd.read_pickle(DATA_DIR / "features" / "variable_directional_v1_A.pkl")
    features = features.replace([np.inf, -np.inf], np.nan).sort_index()
    features.index = pd.to_datetime(features.index).to_period("M").to_timestamp()
    calendar = exact.build_calendar("1980-01-01", "2025-12-01", policy, events)
    feature_cols = protocol["feature_contract"]["selected_columns"]
    lock = {
        "status": "LOCKED_BEFORE_BENCHMARK_EXECUTION", "seed": SEED, "random_repetitions": RANDOM_REPS,
        "run04_protocol_sha256": sha(PROTOCOL), "run04_runner_sha256": sha(RUNNER),
        "feature_columns": feature_cols,
        "candidates": {
            "run04_interaction_logit": "locked Run04 outputs; no refit",
            "always_calm": "signal=0",
            "always_alert": "signal=1",
            "random_same_burden": "uniform placement without replacement; signal count equals Run04",
            "equal_weight_index": "training median, StandardScaler, mean of ten directional features, training empirical CDF, threshold 0.675",
            "elasticnet_no_interactions": "ten directional features, C=0.1, l1_ratio=0.8, SAGA, seed 42, training CDF, threshold 0.675",
        },
        "claim_ceiling": "post-hoc controlled benchmark audit; not model reselection and not independent external validation"
    }
    (OUT / "CH4_RUN04_BENCHMARK_PROTOCOL_LOCK.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics, event_rows, random_rows = [], [], []
    rng = np.random.default_rng(SEED)
    for sid, letter in [("SNAPSHOT_A", "a"), ("SNAPSHOT_B", "b")]:
        train_x, y_train, score_x, score_cal = exact.snapshot_frames(protocol, sid, features, calendar)
        evaluated = exact.apply_evaluation_masks(protocol, sid, score_cal).reset_index()
        run04 = pd.read_csv(ARTIFACTS_DIR / "run04" / "01_binary_watch" / f"snapshot_{letter}_monthly_scores.csv", parse_dates=["date"])
        row, ev = evaluate(run04, "run04_interaction_logit", sid, protocol, events)
        metrics.append(row); event_rows.append(ev)

        for name, value in [("always_calm", 0), ("always_alert", 1)]:
            x = evaluated.copy(); x["risk_score"] = float(value); x["signal"] = value
            row, ev = evaluate(x, name, sid, protocol, events); metrics.append(row); event_rows.append(ev)

        tr = train_x[feature_cols]
        sc = score_x[feature_cols]
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        tr_z = scaler.fit_transform(imputer.fit_transform(tr))
        sc_z = scaler.transform(imputer.transform(sc))
        train_index_score = tr_z.mean(axis=1)
        score_index = sc_z.mean(axis=1)
        x = evaluated.copy(); x["risk_score"] = exact.empirical_cdf(train_index_score, score_index); x["signal"] = (x.risk_score >= .675).astype(int)
        row, ev = evaluate(x, "equal_weight_index", sid, protocol, events); metrics.append(row); event_rows.append(ev)

        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("model", LogisticRegression(C=.1, l1_ratio=.8, penalty="elasticnet", solver="saga", class_weight=None, random_state=42, max_iter=15000, n_jobs=1))])
        pipe.fit(tr, y_train)
        train_prob = pipe.predict_proba(tr)[:, 1]
        score_prob = pipe.predict_proba(sc)[:, 1]
        x = evaluated.copy(); x["risk_score"] = exact.empirical_cdf(train_prob, score_prob); x["signal"] = (x.risk_score >= .675).astype(int)
        row, ev = evaluate(x, "elasticnet_no_interactions", sid, protocol, events); metrics.append(row); event_rows.append(ev)

        eligible_idx = np.flatnonzero(evaluated["eligible"].eq(1).to_numpy())
        n_signal = int(run04.query("eligible == 1")["signal"].sum())
        for rep in range(RANDOM_REPS):
            x = evaluated.copy(); x["signal"] = 0; chosen = rng.choice(eligible_idx, size=n_signal, replace=False)
            x.loc[chosen, "signal"] = 1; x["risk_score"] = x["signal"].astype(float)
            rr, _ = evaluate(x, "random_same_burden", sid, protocol, events); rr["replication"] = rep; random_rows.append(rr)
        rdf = pd.DataFrame([r for r in random_rows if r["snapshot"] == sid])
        avg = {c: rdf[c].mean() for c in rdf.select_dtypes(include=[np.number]).columns if c != "replication"}
        avg.update({"candidate": "random_same_burden", "snapshot": sid})
        metrics.append(avg)

    mdf = pd.DataFrame(metrics)
    edf = pd.concat(event_rows, ignore_index=True)
    rdf = pd.DataFrame(random_rows)
    mdf.to_csv(OUT / "ch4_benchmark_metrics.csv", index=False)
    edf.to_csv(OUT / "ch4_benchmark_event_results.csv", index=False)
    rdf.to_csv(OUT / "ch4_random_same_burden_distribution.csv", index=False)
    summary = []
    for sid in ["SNAPSHOT_A", "SNAPSHOT_B"]:
        actual = mdf.query("snapshot == @sid and candidate == 'run04_interaction_logit'").iloc[0]
        rr = rdf.query("snapshot == @sid")
        summary.append({"snapshot": sid, "actual_events_hit": actual.events_hit,
                        "random_p_match_or_exceed_event_hits": float((rr.events_hit >= actual.events_hit).mean()),
                        "actual_f1": actual.f1, "random_p_match_or_exceed_f1": float((rr.f1 >= actual.f1).mean()),
                        "actual_false_alert_blocks": actual.false_alert_blocks,
                        "random_p_at_most_actual_false_blocks": float((rr.false_alert_blocks <= actual.false_alert_blocks).mean())})
    pd.DataFrame(summary).to_csv(OUT / "ch4_random_diagnostic_summary.csv", index=False)
    print(mdf.to_string(index=False))


if __name__ == "__main__":
    main()

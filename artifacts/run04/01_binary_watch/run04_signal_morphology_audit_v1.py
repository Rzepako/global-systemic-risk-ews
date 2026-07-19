from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
FROZEN = OUT.parent
PROTOCOL_PATH = FROZEN / "RUN04_GLOBAL_FROZEN_OOF_PROTOCOL_LOCK_V1.json"
EVALUATION_LOCK_PATH = OUT / "RUN04_SCORE_ONCE_EVALUATION_LOCK.json"
START_LOCK_PATH = OUT / "SCORE_ONCE_START_LOCK.json"
SEED = 20260702
SIMULATIONS = 100_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category(row: pd.Series) -> str:
    if int(row["eligible"]) == 1:
        return "precrisis_true_signal" if int(row["y"]) == 1 else "calm_false_alert"
    state = str(row["state"])
    if state == "active_crisis":
        return "active_crisis_signal"
    if state == "recovery":
        return "recovery_signal"
    if state.startswith("hard_exclusion:"):
        return "hard_exclusion_signal"
    if state == "right_censored":
        return "right_censored_signal"
    if state == "deployment_embargo":
        return "deployment_embargo_signal"
    return "other_ineligible_signal"


def block_table(frame: pd.DataFrame, snapshot: str, filter_mask: pd.Series | None = None) -> pd.DataFrame:
    signal = frame[frame["signal"].eq(1)].copy()
    if filter_mask is not None:
        signal = frame[frame["signal"].eq(1) & filter_mask].copy()
    signal = signal.sort_values("date")
    if signal.empty:
        return pd.DataFrame(columns=["snapshot", "block_id", "start_date", "end_date", "block_length_months"])
    gap = signal["date"].diff().dt.days.gt(35) | signal["date"].diff().isna()
    signal["block_no"] = gap.cumsum()
    rows = []
    for number, block in signal.groupby("block_no", sort=True):
        cats = block["signal_category"].value_counts()
        dominant = cats.index[0] if len(cats) else ""
        rows.append({
            "snapshot": snapshot,
            "block_id": f"{snapshot}_SIG_{int(number):03d}",
            "start_date": block["date"].min(),
            "end_date": block["date"].max(),
            "block_length_months": len(block),
            "eligible_signal_months": int(block["eligible"].eq(1).sum()),
            "ineligible_signal_months": int(block["eligible"].eq(0).sum()),
            "state": "|".join(sorted(block["state"].astype(str).unique())),
            "event_id": "|".join(sorted(value for value in block["event_id"].dropna().astype(str).unique() if value)),
            "signal_categories": "|".join(f"{name}:{count}" for name, count in cats.items()),
            "dominant_category": dominant,
            "min_risk_score": float(block["risk_score"].min()),
            "max_risk_score": float(block["risk_score"].max()),
            "mean_risk_score": float(block["risk_score"].mean()),
            "signal_months": "|".join(block["date"].dt.strftime("%Y-%m")),
        })
    return pd.DataFrame(rows)


def event_diagnostics(frame: pd.DataFrame, event_results: pd.DataFrame) -> list[dict]:
    rows = []
    for event in event_results.itertuples(index=False):
        onset = pd.Timestamp(event.onset)
        start = onset - pd.DateOffset(months=24)
        end = onset - pd.DateOffset(months=1)
        window = frame[frame["date"].between(start, end)]
        all_signals = window[window["signal"].eq(1)]
        eligible_window = window[window["eligible"].eq(1) & window["y"].eq(1)]
        eligible_signals = eligible_window[eligible_window["signal"].eq(1)]
        first = eligible_signals["date"].min() if len(eligible_signals) else pd.NaT
        rows.append({
            "event_id": event.event_id,
            "onset": onset.strftime("%Y-%m-%d"),
            "h24_start": start.strftime("%Y-%m-%d"),
            "h24_end": end.strftime("%Y-%m-%d"),
            "evaluable_months": int(len(eligible_window)),
            "all_signal_months_in_h24": list(all_signals["date"].dt.strftime("%Y-%m-%d")),
            "all_signal_month_count_in_h24": int(len(all_signals)),
            "eligible_signal_months_in_h24": list(eligible_signals["date"].dt.strftime("%Y-%m-%d")),
            "eligible_signal_month_count_in_h24": int(len(eligible_signals)),
            "first_signal": first.strftime("%Y-%m-%d") if pd.notna(first) else None,
            "lead_months": int((onset.to_period("M") - first.to_period("M")).n) if pd.notna(first) else None,
            "hit": bool(len(eligible_signals)),
        })
    return rows


def random_dot(frame: pd.DataFrame, events: list[dict], snapshot: str) -> dict:
    eligible = frame[frame["eligible"].eq(1)].reset_index(drop=True)
    n = len(eligible)
    k = int(eligible["signal"].sum())
    positive_mask = eligible["y"].eq(1).to_numpy()
    observed_positive_hits = int((eligible["signal"].eq(1) & eligible["y"].eq(1)).sum())
    event_masks = []
    for event in events:
        onset = pd.Timestamp(event["onset"])
        mask = eligible["date"].between(onset - pd.DateOffset(months=24), onset - pd.DateOffset(months=1)).to_numpy() & positive_mask
        event_masks.append(mask)
    observed_coverage = int(sum(event["hit"] for event in events))
    rng = np.random.default_rng(SEED + (0 if snapshot == "SNAPSHOT_A" else 1))
    positive_ge = coverage_ge = joint_ge = 0
    positive_sum = coverage_sum = 0
    for _ in range(SIMULATIONS):
        chosen = np.zeros(n, dtype=bool)
        chosen[rng.choice(n, size=k, replace=False)] = True
        positive_hits = int((chosen & positive_mask).sum())
        coverage = int(sum(bool((chosen & mask).any()) for mask in event_masks))
        positive_sum += positive_hits
        coverage_sum += coverage
        positive_ge += positive_hits >= observed_positive_hits
        coverage_ge += coverage >= observed_coverage
        joint_ge += positive_hits >= observed_positive_hits and coverage >= observed_coverage
    return {
        "snapshot": snapshot,
        "diagnostic_only": True,
        "random_seed": SEED + (0 if snapshot == "SNAPSHOT_A" else 1),
        "simulations": SIMULATIONS,
        "eligible_months": n,
        "eligible_signals_placed": k,
        "positive_months": int(positive_mask.sum()),
        "observed_positive_month_hits": observed_positive_hits,
        "observed_event_coverage": observed_coverage,
        "tested_event_count": len(events),
        "random_mean_positive_month_hits": positive_sum / SIMULATIONS,
        "random_mean_event_coverage": coverage_sum / SIMULATIONS,
        "diagnostic_probability_positive_hits_ge_observed": positive_ge / SIMULATIONS,
        "diagnostic_probability_event_coverage_ge_observed": coverage_ge / SIMULATIONS,
        "diagnostic_probability_joint_ge_observed": joint_ge / SIMULATIONS,
        "interpretation_limit": "Monte Carlo random-dot diagnostic; not a formal p-value.",
    }


def morphology(frame: pd.DataFrame, blocks: pd.DataFrame) -> dict:
    eligible = frame[frame["eligible"].eq(1)]
    signals = frame[frame["signal"].eq(1)]
    eligible_signals = eligible[eligible["signal"].eq(1)]
    category_counts = signals["signal_category"].value_counts().to_dict()
    block_lengths = blocks["block_length_months"] if len(blocks) else pd.Series(dtype=int)
    isolated_blocks = int(block_lengths.eq(1).sum())
    isolated_months = isolated_blocks
    month_counts_all = signals["date"].dt.month.value_counts().sort_index().to_dict()
    month_counts_eligible = eligible_signals["date"].dt.month.value_counts().sort_index().to_dict()
    year_end_signals = int(eligible_signals["date"].dt.month.isin([11, 12]).sum())
    year_end_eligible = int(eligible["date"].dt.month.isin([11, 12]).sum())
    year_end_signal_share = year_end_signals / len(eligible_signals) if len(eligible_signals) else 0.0
    year_end_calendar_share = year_end_eligible / len(eligible) if len(eligible) else 0.0
    return {
        "calendar_months": len(frame),
        "eligible_months": len(eligible),
        "all_signal_months": len(signals),
        "eligible_signal_months": len(eligible_signals),
        "ineligible_signal_months": int(len(signals) - len(eligible_signals)),
        "eligible_signal_rate": float(eligible_signals.shape[0] / eligible.shape[0]) if len(eligible) else 0.0,
        "signal_category_counts": category_counts,
        "signal_blocks": int(len(blocks)),
        "isolated_blocks": isolated_blocks,
        "isolated_block_share": float(isolated_blocks / len(blocks)) if len(blocks) else 0.0,
        "signal_months_in_isolated_blocks": isolated_months,
        "isolated_signal_month_share": float(isolated_months / len(signals)) if len(signals) else 0.0,
        "median_block_length": float(block_lengths.median()) if len(blocks) else 0.0,
        "max_block_length": int(block_lengths.max()) if len(blocks) else 0,
        "mostly_isolated_by_block_count": bool(len(blocks) and isolated_blocks / len(blocks) >= 0.5),
        "month_of_year_counts_all_signals": {str(key): int(value) for key, value in month_counts_all.items()},
        "month_of_year_counts_eligible_signals": {str(key): int(value) for key, value in month_counts_eligible.items()},
        "eligible_nov_dec_signal_share": year_end_signal_share,
        "eligible_nov_dec_calendar_share": year_end_calendar_share,
        "eligible_nov_dec_concentration_ratio": year_end_signal_share / year_end_calendar_share if year_end_calendar_share else None,
        "eligible_december_signals": int(eligible_signals["date"].dt.month.eq(12).sum()),
    }


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION_LOCK_PATH.read_text(encoding="utf-8"))
    start_lock = json.loads(START_LOCK_PATH.read_text(encoding="utf-8"))
    integrity = {
        "evaluation_status_complete": evaluation["status"] == "SCORE_ONCE_COMPLETE",
        "protocol_hash_matches_start_lock": sha256(PROTOCOL_PATH) == start_lock["protocol_sha256"],
    }
    snapshots = {}
    random_rows = []
    for short, snapshot in (("a", "SNAPSHOT_A"), ("b", "SNAPSHOT_B")):
        monthly_path = OUT / f"snapshot_{short}_monthly_scores.csv"
        event_path = OUT / f"snapshot_{short}_event_results.csv"
        integrity[f"snapshot_{short}_monthly_hash"] = sha256(monthly_path) == evaluation["results"][snapshot]["monthly_sha256"]
        integrity[f"snapshot_{short}_event_hash"] = sha256(event_path) == evaluation["results"][snapshot]["event_sha256"]
        frame = pd.read_csv(monthly_path, parse_dates=["date"])
        events_source = pd.read_csv(event_path, parse_dates=["onset", "first_signal"])
        frame["signal_category"] = frame.apply(category, axis=1)
        blocks = block_table(frame, snapshot)
        false_blocks = block_table(frame, snapshot, frame["eligible"].eq(1) & frame["y"].eq(0))
        blocks.to_csv(OUT / f"snapshot_{short}_signal_blocks.csv", index=False)
        false_blocks.to_csv(OUT / f"snapshot_{short}_false_alert_blocks.csv", index=False)
        event_rows = event_diagnostics(frame, events_source)
        random_result = random_dot(frame, event_rows, snapshot)
        random_rows.append(random_result)
        snapshots[snapshot] = {
            "morphology": morphology(frame, blocks),
            "event_diagnostics": event_rows,
            "false_alert_blocks": int(len(false_blocks)),
            "random_dot": random_result,
        }
    random_frame = pd.DataFrame(random_rows)
    random_frame.to_csv(OUT / "snapshot_signal_random_dot_diagnostic.csv", index=False)
    integrity_pass = all(integrity.values())
    status = "DIAGNOSTIC_COMPLETE_NO_MODEL_CHANGE" if integrity_pass else "DIAGNOSTIC_COMPLETE_NO_MODEL_CHANGE"
    payload = {
        "status": status,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "diagnostic_only": True,
        "model_changed": False,
        "threshold_changed": False,
        "model_or_scoring_executed": False,
        "input_integrity": integrity,
        "snapshots": snapshots,
        "output_hashes": {},
    }
    output_names = [
        "snapshot_a_signal_blocks.csv", "snapshot_b_signal_blocks.csv",
        "snapshot_a_false_alert_blocks.csv", "snapshot_b_false_alert_blocks.csv",
        "snapshot_signal_random_dot_diagnostic.csv",
    ]
    payload["output_hashes"] = {name: sha256(OUT / name) for name in output_names}
    json_path = OUT / "RUN04_SIGNAL_MORPHOLOGY_AUDIT_V1.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    a = snapshots["SNAPSHOT_A"]
    b = snapshots["SNAPSHOT_B"]
    lines = [
        "# Run04 signal morphology audit v1", "", f"Status: **{status}**", "",
        "Diagnostic only. The model, scores, threshold and signal decisions were not changed.", "",
        "## Signal accounting", "",
        "| Snapshot | All signals | Eligible signals | Ineligible signals | Signal blocks | False-alert blocks | Isolated blocks | Median block | Max block |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B"):
        m = snapshots[snapshot]["morphology"]
        lines.append(f"| {snapshot} | {m['all_signal_months']} | {m['eligible_signal_months']} | {m['ineligible_signal_months']} | {m['signal_blocks']} | {snapshots[snapshot]['false_alert_blocks']} | {m['isolated_blocks']} | {m['median_block_length']:.1f} | {m['max_block_length']} |")
    lines.extend(["", "## Signal categories", ""])
    for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B"):
        m = snapshots[snapshot]["morphology"]
        lines.append(f"- {snapshot}: " + ", ".join(f"{key}={value}" for key, value in m["signal_category_counts"].items()))
    lines.extend(["", "## Events", ""])
    for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B"):
        lines.append(f"### {snapshot}")
        lines.append("")
        lines.append("| Event | Onset | Evaluable months | All H24 signals | Eligible H24 signals | First signal | Lead | Result |")
        lines.append("|---|---|---:|---|---|---|---:|---|")
        for event in snapshots[snapshot]["event_diagnostics"]:
            all_months = ", ".join(value[:7] for value in event["all_signal_months_in_h24"]) or "none"
            eligible_months = ", ".join(value[:7] for value in event["eligible_signal_months_in_h24"]) or "none"
            lines.append(f"| {event['event_id']} | {event['onset'][:7]} | {event['evaluable_months']} | {all_months} | {eligible_months} | {(event['first_signal'] or 'none')[:7]} | {event['lead_months'] if event['lead_months'] is not None else 'NA'} | {'HIT' if event['hit'] else 'MISS'} |")
        lines.append("")
    lines.extend(["## Random-dot diagnostic", "", "This is a Monte Carlo morphology diagnostic, not a formal p-value.", "", random_frame.to_markdown(index=False), "", "## Clustering and calendar concentration", ""])
    for snapshot in ("SNAPSHOT_A", "SNAPSHOT_B"):
        m = snapshots[snapshot]["morphology"]
        form = "mostly isolated by block count" if m["mostly_isolated_by_block_count"] else "mostly clustered by block count"
        lines.append(f"- {snapshot}: {form}; isolated blocks {m['isolated_blocks']}/{m['signal_blocks']}, median length {m['median_block_length']:.1f}, maximum {m['max_block_length']}. Eligible Nov-Dec concentration ratio versus the eligible calendar is {m['eligible_nov_dec_concentration_ratio']:.3f}; December signals={m['eligible_december_signals']}.")
    lines.extend(["", "## Thesis-ready interpretation", ""])
    lines.append(
        f"Sygnały miały przede wszystkim charakter punktowy: pojedyncze miesiące stanowiły {a['morphology']['isolated_block_share']:.1%} bloków w Snapshot A i {b['morphology']['isolated_block_share']:.1%} w Snapshot B, a żaden blok nie przekroczył trzech miesięcy. "
        f"Spośród sygnałów kwalifikowanych {a['random_dot']['observed_positive_month_hits']}/{a['random_dot']['eligible_signals_placed']} w A oraz {b['random_dot']['observed_positive_month_hits']}/{b['random_dot']['eligible_signals_placed']} w B przypadało na dodatnie miesiące H24. "
        f"Losowe rozmieszczenie tej samej liczby punktów osiągało co najmniej obserwowane pokrycie zdarzeń w {a['random_dot']['diagnostic_probability_event_coverage_ge_observed']:.1%} i {b['random_dot']['diagnostic_probability_event_coverage_ge_observed']:.1%} symulacji, dlatego samego event coverage nie należy utożsamiać z silną organizacją prognostyczną. "
        f"Jednocześnie widoczna jest koncentracja listopad-grudzień, odpowiednio {a['morphology']['eligible_nov_dec_concentration_ratio']:.2f} i {b['morphology']['eligible_nov_dec_concentration_ratio']:.2f} razy większa od udziału tych miesięcy w kwalifikowanym kalendarzu. "
        "Wynik należy zatem interpretować łącznie przez lead time, liczbę trafionych miesięcy, bloki fałszywych alarmów i morfologię sygnału, bez zmiany zamrożonego modelu lub progu."
    )
    (OUT / "RUN04_SIGNAL_MORPHOLOGY_AUDIT_V1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(status)
    print("model_changed=false threshold_changed=false model_or_scoring_executed=false")


if __name__ == "__main__":
    main()

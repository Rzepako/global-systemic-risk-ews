"""Print a concise, non-technical presentation of the recorded Run04 results."""

from __future__ import annotations

import csv
import json

from repo_paths import ARTIFACTS_DIR

T = ARTIFACTS_DIR / "run04" / "presentation_tables"

def rows(name):
    with (T / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def line(char="="):
    print(char * 68)

def event_label(event_id):
    return {"EVT_GLB_2007_GFC":"GFC", "EVT_GLB_2010_EURO_DEBT":"Euro Debt", "EVT_GLB_2023_BANK_STRESS":"2023 Bank Stress"}.get(event_id,event_id)

audit=json.loads((ARTIFACTS_DIR/"run04"/"contamination_audit"/"RUN04_FULL_PIPELINE_CONTAMINATION_AUDIT_V1.json").read_text(encoding="utf-8"))
events=rows("run04_event_level_summary_table.csv"); metrics=rows("run04_ml_metrics_compact_table.csv"); morph=rows("run04_alert_morphology_table.csv"); tm=rows("run04_transmission_materialization_summary_table.csv"); claims=rows("run04_claim_ceiling_table.csv")
line(); print("RUN04 GLOBAL EARLY WARNING SYSTEM: FINAL PIPELINE PRESENTATION"); line()
print("\n1. What was frozen?")
print("   Logistic elastic-net watch architecture, market/banking change features,")
print("   top-pair interactions, binary threshold 0.675, severity threshold 0.700,")
print("   coefficient-based attribution and prototype-cosine materialization.")
print("\n2. What was tested chronologically?")
print("   Snapshot A: pre-GFC fit; tests GFC, Euro Debt and 2023 bank stress.")
print("   Snapshot B: post-GFC information update; tests Euro Debt and 2023 bank stress.")
print("\n3. Binary watch layer")
print("   Purpose: rare, low-burden early warnings. Monthly F1 is secondary to event coverage.")
for snap in ("SNAPSHOT_A","SNAPSHOT_B"):
    print(f"   {snap}:")
    for r in [x for x in events if x['snapshot']==snap]:
        hit="hit" if r['binary_watch_hit']=='1' else "miss"; lead=f", lead {r['watch_lead_months']} months" if r['watch_lead_months'] else ""
        print(f"   - {event_label(r['event_id'])}: {hit}{lead}")
print("\n4. Severity alert layer")
print("   Purpose: suppress weaker watch signals and retain only higher-intensity alerts.")
for r in morph:
    print(f"   {r['snapshot']}: watches {r['eligible_watch_months']} -> alerts {r['eligible_alert_months']}; false months {r['false_watch_months']} -> {r['false_alert_months']}; event coverage {float(r['event_coverage_watch']):.3f} -> {float(r['event_coverage_alert']):.3f}")
for snap in ("SNAPSHOT_A","SNAPSHOT_B"):
    for r in [x for x in events if x['snapshot']==snap]:
        hit="hit" if r['severity_alert_hit']=='1' else "miss"; lead=f", lead {r['alert_lead_months']} months" if r['alert_lead_months'] else ""
        print(f"   - {snap} {event_label(r['event_id'])}: alert {hit}{lead}")
print("\n5. Transmission attribution layer")
print("   Purpose: post-hoc explanation, not supervised channel prediction or causal proof.")
for snap in ("SNAPSHOT_A","SNAPSHOT_B"):
    vals=[r['transmission_channel'] for r in tm if r['snapshot']==snap and r['transmission_channel']]
    dominant=max(set(vals),key=vals.count) if vals else 'unresolved'
    print(f"   {snap}: dominant event-level attribution = {dominant}; channels = {', '.join(vals)}")
print("\n6. Materialization prototype-cosine layer")
for snap in ("SNAPSHOT_A","SNAPSHOT_B"):
    print(f"   {snap}:")
    for r in [x for x in tm if x['snapshot']==snap]:
        if not r['materialization_predicted_class']:
            print(f"   - {event_label(r['event_id'])}: not evaluable event-level (no eligible watch)")
            continue
        print(f"   - {event_label(r['event_id'])}: {r['materialization_predicted_class']} (cos market {float(r['cosine_market']):.3f}, institutional {float(r['cosine_institutional']):.3f})")
print("   Caution: only three training prototypes; institutional class has one source event.")
print("\n7. Contamination audit")
status=audit['statuses']['full_pipeline']; print(f"   Full pipeline: {status}")
for layer,value in audit['statuses'].items():
    if layer!='full_pipeline': print(f"   - {layer}: {value}")
print("   OOF supplied architecture/model-selection history and fixed logic only.")
print("   No OOF-derived predictions, contributions or signatures entered Run04 execution.")
print("\n8. Claim ceiling")
for r in claims:
    if r['layer']!='Full pipeline': print(f"   - {r['layer']}: allowed: {r['allowed_claim']} | forbidden: {r['forbidden_claim']}")
print("\n9. Final thesis interpretation")
print("   Run04 is a frozen chronological validation of a previously selected")
print("   architecture. It supports event-level early-warning and interpretability")
print("   claims, but not untouched independent")
print("   external validation or causal channel identification.")
print("\n10. Compact ML metrics appendix")
print("   Monthly F1 is not the central operating objective of this EWS. The system is")
print("   evaluated primarily as a rare event-level warning and alert pipeline with low signal burden.")
print("   layer       snapshot     precision recall  F1     bal.acc MCC    PR-AUC ROC-AUC rate   event recall")
for r in metrics:
    print(f"   {r['layer']:<11} {r['snapshot']:<12} {float(r['precision']):.3f}     {float(r['recall']):.3f}  {float(r['f1']):.3f}  {float(r['balanced_accuracy']):.3f}   {float(r['mcc']):.3f}  {float(r['pr_auc']):.3f}  {float(r['roc_auc']):.3f}   {float(r['signal_or_alert_rate']):.3f}  {float(r['event_recall']):.3f}")
print("   Transmission is attribution, not an ML endpoint. Materialization accuracy is")
print("   not reported because reference classes were not joined to final predictions.")
line()

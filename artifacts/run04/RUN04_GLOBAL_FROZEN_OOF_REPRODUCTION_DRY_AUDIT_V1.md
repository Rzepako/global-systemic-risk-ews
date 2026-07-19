# Run04 global frozen OOF reproduction dry audit v1

Status: **READY_FOR_HUMAN_RUN_AUTHORIZATION**

Dry audit only. No estimator was fitted and no holdout score was generated.

## Checks

- PASS: approved artifact hashes — `"43/43"`
- PASS: feature panel A agrees with frozen source lock — `{"loader_module": "run03_foldsafe_models", "loader_function": "load_features", "snapshot": "A", "profile": "variable_directional_v1"}`
- PASS: target calendar exact reproduction — `"rows=552"`
- PASS: target event accounting — `{"EVT_GLB_1982_LATAM_DEBT": 24, "EVT_GLB_1990_NORDIC_BANKING": 24, "EVT_GLB_1994_TEQUILA": 15, "EVT_GLB_1997_ASIAN": 18, "EVT_GLB_2007_GFC": 24, "EVT_GLB_2010_EURO_DEBT": 10, "EVT_GLB_2023_BANK_STRESS": 14}`
- PASS: feature panel shape and market_banking columns — `{"shape": [732, 108], "columns": ["v01_change_risk_mean", "v02_change_risk_mean", "v03_change_risk_mean", "v04_change_risk_mean", "v05_change_risk_mean", "v06_change_risk_mean", "v07_change_risk_mean", "v09_change_risk_mean", "v11_change_risk_mean", "v12_change_risk_mean"]}`
- PASS: approved execution components — `"rows=12"`
- PASS: predictive feature denylist — `[]`
- PASS: SNAPSHOT_A design matrix construction without fit — `{"train_shape": [115, 6], "score_shape": [245, 6], "top4": ["v12_change_risk_mean", "v05_change_risk_mean", "v01_change_risk_mean", "v04_change_risk_mean"], "class_counts": {"1": 76, "0": 39}}`
- PASS: SNAPSHOT_A holdout labels absent from fit/preprocessing/CDF — `{"fit_positive_event_ids": ["EVT_GLB_1982_LATAM_DEBT", "EVT_GLB_1990_NORDIC_BANKING", "EVT_GLB_1994_TEQUILA", "EVT_GLB_1997_ASIAN"], "test_events": ["EVT_GLB_2007_GFC", "EVT_GLB_2010_EURO_DEBT", "EVT_GLB_2023_BANK_STRESS"]}`
- PASS: SNAPSHOT_B design matrix construction without fit — `{"train_shape": [163, 6], "score_shape": [221, 6], "top4": ["v12_change_risk_mean", "v05_change_risk_mean", "v04_change_risk_mean", "v11_change_risk_mean"], "class_counts": {"1": 100, "0": 63}}`
- PASS: SNAPSHOT_B holdout labels absent from fit/preprocessing/CDF — `{"fit_positive_event_ids": ["EVT_GLB_1982_LATAM_DEBT", "EVT_GLB_1990_NORDIC_BANKING", "EVT_GLB_1994_TEQUILA", "EVT_GLB_1997_ASIAN", "EVT_GLB_2007_GFC"], "test_events": ["EVT_GLB_2010_EURO_DEBT", "EVT_GLB_2023_BANK_STRESS"]}`
- PASS: selected OOF export metadata reproduction — `{"oof_top01_6d70362b75859e50.csv": {"rows": 192, "score_names": ["ablogit_market_banking_change_mean_top_pairs_k4_elasticnet_C0.1_r0.8"], "sha256": "7feafa97236c4abe688067b2e5fea391a67d6066f22231be9fcf5260a7e3b408"}, "oof_top02_53ffb468c62263ef.csv": {"rows": 192, "score_names": ["ablogit_market_banking_change_mean_top_pairs_k4_elasticnet_C0.1_r0.8"], "sha256": "01c8cce786bf2ffabc447e46a92be950a7ee751d79ce1687098bc2ca1d731741"}}`

## Execution gate

Future score-once command: `python run04_global_frozen_oof_exact_runner_v1.py --mode execute-score-once --authorization "AKCEPTUJE RUN04 GLOBAL FROZEN OOF SCORE-ONCE V1"`

This command has not been executed.

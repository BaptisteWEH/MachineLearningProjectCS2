# Team Contributions and Module Ownership

**Project:** Counter-Strike 2 — Round-Win Prediction and Model Explainability  
**Course:** ESILV A4 · Machine Learning (2026) · Data & AI major  
**Team:** Timothée Soulez Barselo, Baptiste Wehry and Alexandre Flavigny

This document records responsibility for the **files and experiments actually present** in the repository. Module ownership identifies the principal point of contact, not exclusive authorship of every line; model review, AI audits, reporting and integration also involved shared contributions. All team members should understand the methodological decisions and limitations they present.

## Technical ownership

| Module | Primary owner | Implemented work | Current files |
|---|---|---|---|
| **M1 — Data ingestion, EDA and anti-leakage** | **Timothée Soulez Barselo** | Multi-map and Mirage exploratory analysis; sentinel/missing-value and zero-padded-player investigations; train/validation/test split and schema checking; reusable Parquet loaders; `GroupKFold` utilities grouped by match. | [`notebooks/01_ingestion_eda.ipynb`](../notebooks/01_ingestion_eda.ipynb), [`src/data.py`](../src/data.py) |
| **M2 — Feature preprocessing and tabular baselines** | **Baptiste Wehry** | Leakage-aware preprocessing with training-fitted `Pipeline`; categorical treatment of `ct_buy`/`t_buy` and missing code `-1`; constant, Logistic Regression and Random Forest baselines; Log-Loss/Brier/ROC-AUC and calibration checks; documented training-size comparability issue; subsequent team-verified full-training correction. | [`notebooks/02_features_baseline.ipynb`](../notebooks/02_features_baseline.ipynb) |
| **M3 — Advanced models and explainability** | **Alexandre Flavigny** | Engineered temporal/round-history features; LightGBM and grouped `GridSearchCV`; 28-feature controlled comparison; full-round GRU sequence modeling; fixed-weight LightGBM–GRU probability blend. Separate tactical modeling and SHAP analysis of site-pressure, round-win and upcoming plant predictions. | [`notebooks/03_advanced_models.ipynb`](../notebooks/03_advanced_models.ipynb), [`notebooks/04_final_analysis_contract_ready.ipynb`](../notebooks/04_final_analysis_contract_ready.ipynb) |

## Contributions and verifiable results by student

### Timothée Soulez Barselo — M1

- Developed and reviewed the data-ingestion/EDA work covering seven CS2RB maps with a Mirage deep dive.
- Contributed [`src/data.py`](../src/data.py): shared feature contract (28 team aggregates, 100 player-slot variables, one context column, seven excluded columns), per-map data-loading utilities, and verification of the **existing** chronological 70/15/15 match-disjoint partitions.
- Added `GroupKFold` checks based on `match_id` and explicit checks for feature schema, split coverage, data sentinel values and dead-player zero padding.
- Recorded the categorical-code, dead-player and `round_num` contract issues in `AI_AUDIT.md` **Entries #1, #2 and #5**; contributed critical prompt-log entries **#1, #2, #3 and #6**.
- Participated in project scoping and Week 1 specification/governance assembly, as documented in the project logs.

### Baptiste Wehry — M2

- Set up the project repository and early governance structure, including data exclusions in `.gitignore`.
- Implemented the 28-feature constant-probability, Logistic Regression and Random Forest baselines, with fitting restricted to the training partition and comparison on the frozen Mirage validation partition.
- Identified and documented the original **200,000-snapshot training cap** and inconsistent Log-Loss clipping. The corrections were applied and the full-data notebook was then executed and checked by Alexandre on behalf of the team; the saved run contains **558,888 training snapshots / 1,574 training matches** and **120,535 validation snapshots / 336 validation matches**.
- The team verified full-training validation Log-Loss of **0.4571 (Logistic Regression)** and **0.4573 (Random Forest)**; the initial finding and subsequent correction are recorded in `AI_AUDIT.md` **Entry #3** and the critical review in `PROMPT_LOG.md` **Entry #4**.
- Wrote the Week 2 report ([`report/Week2_Report/`](../report/Week2_Report/)) and the Week 3 report ([`report/Week3_Report/`](../report/Week3_Report/)), with every number traced to the executed notebooks 01–03; both AI-assisted drafts are disclosed in `PROMPT_LOG.md` Entry #4 (§5, §6). The small baseline difference is not claimed statistically significant.
- Organised the submission layout (one folder per weekly report, final report PDF at `report/Report_Group_DIA3.pdf` as required by the Moodle structure) and reconciled the governance files with the repository (`round_num` ablation status, references to removed notebooks).

### Alexandre Flavigny — M3

- Contributed to exploratory analysis and visualization during early project work, as recorded in the original team-contributions document.
- Implemented or integrated Notebook 03's tabular advanced-model experiments: LightGBM variants with current state, previous-round score and within-round history; train-only match-grouped `GridSearchCV`; controlled algorithm/feature/tuning comparisons; full-round GRUs; and a **fixed 50/50 LightGBM–GRU probability ensemble**.
- Developed or integrated the earlier tactical site-pressure/momentum analysis and Notebook 04's **SHAP feature attribution**, confident-error inspection and error breakdowns for round-win and 30-second bomb-plant predictions.
- Centralized the team/context feature schema in the tactical notebook branch and documented the duplicated-schema issue in `AI_AUDIT.md` **Entry #4** and `PROMPT_LOG.md` **Entry #5**. Executed and checked the corrected full-training M2 baseline on the team’s behalf.
- **Evidence boundary:** Notebook 03 now has **21/21 executed code cells** on the official train/validation partitions. Its 50/50 LightGBM–GRU blend reaches **0.44469 validation Log-Loss**, but the gain over LightGBM is not statistically established (match-bootstrap interval includes zero). Notebook 04's archived tactical **test** values are not test results for the new GRU or ensemble.

## Distinction between the two advanced-model branches

**Notebook 03 (`03_advanced_models.ipynb`)** investigates how earlier round history affects CT-win prediction. It contains grouped hyperparameter tuning, the advanced recurrent model and the heterogeneous model blend. The new controlled comparisons and ensemble experiments have **saved, executed validation results**. The GridSearchCV selected the existing LightGBM parameters; the standalone GRU did not outperform the current-state LightGBM; the equal blend had the lowest observed validation Log-Loss but an uncertainty interval including zero.

**Notebook 04 (`04_final_analysis_contract_ready.ipynb`)** interprets a **separate, earlier tactical LightGBM branch**. It uses site-pressure and short-term momentum predictors and evaluates CT-round win and future plant labels. Its saved SHAP output and archived tactical-branch test metrics are **not** evaluations of the updated Notebook 03 models.

Maintaining this separation prevents accidentally attributing the archived test numbers to different methods or claiming the new ensemble was tested when it was not.

## Shared scientific and governance responsibilities

- **Data leakage:** The dataset's chronological match-separated split remains frozen. Identifiers, `label_ct` and post-round `win_reason` must not enter the input matrix. Prior snapshots may be used as history; future snapshots must not.
- **Validation vs test:** Model and hyperparameter selection happens in training cross-validation and/or validation. A held-out test set is for the frozen final evaluation, not further tuning.
- **Comparability:** Separate the effect of *algorithm*, *feature set*, *training-set size* and *hyperparameter tuning* before attributing an observed improvement to any one component.
- **Uncertainty:** Correlated snapshots mean confidence intervals and bootstrap comparisons should be grouped by match rather than treating every state as independent.
- **Responsible AI use:** Human review and corrections are documented in [`PROMPT_LOG.md`](PROMPT_LOG.md) and [`AI_AUDIT.md`](AI_AUDIT.md). Record the actual origin of AI-generated assistance; do not reconstruct unverifiable prompts or invent numerical results.
- **Reporting:** Cite the CS2RB dataset and source code, preserve links to executed evidence, and complete the paper-matched state-of-the-art benchmark before claiming a SOTA comparison.

## Status at documentation update — 11 December 2026

| Deliverable | Current evidence |
|---|---|
| Notebook 01 — Data/EDA | **35 of 35 code cells executed**, with saved outputs and no notebook error outputs. |
| Notebook 02 — Full-training baselines | **15 of 15 code cells executed**, with saved outputs and no notebook error outputs. |
| Notebook 03 — Advanced-model extensions | **21 of 21 code cells executed**, no saved Python errors; all new development experiments and bootstrap outputs available. |
| Notebook 04 — Tactical SHAP | **14 of 14 code cells executed**; archived frozen test table is from the earlier tactical branch. |
| State-of-the-art benchmark | Published full-scale Mirage **test** scores verified from Bishop's Table 2: XGBoost 0.4488 ± 0.0003; Set Transformer 0.4486 ± 0.0005. The archived tactical LightGBM score is 0.44877 on the test partition (one run); comparison remains **descriptive** because feature/model/seed protocols differ. The new GRU ensemble is validation-only. |
| Reports | Week 1 specification (3 pages), Week 2 and Week 3 reports (4 pages each), final report `report/Report_Group_DIA3.pdf` (12 pages, LaTeX source in `report/Week4_Final_Report/`) and the oral-defence slides `report/Week4_Final_Report/CS2_Mirage_Presentation.pptx`. |

This record is based on the saved notebook outputs reviewed on 11 December 2026. Read `README.md` for the paper's exact source values and metric distinctions. The PyTorch build used for the GRU run is pinned in `requirements.txt` (`torch==2.14.1+cu130`); a full clean-environment reinstallation has not been re-verified.

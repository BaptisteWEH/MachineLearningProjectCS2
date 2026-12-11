# Week 1 Project Specification — ML-2026

**ESILV A4 — Data and AI Major**

---

## 1. Project Title

**Real-Time Round-Win Probability Prediction and Tactical Explainability ("Coach Mode") in Counter-Strike 2**

---

## 2. Team Members

- **Timothée Soulez Barselo** — Data and AI (`timothee.barselo@edu.devinci.fr`)
- **Baptiste Wehry** — Data and AI (`baptiste.wehry@edu.devinci.fr`)
- **Alexandre Flavigny** — Data and AI (`alexandre.flavigny@edu.devinci.fr`)

---

## 3. Context and Motivation

**Domain Primer (CS2 Rules):** *Counter-Strike 2* (CS2) is a 5-versus-5 tactical first-person shooter played over short, independent rounds (first team to 13 rounds wins; sides switch after 12). Counter-Terrorists (**CT**, defenders) guard two objective zones (**Bombsite A** and **Bombsite B**) against Terrorists (**T**, attackers) carrying a C4 explosive. Each round opens with a brief **freeze-time** buy phase (starting from a low-budget **pistol round** each half) followed by a **115 s** live timer; if T plants the bomb on Site A or B, a **40 s** detonation timer replaces the clock and CTs must retake and **defuse** it. CTs win by eliminating all Ts before a plant, defusing the bomb, or letting the 115 s timer expire; Ts win by eliminating all CTs or detonating the bomb.

**Motivation & Link to Data & AI:** Every kill, bomb plant, or site rotation rapidly alters round outcomes, yet coaches and broadcast analysts lack a standardized probability scale to quantify the tactical impact of in-round events. Unlike physical sports, CS2 produces rich, structured game-state telemetry. This project directly connects to the **Data & AI** major by combining large-scale tabular data engineering (~4.77M states), probabilistic classification and calibration, strict anti-leakage validation, and Explainable AI (**SHAP**) to turn raw telemetry into an actionable "Coach Mode" diagnostic tool.

---

## 4. Problem Statement

Raw win-probability curves alone have limited operational utility unless they are both **well-calibrated** and **interpretable** without leaking future match or round information. Our central research question is:

> *To what extent can supervised machine learning models trained on mid-round CS2 telemetry estimate well-calibrated, real-time CT round-win probabilities $\hat{P}(y=1 \mid x_t)$ under strict chronological match-level splits, and how effectively can post-hoc SHAP attributions quantify the tactical drivers of instantaneous Win Probability Swings?*

We will also investigate whether incorporating information from previous game states improves prediction compared with using the current state alone.

---

## 5. Project Objectives

1. **Leak-Free Engineering Pipeline:** Implement reproducible, RAM-safe ingestion and preprocessing on CS2RB v1.0 strictly honoring frozen chronological match-level partitions and zero-leakage pipelines.
2. **Beat Baselines & Benchmark SOTA:** Outperform our Logistic Regression and Random Forest baselines on test Log-Loss using tuned gradient-boosted trees (LightGBM/XGBoost) and one literature-backed advanced model (e.g., MLP or permutation-invariant Deep Sets), benchmarking against CS2RB v1.0 reference test Log-Loss (**0.445–0.461** across the 7 maps; e.g., Mirage: `0.4488` XGBoost, `0.4486` Set Transformer).
3. **Probability Calibration:** Achieve well-calibrated probabilities tracked via **Brier Score** (CS2RB ensemble reference: `0.1496–0.1566`) and 10-bin **Expected Calibration Error (ECE)** (reference: `0.0065–0.0164`), alongside **ROC-AUC** (reference: `0.849–0.864`).
4. **SHAP "Coach Mode":** Rather than training an ungrounded recommendation model without ground truth, apply TreeSHAP/SHAP on our best calibrated model to decompose state-to-state *Win Probability Swings* ($\Delta \hat{p}_t = \hat{p}_t - \hat{p}_{t-1}$) into concrete tactical feature contributions (player advantage, HP, economy, bomb timer, positioning).

---

## 6. Dataset Description

**Source, License & Volumetry:** We use **CS2RB v1.0** (*Counter-Strike 2 Round-Win Benchmark*, William Bishop, September 2026), archived on Zenodo ([`doi:10.5281/zenodo.22970589`](https://doi.org/10.5281/zenodo.22970589), **CC BY 4.0**) with reference code on GitHub ([`williambishop-research/cs2rb`](https://github.com/williambishop-research/cs2rb), MIT license). It comprises **4,768,984 live states**, **273,053 rounds**, **12,742 map recordings**, and **5,725 professional matches** (22 Jan – 18 Aug 2026) across **7 competitive maps**:
- Dust2: 980,813 states / 55,245 rounds
- Mirage: 799,712 states / 47,837 rounds
- Nuke: 767,221 states / 44,797 rounds
- Ancient: 738,019 states / 45,185 rounds
- Inferno: 628,740 states / 33,361 rounds
- Anubis: 435,812 states / 24,315 rounds
- Overpass: 418,667 states / 22,313 rounds

Total compressed Parquet size is ~1.36 GB across 136 columns.

**Feature Families & Target:** Target `label_ct` $\in \{0,1\}$ indicates whether CT wins the round (round-level CT win rate ranges from 48.3% on Anubis to 55.8% on Overpass; 54.0% on Mirage). Each snapshot provides:
- **28 Team-Level Aggregates:** Living players and total HP per side (`ct/t_alive`, `ct/t_hp`); elapsed time, bomb planted flag, plant site (`site_a/b`), time since plant; freeze-end equipment value (`ct/t_equip`), buy class (`ct/t_buy`), pistol flag (`is_pistol`); min/mean distances to Sites A/B (using training-only bombsite centers), on-site counts, and horizontal/vertical spread.
- **10 Individual-Player Token Slots (5 per side, `p0_*`–`p9_*`):** Side, 3D coordinates ($x, y, z$), view yaw ($\cos/\sin$), normalized HP ($[0,1]$), alive flag, and trailing horizontal velocity ($v_x, v_y$). No persistent player IDs are included.

**Causal Eligibility Filtering & Verified EDA Findings (`notebooks/01_ingestion_eda.ipynb`):** CS2RB removes **328,264** post-decision/invalid states (**6.4%**) using strictly tick-local rules (0 CT alive; 0 T alive without plant; $\ge 40\text{ s}$ post-plant; $\ge 115\text{ s}$ without plant; $>5$ living entities; unobserved freeze-end). Our Week 1 EDA across all 7 maps and Mirage deep dive surfaced three critical data-quality findings:
- **Sentinel Code in Buy Class:** `ct_buy` and `t_buy` contain integer code `-1` in exactly **0.63%** of round-weighted Mirage states on both sides, matching the exact **0.63%** `NaN` rate in `ct_equip`/`t_equip`. Thus `-1` is a missing-economy sentinel (not a numeric tier), while code `0` (8.80% on both sides) matches `is_pistol` ($\approx 0.09$).
- **Structural Missingness:** On Mirage, `t_min_dA/B` and `t_mean_dA/B` are missing in **1.83%** of states—structurally expected when `t_alive == 0` post-plant.
- **Zero-Padded Dead Slots:** `p0_alive..p9_alive` averages 0.79 (~21% dead slots). Dead slots zero-pad spatial/kinematic coordinates, which distorts map averages and violates $\cos^2 + \sin^2 = 1$ unless filtered to `alive == 1` (while retaining dead slots for `hp`, `side`, `alive`).

**Methodological Rejection of External Dataset Merging:** We explicitly rejected merging CS2RB with external round-economy or historical team Elo datasets for two reasons: (1) **no reliable join keys**, as CS2RB strips team/player identifiers by design, and (2) **severe temporal leakage risk** from future or tournament-level aggregates. CS2RB is already self-sufficient with built-in freeze-end economy features.

**Concrete Limitations:** (1) ~5 s sampling interval misses sub-5 s events and lags observed plant/kill times; (2) omits weapons, grenades/utility, post-freeze money, and audio; (3) eligibility rules cannot detect bomb defusals, leaving ~0.72% (~0.7%) residual post-defusal states (median 2.9 s); (4) uneven monthly coverage across Jan–Aug 2026 (peaking in March; Overpass test ends 3 Jul 2026); (5) loading all 7 maps (136 columns) simultaneously strains standard RAM, requiring per-map or chunked processing.

---

## 7. Machine Learning Task

Live round-win prediction is formulated as **supervised binary classification** with probabilistic output. Given live state features $x_t \in \mathbb{R}^d$ at timestamp $t$ and final round outcome $y \in \{0,1\}$ ($1 = \text{CT win}$), we estimate calibrated conditional probabilities $\hat{p}_t = \hat{P}(y = 1 \mid x_t) \in [0, 1]$. Identifiers (`demo_id`, `match_id`, `tick`, `fe_tick`) and post-round metadata (`win_reason`) are strictly excluded from $x_t$. The current round number `round_num` is kept as a **match-context feature**: it is known live at time $t$ (pistol/anti-eco rounds, score momentum, match point) and, being bounded and shared by all matches, it cannot identify or memorize a match.

---

## 8. Baseline Strategy

Before advancing to gradient boosting or set neural networks, we will implement two complementary baselines per map (starting on Mirage) on the **28 team-level aggregate features**:
1. **L2-Regularized Logistic Regression:** Simple, fast, reproducible linear reference that naturally yields well-calibrated baseline probabilities and interpretable feature weights.
2. **Random Forest Classifier (regularized depth):** Non-linear tabular baseline to test whether interactions identified in EDA (e.g., `planted` $\times$ `alive_adv` $\times$ `time_since_plant`) yield immediate Log-Loss gains over a linear boundary.

**Preprocessing Contract:** Inside a scikit-learn `ColumnTransformer`/`Pipeline`, we will treat `ct_buy` and `t_buy` as **categorical variables** via One-Hot Encoding with `-1` as an explicit `unknown` category (preventing linear models from ordering `-1` below pistol rounds), impute structural NaNs (`ct/t_equip`, `t_*_dA/B`) with training-fold statistics plus missingness indicators, and standardize numeric features for Logistic Regression.

---

## 9. Evaluation Strategy

**Metrics:** Standard accuracy ignores probability confidence and is insufficient for tactical analytics. We evaluate using:
- **Log-Loss (Primary):** Natural-log binary cross-entropy with predictions clipped to $[10^{-6}, 1 - 10^{-6}]$, matching the official CS2RB protocol. We report state-weighted Log-Loss (primary) and round-weighted Log-Loss as a sensitivity check.
- **Brier Score & 10-Bin ECE:** Strictly proper squared-error calibration metric and binned reliability error, essential to trust SHAP *Win Probability Swings*.
- **ROC-AUC:** Threshold-independent discrimination between CT-winning and T-winning states.

**Strict Anti-Leakage Protocol:**
- **Forbidden Practices:** Random row-level splits (`train_test_split` on states, which leak correlated 5 s snapshots from the same round/match), whole-round feature averages, and post-round columns (`win_reason`).
- **Frozen Chronological Match Splits:** We strictly follow CS2RB's per-map chronological **70% / 15% / 15%** train/validation/test split (`data/splits.parquet`), keeping all states of a `match_id` in a single partition with every test match strictly later than training and validation matches.
- **Grouped Cross-Validation & Pipeline Isolation:** Hyperparameter tuning and feature selection on the training set use **`GroupKFold` by `match_id`**. Every imputer, scaler, encoder, and selector is fitted exclusively on training folds inside a scikit-learn `Pipeline`. Any development subsampling is performed by **complete matches**, never random rows.

---

## 10. Initial Work Plan

Code ownership is partitioned into three independent modules (tracked in `ai_governance/CONTRIBUTIONS.md`):

| Module | Owner | Technical Scope | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **M1: Data & Anti-Leakage** | Timothée Soulez Barselo | RAM-safe per-map ingestion, EDA, missingness/sentinel audit, match-level splits & `GroupKFold` (`random_state=42`). | `notebooks/01_ingestion_eda.ipynb`, verified splits. |
| **M2: Features & Baselines** | Baptiste Wehry | Domain features (alive/HP/equip diffs, bomb/time interactions), leak-free `Pipeline`, LogReg & RF baselines, AutoML v0.1. | `notebooks/02_features_baselines.ipynb`, baseline table. |
| **M3: Advanced Models & SHAP** | Alexandre Flavigny | LightGBM/XGBoost + 1 literature-backed model (MLP/Deep Sets), calibration (Brier/ECE), SHAP "Coach Mode". | `notebooks/03_models_shap.ipynb`, calibration & SHAP plots. |

**Four-Week Milestone Schedule:**
- **Week 1 (15%):** Topic scoping, CS2RB audit, 7-map + Mirage EDA, repo & AI governance setup, Week 1 Specification.
- **Week 2 (25%):** Leak-free preprocessing `Pipeline`, engineered aggregate features, Logistic Regression & Random Forest baselines on Mirage and multi-map validation.
- **Week 3 (30%):** Tuned LightGBM/XGBoost + literature-backed model (MLP/Deep Sets), feature selection, probability calibration, error/slice analysis (pre- vs. post-plant, late rounds).
- **Week 4 (30%):** Final held-out chronological test evaluation, SHAP "Coach Mode" round-review case studies, final LaTeX report, governance audit completion, and oral defense.

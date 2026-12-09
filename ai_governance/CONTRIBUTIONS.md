# Team Contributions & Module Ownership (`CONTRIBUTIONS.md`)

**Project:** Real-Time Round-Win Probability Prediction and Tactical Explainability ("Coach Mode") in Counter-Strike 2  
**Program:** ESILV A4 — Data and AI Major  

> **Governance Rule:** Each student owns one independent technical module and must be able to justify all design choices and code in their module during the 3-minute individual defense.

## Module Ownership Matrix

| Module | Owner | Technical Scope | Main Files |
| :--- | :--- | :--- | :--- |
| **1. Data & Anti-Leakage** | Timothée Soulez Barselo | Memory-efficient per-map Parquet ingestion, 7-map & Mirage EDA, missing values/sentinel audit, match-level splits (`GroupKFold` on `match_id`, chronological 70/15/15). | `notebooks/01_ingestion_eda.ipynb` |
| **2. Features & Baselines** | Baptiste Wehry | Domain feature engineering (economy differential, man advantage, bomb/time interactions), leakage-free `scikit-learn` `Pipeline` (One-Hot Encoding `ct_buy`/`t_buy` with `-1` as `unknown`), baselines (Logistic Regression, Random Forest), AutoML v0.1. | `notebooks/02_features_baselines.ipynb` |
| **3. Advanced Models & SHAP** | Alexandre Flavigny | Advanced models (LightGBM/XGBoost + 1 literature-backed model such as MLP/Deep Sets), probability calibration (Brier/ECE), SHAP "Coach Mode" *Win Probability Swing* analysis. | `notebooks/03_models_shap.ipynb` |

**Shared rules:** fixed random seed (`random_state=42`), relative paths only, all preprocessing fitted on the training partition only.

## Team Roster

| Student Name | Assigned Module | Week 1 Contributions |
| :--- | :--- | :--- |
| **Timothée Soulez Barselo** | Module 1 — Data & Anti-Leakage | Week 1 scoping synthesis, EDA statistical & geometric audit (`AI_AUDIT.md` Entries #1–#2), governance setup. |
| **Baptiste Wehry** | Module 2 — Features & Baselines | Repository initialization (`MachineLearningProjectCS2`), `.gitignore` & data exclusion setup, `CONTRIBUTIONS.md` & `AI_AUDIT.md` integration. |
| **Alexandre Flavigny** | Module 3 — Advanced Models & SHAP | 7-map & Mirage exploratory data analysis (`notebooks/01_ingestion_eda.ipynb`), radar heatmaps & summary figures. |

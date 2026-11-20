# Contributions

Team of 3 students. The pipeline is split into 3 modules, one owner per module.

| Module | Owner | Scope | Main files |
|---|---|---|---|
| 1. Data & Anti-Leakage | Timothee Barselo | Memory-efficient ingestion, EDA, missing values and outliers, match-level splits (GroupKFold on `match_id`, chronological 70/15/15) | `notebooks/01_ingestion_eda.ipynb` |

| Module | Owner | Scope | Main files |
|---|---|---|---|
| 2. Features & Baselines | Wehry Baptiste | Domain feature engineering (economy differential, man advantage, bomb/time), leakage-free scikit-learn pipeline, baselines (Logistic Regression, Random Forest), AutoML v0.1 | `notebooks/02_features_baselines.ipynb` |

| Module | Owner | Scope | Main files |
|---|---|---|---|
| 3. Advanced Models & SHAP | Alexandre Flavigny | LightGBM / XGBoost, one out-of-course model backed by a paper, probability calibration, SHAP analysis ("Coach Mode") | `notebooks/03_models_shap.ipynb` |

**Shared rules:** fixed random seed (`random_state=42`), relative paths only, all preprocessing fitted on the training partition only.

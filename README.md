# Counter-Strike 2 — Round-Win Prediction and Model Explainability

**ESILV A4 · Machine Learning Project (2026) · Data & AI major**

This repository studies whether machine-learning models can estimate the probability that the **Counter-Terrorist (CT) side will win a round** from an observed *Counter-Strike 2* (CS2) game state. A complementary tactical experiment predicts whether the bomb will be planted at a specified site within the next **30 seconds**.

The work uses **historical professional-match snapshots**, not a deployed live-game service. We investigate tabular baselines, gradient-boosted trees, round-history features, a gated recurrent unit (GRU), simple model blending, and SHAP explanations. Our main objective is reliable probability estimation—not merely classifying the winner correctly.

## Data and evaluation protocol

- **Source:** [CS2RB v1.0, William Bishop](https://doi.org/10.5281/zenodo.22970589) ([reference repository](https://github.com/williambishop-research/cs2rb)). The original dataset covers seven competitive maps. Most modeling experiments here focus on **Mirage**.
- **Main label:** `label_ct = 1` if CT wins the round and `0` otherwise. Each round generates multiple time-ordered observations with the same eventual outcome.
- **Partitions:** Use the dataset's existing chronological **70% training / 15% validation / 15% test** division, separated by match within each map. Never randomly assign snapshots from the same match to different partitions.
- **Tuning:** `GroupKFold` or `GroupShuffleSplit` grouped by `match_id`, **within the training partition**. Preprocessing parameters are estimated from training data only.
- **Feature availability:** Exclude the target, `win_reason` and quasi-identifiers from predictors. A round's current number, current bomb state and earlier observed states may be used where explicitly documented; future observations may not.
- **Primary metric:** snapshot-level **Log-Loss** (lower is better). We also report Brier Score and ROC-AUC; plant-event experiments additionally report average precision, precision and recall. Round-weighted analyses are explicitly labelled rather than mixed with snapshot-weighted scores.

The shared data contract and split-verification functions are in [`src/data.py`](src/data.py). **Not every notebook uses exactly the same features or models**; those distinctions are part of the experimental design.

## Repository structure

```text
MachineLearningProjectCS2/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   └── data.py
├── notebooks/
│   ├── 01_ingestion_eda.ipynb
│   ├── 02_features_baseline.ipynb
│   ├── 03_advanced_models.ipynb
│   └── 04_final_analysis_contract_ready.ipynb
├── report/
│   ├── Week1_Specification.md
│   ├── Week1_Specification.tex
│   └── Week2_Report/
└── ai_governance/
    ├── CONTRIBUTIONS.md
    ├── PROMPT_LOG.md
    └── AI_AUDIT.md
```

Large Parquet data files, generated CSVs, model checkpoints and local `outputs/` are not included in the repository. See `.gitignore` and the notebook setup cells for data access.

## Notebooks

| Notebook | Question and implementation | Evidence status |
|---|---|---|
| [`01_ingestion_eda.ipynb`](notebooks/01_ingestion_eda.ipynb) | Seven-map overview; Mirage data quality, missing/sentinel values, player-state and positional analysis; shared schema and grouped split checks. | EDA outputs saved. Some appended anti-leakage verification cells do not have saved execution outputs in the committed notebook; their results were separately documented in the governance log. |
| [`02_features_baseline.ipynb`](notebooks/02_features_baseline.ipynb) | Constant probability, Logistic Regression and Random Forest using the **same 28 team-level features**. Training-only imputation/standardization and categorical buy-code encoding. | **15/15 code cells executed** on the full Mirage training partition; saved validation results. |
| [`03_advanced_models.ipynb`](notebooks/03_advanced_models.ipynb) | Round-history score and momentum features; LightGBM with grouped `GridSearchCV`; controlled 28-feature versus expanded-feature comparisons; GRU sequence models; an equal-weight LightGBM–GRU probability blend. | **8/20 code cells have saved execution results** in the version reviewed on 10 December 2026. Newly added comparison/tuning/GRU/blend results are **not yet verified**; execute the full notebook before reporting their scores. |
| [`04_final_analysis_contract_ready.ipynb`](notebooks/04_final_analysis_contract_ready.ipynb) | **Separate tactical LightGBM branch:** site pressure, short-term trends, CT-win and 30-second plant predictions, SHAP importance, confident errors and error breakdowns. | **14/14 code cells executed**. Its archived test table belongs to the **earlier tactical models**, **not** to the updated Notebook 03 GRU, tuning or blending experiments. |

### Confirmed full-training baseline results (Notebook 02)

| Model | Mirage validation Log-Loss ↓ | Brier ↓ | ROC-AUC ↑ |
|---|---:|---:|---:|
| Constant probability | 0.6924 | 0.2496 | 0.5000 |
| Logistic Regression | **0.4571** | 0.1539 | 0.8546 |
| Random Forest | 0.4573 | **0.1538** | **0.8573** |

These scores use **558,888 training snapshots from 1,574 matches** and **120,535 validation snapshots from 336 different matches**. The previously reported 200,000-snapshot baseline is a historical development experiment; see [`AI_AUDIT.md`](ai_governance/AI_AUDIT.md), Entry #3. The difference between the two learned baselines is small and should not be portrayed as statistically conclusive.

### Two distinct advanced-model branches

**Notebook 03 — Round-history experiments.** The current repository notebook compares current-state LightGBM against additional score/history features, uses a training-only grouped hyperparameter search, investigates GRU models over earlier snapshots, and constructs a **fixed 50/50 probability average** of LightGBM and GRU. A controlled comparison uses the same 28 features and complete training matches for Logistic Regression, Random Forest and LightGBM. **Its newly added cells must be executed before any new result is claimed.**

**Notebook 04 — Tactical explanations.** This notebook explains the earlier site-pressure/momentum LightGBM models using SHAP and examines prediction errors. Its saved validation predictions and separately archived frozen-test results do not evaluate the new Notebook 03 models. SHAP describes the fitted models' feature contributions; it is **not a causal explanation** or a demonstrated real-time coaching system.

The original tactical test-run evidence is retained in the team's shared materials. The final-test code was subsequently disabled in the maintained notebook to avoid inadvertently repeating a held-out evaluation. **Do not tune or select a new model from previously viewed test scores.**

## Reproducing the analyses

1. Obtain CS2RB data from the [dataset DOI](https://doi.org/10.5281/zenodo.22970589) and place the required files in the repository-root layout:

   ```text
   data/
   ├── states/de_mirage.parquet   # plus other maps for Notebook 01
   ├── splits.parquet
   ├── rounds.parquet
   └── matches.parquet
   ```

2. Install the project's pinned dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

   **Note:** Notebook 03 also imports **PyTorch** (`torch`), which is **not listed** in the current `requirements.txt`. Use a Colab environment with PyTorch available, or install a compatible PyTorch build separately. This dependency should be pinned before final reproducibility sign-off.

3. Open the notebooks in their numeric order, using the setup cell to locate the repository/data root. Some notebooks provide Google Colab / shared-Drive fallbacks. For GRU training, a GPU is helpful but not mandatory.
4. Review saved outputs and re-run changed cells when code has been updated. Reproduce the final-test branch **only** with the established frozen configurations and without further selection on test results.

**Important distinction:** The chronological held-out test is a **one-time final evaluation**, whereas the training-only GroupKFold search and validation comparisons are development experiments. New Notebook 03 experiments do **not** inherit the older tactical-branch test metrics.

## Current limitations and remaining work

- The newest Notebook 03 controlled comparisons, GridSearchCV results, GRU runs and model blend still require a complete executed run and review.
- A rigorous **state-of-the-art benchmark against CS2RB** must match the original paper's feature set, target, split and metric; different configurations are not directly interchangeable.
- The current `README.md` documents the code's measured capabilities, not a finished production application. The original project's planned 10-bin expected calibration error (ECE) and feature-level attribution of *win-probability swings* should not be claimed as completed merely because Brier, reliability plots and SHAP feature importance exist.
- Snapshot observations are correlated within rounds and matches; uncertainty analyses should resample at match level rather than treating every snapshot as independent.
- Approximate bombsite proximity ignores walls, visibility, utility usage and true tactical site control. A predicted near-term bomb plant is not a direct site-take label.
- Pin PyTorch and confirm end-to-end execution in a clean environment before final submission.

## Team and responsible AI usage

| Responsibility | Student |
|---|---|
| Data ingestion, EDA and leakage controls | Timothée Soulez Barselo |
| Tabular preprocessing and baseline models | Baptiste Wehry |
| Advanced round-history models, tactical models and explainability | Alexandre Flavigny |

See [`ai_governance/CONTRIBUTIONS.md`](ai_governance/CONTRIBUTIONS.md) for precise file ownership and shared work. AI-assisted development, critical prompts, identified flaws and corrections are disclosed in [`PROMPT_LOG.md`](ai_governance/PROMPT_LOG.md) and [`AI_AUDIT.md`](ai_governance/AI_AUDIT.md). Results presented as measured must be supported by saved executed outputs or another reproducible artifact.

## Reference

William Bishop, **CS2RB v1.0**: [dataset and accompanying research materials](https://doi.org/10.5281/zenodo.22970589). Original code: [williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb).

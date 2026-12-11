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
│   ├── Week1_Report/              # Week1_Specification (.md / .tex / .pdf)
│   ├── Week2_Report/              # .tex + .pdf + figures
│   ├── Week3_Report/              # .tex + .pdf + figures
│   ├── Week4_Final_Report/        # Report_Group_DIA3.tex + figures/ + CS2_Mirage_Presentation.pptx (oral defence)
│   └── Report_Group_DIA3.pdf      # final report (compiled, 12 pages), at the path required by the Moodle structure
└── ai_governance/
    ├── CONTRIBUTIONS.md
    ├── PROMPT_LOG.md
    └── AI_AUDIT.md
```

Large Parquet data files, generated CSVs, model checkpoints and local `outputs/` are not included in the repository. See `.gitignore` and the notebook setup cells for data access.

## Notebooks

| Notebook | Question and implementation | Evidence status |
|---|---|---|
| [`01_ingestion_eda.ipynb`](notebooks/01_ingestion_eda.ipynb) | Seven-map overview; Mirage data quality, missing/sentinel values, player-state and positional analysis; shared schema and grouped split checks. | **35/35 code cells executed**, with saved outputs and no Python error outputs (last check 11 December 2026), including the appended anti-leakage verification cells. |
| [`02_features_baseline.ipynb`](notebooks/02_features_baseline.ipynb) | Constant probability, Logistic Regression and Random Forest using the **same 28 team-level features**. Training-only imputation/standardization and categorical buy-code encoding. | **15/15 code cells executed** on the full Mirage training partition; saved validation results. |
| [`03_advanced_models.ipynb`](notebooks/03_advanced_models.ipynb) | Round-history score and momentum features; LightGBM with grouped `GridSearchCV`; controlled 28-feature versus expanded-feature comparisons; GRU sequence models; an equal-weight LightGBM–GRU probability blend; 10-bin expected calibration error (ECE). | **21/21 code cells executed**, with saved outputs and no Python error outputs (last check 11 December 2026). Model comparisons, grouped tuning, GRU, blend, bootstrap and ECE results are available on the official validation split; no new final-test evaluation was run. |
| [`04_final_analysis_contract_ready.ipynb`](notebooks/04_final_analysis_contract_ready.ipynb) | **Separate tactical LightGBM branch:** site pressure, short-term trends, CT-win and 30-second plant predictions, SHAP importance, confident errors and error breakdowns. | **14/14 code cells executed**. Its archived test table belongs to the **earlier tactical models**, **not** to the updated Notebook 03 GRU, tuning or blending experiments. |

### Confirmed full-training baseline results (Notebook 02)

| Model | Mirage validation Log-Loss ↓ | Brier ↓ | ROC-AUC ↑ |
|---|---:|---:|---:|
| Constant probability | 0.6924 | 0.2496 | 0.5000 |
| Logistic Regression | **0.4571** | 0.1539 | 0.8546 |
| Random Forest | 0.4573 | **0.1538** | **0.8573** |

These scores use **558,888 training snapshots from 1,574 matches** and **120,535 validation snapshots from 336 different matches**. The previously reported 200,000-snapshot baseline is a historical development experiment; see [`AI_AUDIT.md`](ai_governance/AI_AUDIT.md), Entry #3. The difference between the two learned baselines is small and should not be portrayed as statistically conclusive.

### Verified advanced-model validation results (Notebook 03)

| Method | Input features | Mirage validation Log-Loss ↓ |
|---|---|---:|
| Logistic Regression | Same 28 team aggregates | 0.45714 |
| Random Forest | Same 28 team aggregates | 0.45755 |
| LightGBM (fixed) | Same 28 team aggregates | **0.44575** |
| LightGBM (fixed) | 33 current-state/engineered features | 0.44560 |
| LightGBM (training-only GridSearchCV) | Same 33 features | 0.44560 |
| Full-round GRU | Observed history of aggregate features | 0.44775 |
| **LightGBM + GRU (equal 50/50 blend)** | Two separate model predictions | **0.44469** |

All rows use the frozen validation partition, **not the held-out test set**. The baseline-model reproduction in Notebook 03 is very close to—but not numerically identical to—the Notebook 02 Random Forest result. GridSearchCV tested three paired configurations and returned the original `(num_leaves=15, min_child_samples=120)` setting for all four LightGBM variants; no tuning gain was observed in the controlled setting. The blend's advantage over current-state LightGBM is **0.00091** Log-Loss, with match-bootstrap 95% interval **[−0.00008, +0.00183]**, so superiority is not established.

#### Calibration: 10-bin expected calibration error (Notebook 03)

Notebook 03 section 15 (`## 15 — Probability calibration (10-bin ECE)`) implements the same 10 equal-width probability bins and snapshot weighting as the CS2RB reference `ece()` implementation. It re-uses the validation predictions already computed earlier in the notebook—no refitting and no test data—and saves `outputs/summaries/week3_v3_calibration_ece10.csv` plus a reliability diagram.

| Model | Validation ECE (10 bins) ↓ | Validation Log-Loss ↓ | Validation Brier ↓ |
|---|---:|---:|---:|
| + Within-round changes | **0.00894** | 0.44511 | 0.15020 |
| + Previous round score | 0.00932 | 0.44540 | 0.15022 |
| Current state | 0.00954 | 0.44560 | 0.15033 |
| + Both histories | 0.00959 | 0.44488 | 0.15008 |
| **Equal blend: LightGBM + GRU** | 0.01161 | **0.44469** | **0.15004** |
| Full-round GRU + score | 0.01263 | 0.44580 | 0.15037 |
| Full-round GRU | 0.01400 | 0.44775 | 0.15106 |

**How to read this:** all ECE values are below 0.015, so none of the fitted models is grossly miscalibrated. The ranking is nevertheless **not** the Log-Loss ranking: the best Log-Loss model (the blend) is only fifth on ECE, and the GRU alone is the worst calibrated. The differences between neighbouring rows are small and no interval is attached to them, so this table is descriptive only. ECE is a binning-based summary and is sensitive to the number of bins and to the score distribution; it is reported as a complement to Brier and reliability plots, not as a substitute.

### Comparison with the published CS2RB benchmark (Mirage)

Reference: Bishop, *CS2RB*, [paper Table 2](https://github.com/williambishop-research/cs2rb/blob/main/paper/CS2RB.md), full-scale experiments. The original paper reports **four-seed mean test Log-Loss ± seed SD** on the CS2RB chronological Mirage test partition (338 matches). Our frozen tactical result is from the independently archived Week 3 tactical experiment, reproduced as a historical score table in Notebook 04; it is **one result**, not a four-seed mean.

| Study / experiment | Model | Evaluation partition | Log-Loss ↓ |
|---|---|---|---:|
| CS2RB paper | XGBoost, 28 aggregate features | Test, four-seed mean | **0.4488 ± 0.0003** |
| CS2RB paper | MLP, 28 aggregate features | Test, four-seed mean | 0.4498 ± 0.0007 |
| CS2RB paper | Deep Sets, aggregate + player tokens | Test, four-seed mean | 0.4489 ± 0.0004 |
| CS2RB paper | Set Transformer, aggregate + player tokens | Test, four-seed mean | **0.4486 ± 0.0005** |
| Our archived tactical branch | LightGBM + site momentum | Frozen Mirage test, one run | **0.44877** |
| Our new Notebook 03 branch | LightGBM + GRU | **Validation (not test)** | **0.44469** |

**How to read this table:** The archived tactical LightGBM test score is numerically close to the paper's Mirage test scores, but differences in algorithm, input features, number of seeds and model-selection protocol mean this is **contextual comparison only**. In particular, comparing the Notebook 03 validation value **0.44469** with a paper **test** value is invalid as a SOTA claim. The 30-second plant task in Notebook 04 has no equivalent target in this paper table. An exact study-to-study benchmark would require matching the feature contract, training scale, seed protocol, split, label, filtering and metric.

**Frozen-test provenance:** [Archived Week 3 test-run documentation](https://docs.google.com/document/d/154OSSc7A4c977IdmFc_tLgjycBCU7WfG/edit) and the original executed tactical notebook are the evidence for the archived numbers; Notebook 04 displays them but does not recompute the test set. **No newly tuned Notebook 03 model is claimed to have been tested.**

### Two distinct advanced-model branches

**Notebook 03 — Round-history experiments.** The current repository notebook compares current-state LightGBM against additional score/history features, uses a training-only grouped hyperparameter search, investigates GRU models over earlier snapshots, and constructs a **fixed 50/50 probability average** of LightGBM and GRU. A controlled comparison uses the same 28 features and complete training matches for Logistic Regression, Random Forest and LightGBM. **All 21 code cells have saved execution counts and no saved Python errors.** These are development results on the validation partition, not new held-out test results.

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

   **Note:** PyTorch is pinned to the build recorded from the successful Notebook 03 Colab run (`torch==2.14.1+cu130`, resolved through the extra package index declared in `requirements.txt`). A CPU-only or non-NVIDIA machine requires a different wheel. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for a verified Windows CPU profile and verification commands. The CPU profile was successfully installed and verified on Windows with Python 3.13.17.

3. Open the notebooks in their numeric order, using the setup cell to locate the repository/data root. Some notebooks provide Google Colab / shared-Drive fallbacks. For GRU training, a GPU is helpful but not mandatory.
4. Review saved outputs and re-run changed cells when code has been updated. Reproduce the final-test branch **only** with the established frozen configurations and without further selection on test results.

**Important distinction:** The chronological held-out test is a **one-time final evaluation**, whereas the training-only GroupKFold search and validation comparisons are development experiments. New Notebook 03 experiments do **not** inherit the older tactical-branch test metrics.

## Current limitations and remaining work

- Notebook 03 is fully executed, but its best 50/50 blend improves over static LightGBM by only **0.00091** Log-Loss; the match-bootstrap 95% interval **[−0.00008, +0.00183]** includes zero. We cannot claim a statistically established ensemble gain.
- The paper-derived comparison above is **descriptive**, not a like-for-like replication: our tactical LightGBM uses additional engineered features, differs in architecture/tuning and is one archived test run rather than the paper's four-seed average. A direct 28-feature benchmark under matched settings has not been run on the frozen test partition.
- The current `README.md` documents the code's measured capabilities, not a finished production application. The planned 10-bin expected calibration error (ECE) **is** now computed on the validation partition (Notebook 03), but no post-hoc recalibration (`CalibratedClassifierCV`, isotonic) was attempted, nor is any ECE value available for the frozen test partition. Feature-level attribution of *win-probability swings* over time remains unimplemented: SHAP gives per-snapshot feature contributions, not a decomposition of how each feature moved the probability between two snapshots.
- Snapshot observations are correlated within rounds and matches; uncertainty analyses should resample at match level rather than treating every snapshot as independent.
- Approximate bombsite proximity ignores walls, visibility, utility usage and true tactical site control. A predicted near-term bomb plant is not a direct site-take label.
- PyTorch is pinned to the build reported by the successful Notebook 03 Colab run. All 85 code cells across the four committed notebooks have saved execution counts and no saved Python errors, including the Notebook 01 schema, split, grouped-fold and sentinel checks. This is not a clean-environment rerun. The CPU installation passed all dependency and import checks on Windows. A full notebook rerun remains unverified.
- **Submission naming:** the team has no group number, so the identifier used everywhere is the major `DIA3` (`Report_Group_DIA3.pdf`, Moodle archive `Group_DIA3_DS_Project.zip`). The four report PDFs (Week 1, Week 2, Week 3 and the final `report/Report_Group_DIA3.pdf`) were compiled with Tectonic (TeX Live bundle, XeTeX engine) and are stored in the repository, so they can be read without any local installation. After editing the final report, recompile it to its required location with `tectonic -X compile report/Week4_Final_Report/Report_Group_DIA3.tex --outdir report`; weekly reports compile in place, e.g. `tectonic -X compile report/Week3_Report/Week3_Report.tex`.

## Team and responsible AI usage

| Responsibility | Student |
|---|---|
| Data ingestion, EDA and leakage controls | Timothée Soulez Barselo |
| Tabular preprocessing and baseline models | Baptiste Wehry |
| Advanced round-history models, tactical models and explainability | Alexandre Flavigny |

See [`ai_governance/CONTRIBUTIONS.md`](ai_governance/CONTRIBUTIONS.md) for precise file ownership and shared work. AI-assisted development, critical prompts, identified flaws and corrections are disclosed in [`PROMPT_LOG.md`](ai_governance/PROMPT_LOG.md) and [`AI_AUDIT.md`](ai_governance/AI_AUDIT.md). Results presented as measured must be supported by saved executed outputs or another reproducible artifact.

## Reference

William Bishop, **CS2RB v1.0**: [dataset and accompanying research materials](https://doi.org/10.5281/zenodo.22970589). Original code: [williambishop-research/cs2rb](https://github.com/williambishop-research/cs2rb).

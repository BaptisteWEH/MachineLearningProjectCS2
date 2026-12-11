# AI Governance — Audit Log (`AI_AUDIT.md`)

> **Governance Rule:** Document at least **4 substantive flaws** detected in AI-generated outputs and corrected by the team (minimum 1 entry per student).

---

## Audit Entry #1 — Continuous Statistics Computed on Sentinel-Coded Categorical Features (`ct_buy`, `t_buy`)

* **Author:** Timothée Soulez Barselo
* **Module / File:** `notebooks/01_ingestion_eda.ipynb` (Section 2 — Mirage feature glossary & summary statistics)
* **Date:** 2026-11-20
* **Severity:** Substantive (Statistical Validity)

### 1. Flaw Detected in AI Output

In the EDA summary table for `data/states/de_mirage.parquet`, the AI-generated loop computed round-weighted continuous summary statistics (`Mean`, `Std`, `Min`, `Max`) for every numeric column not explicitly excluded. Consequently, `ct_buy` and `t_buy` were summarized with a mean (`3.25` and `3.08`) and standard deviation (`1.35` and `1.38`), with a minimum value of `-1.00`.

### 2. Root-Cause Analysis

* `ct_buy` and `t_buy` represent **encoded buy-type categories** (pistol round and buy tiers), not continuous numerical quantities. Computing an arithmetic mean and standard deviation on categorical integer codes is statistically invalid.
* Moreover, `-1` acts as a **sentinel code** for unknown/missing economy records. Including `-1` in the weighted average artificially drags the mean downward and inflates the standard deviation, while `Missing %` misleadingly reported `0.00%`.

### 3. Code Fix (Before vs. After)

**Before (Flawed AI Code):**

```python
numeric = pd.api.types.is_numeric_dtype(s)
rows.append({
    'Feature': name, 'Meaning': meaning,
    'Mean': average if numeric and name not in ['demo_id', 'match_id', 'round_num', 'tick', 'fe_tick', 'label_ct'] else np.nan,
    ...
})
```

**After (Verified Fix):**

```python
EXCLUDE_STATS = {
    'demo_id', 'match_id', 'round_num', 'tick', 'fe_tick',
    'label_ct', 'ct_buy', 't_buy'
}

show_stats = pd.api.types.is_numeric_dtype(s) and name not in EXCLUDE_STATS
average, std, minimum, maximum = (
    weighted_description(s, w_arr) if show_stats else (np.nan,) * 4
)

# Dedicated round-weighted frequency table for categorical buy codes
buy_dist = {}
for col in ['ct_buy', 't_buy']:
    if col in mirage.columns:
        tmp = pd.DataFrame({'code': mirage[col], 'w': w_arr})
        shares = tmp.groupby('code', dropna=False)['w'].sum()
        buy_dist[col] = (shares / shares.sum() * 100).round(2)
display(pd.DataFrame(buy_dist).fillna(0).rename_axis('Code (-1 = unknown)'))
```

### 4. Verification & Impact

Executing the fixed cell produced the following round-weighted distribution on `data/states/de_mirage.parquet`:

| Code (`-1` = unknown) | `ct_buy` (%) | `t_buy` (%) |
| :--- | :---: | :---: |
| **`-1.0`** | **0.63** | **0.63** |
| `0.0` | 8.80 | 8.80 |
| `1.0` | 6.37 | 8.77 |
| `2.0` | 4.13 | 6.14 |
| `3.0` | 9.22 | 14.70 |
| `4.0` | 70.85 | 60.96 |

* **Cross-validation of sentinel code:** `-1.0` represents exactly **0.63%** on both sides, matching the exact **0.63%** missingness observed in `ct_equip` and `t_equip`. This empirically confirms that `-1` is a missing-economy sentinel rather than a valid buy tier.
* **Domain sanity check:** Code `0.0` accounts for **8.80%** symmetrically on both CT and T sides, aligning with the `is_pistol` round share (`~0.09`).
* **Downstream preprocessing impact (Week 2):** Prevents linear/tabular models (e.g., Logistic Regression) from interpreting `-1` as a numeric value below a pistol round; `ct_buy` and `t_buy` will be explicitly handled as categorical variables (One-Hot Encoded with `-1` as a dedicated `"unknown"` category).

---

## Audit Entry #2 — Zero-Padded Dead Player Slots Distorting Spatial & Kinematic Summary Statistics

* **Author:** Timothée Soulez Barselo
* **Module / File:** `notebooks/01_ingestion_eda.ipynb` (Section 2 — Player measurements table)
* **Date:** 2026-11-20
* **Severity:** Substantive (Domain & Geometric Bias)

### 1. Flaw Detected in AI Output

To summarize the 10 individual-player token slots (`p0_` through `p9_`), the AI-generated code flattened all 10 columns together (`mirage[columns].to_numpy().ravel()`) and computed round-weighted means and standard deviations indiscriminately across both living and dead players.

### 2. Root-Cause Analysis

* While keeping dead players is meaningful for `side`, `alive`, and `hp` (a dead player genuinely has $0\text{ HP}$, matching the team-level HP aggregates), dead slots have their **spatial and kinematic attributes** (`x`, `y`, `z`, `cos_yaw`, `sin_yaw`, `vx`, `vy`) zero-padded as structural placeholders rather than real in-game coordinates.
* Because `p0_alive ... p9_alive` has a weighted mean of `0.79`, roughly **21% of flattened observations are artificial zeros**. Averaging these placeholders with living players pulls map coordinates toward the arbitrary origin $(0, 0, 0)$ and violates the unit-circle constraint for view direction ($\cos^2(\text{yaw}) + \sin^2(\text{yaw}) = 0 \neq 1$).
* This also introduced an **internal inconsistency** within the notebook, as the downstream radar heatmap function (`get_positions`) explicitly filters to `players['alive'] == 1`.

### 3. Code Fix (Before vs. After)

**Before (Flawed AI Code):**

```python
for suffix, meaning in player_descriptions.items():
    columns = [f'p{i}_{suffix}' for i in range(10)]
    numbers = mirage[columns].to_numpy().ravel()
    series = pd.Series(numbers)
    mean, std, minimum, maximum = weighted_description(
        series, np.repeat(round_weight.to_numpy(), 10)
    )
```

**After (Verified Fix):**

```python
alive_mask = mirage[[f'p{i}_alive' for i in range(10)]].to_numpy().ravel() == 1
weights_10 = np.repeat(w_arr, 10)

# Keep dead players for side, alive, and hp (0 HP is physically valid);
# filter to living players only for spatial/kinematic coordinates.
KEEP_DEAD_SUFFIXES = {'side', 'alive', 'hp'}

for suffix, meaning in player_descriptions.items():
    columns = [f'p{i}_{suffix}' for i in range(10)]
    numbers = mirage[columns].to_numpy().ravel()
    alive_only = suffix not in KEEP_DEAD_SUFFIXES

    vals = numbers[alive_mask] if alive_only else numbers
    w_used = weights_10[alive_mask] if alive_only else weights_10
    mean, std, minimum, maximum = weighted_description(pd.Series(vals), w_used)
```

### 4. Verification & Impact

* Added an explicit `Scope` column (`Alive only` vs. `All 10 slots`) in the summary table.
* Preserves full-slot HP statistics (`hp` includes dead players at `0`) while ensuring spatial coordinates, view angles, and velocities reflect genuine in-game positions, aligning the summary table with the downstream `get_positions()` radar heatmaps.

---

## Audit Entry #3 — Baseline training-size and Log-Loss protocol inconsistencies (corrected and executed)

* **Author:** Baptiste Wehry
* **Module / File:** `notebooks/02_features_baseline.ipynb` (preparation and evaluation sections)
* **Original flaw documented:** 9 December 2026
* **Correction executed and verified:** 10 December 2026
* **Severity:** Substantive — comparability and reproducibility
* **AI provenance:** The original baseline notebook was AI-assisted (Claude), as recorded in `PROMPT_LOG.md` Entry #4. The identified implementation and reporting inconsistencies were reviewed by the team; the corrected run was independently checked against its saved notebook outputs.

### 1. Flaws detected

1. **Training-size confounding.** The original notebook reported Logistic Regression and Random Forest scores while using `MAX_TRAIN_STATES = 200_000`: 200,000 snapshots from 560 complete matches. Meanwhile, Notebook 03 fitted LightGBM on the full **558,888** training snapshots from **1,574** matches and used a richer feature set. The original metrics table/CSV lacked columns recording the training sample size. Comparing scores as if they isolated the effect of model choice would be misleading.
2. **Inconsistent Log-Loss clipping.** The aggregate evaluation clipped probabilities to `[1e-6, 1 - 1e-6]`, but the phase-specific evaluation (before/after plant) called `log_loss` on raw probabilities. This could produce inconsistencies if a model returned probabilities extremely close to 0 or 1.

Neither issue constitutes demonstrated train/test leakage: the original 200,000-state sampling kept complete matches, and the same frozen validation matches were reserved for evaluation.

### 2. Correction applied

The existing baseline notebook now uses all training matches for reported results, retains optional subsampling only for *development* runs, records training/validation size and match counts in its result table, and uses a shared clipping helper for every Log-Loss computation.

```python
MAX_TRAIN_STATES = None  # full official training partition for reported results

if MAX_TRAIN_STATES is None:
    assert len(train) == len(train_all)

def clipped_probability(values):
    return np.clip(np.asarray(values), 1e-6, 1 - 1e-6)

rows.append({
    'Model': name,
    'Train snapshots': len(y_train),
    'Train matches': train['match_id'].nunique(),
    'Validation snapshots': len(y_valid),
    'Validation Log-Loss': log_loss(y_valid, clipped_probability(p), labels=[0, 1]),
    # Other metrics retained in the executed notebook.
})

# Per-phase metric now consistently clips probabilities as well.
log_loss(y_valid.to_numpy()[mask], clipped_probability(p)[mask], labels=[0, 1])
```

### 3. Execution verification (10 December 2026)

**Source:** The executed [full-training Notebook 02 in the team's shared Drive](https://drive.google.com/file/d/1CAaB0XQEClEkboh8aOzWjpc7tvXjQNgX/view). All **15 code cells** show execution counts (1–15), and **no error outputs** are present. The data-split check shows 1,574 disjoint training matches and 336 validation matches, with the held-out test partition unused. The trained estimator prints confirm that both Logistic Regression and Random Forest fitted successfully.

- Training: **558,888 snapshots; 1,574 complete matches** (CT-win frequency 50.74%).
- Validation: **120,535 snapshots; 336 disjoint matches**.
- Two learned models plus constant-probability reference; identical 28 input features and preprocessing protocol.

| Model | Train Log-Loss | Validation Log-Loss | Round-weighted validation Log-Loss | Validation Brier | Validation ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4624 | **0.4571** | 0.4349 | 0.1539 | 0.8546 |
| Random Forest | 0.4508 | **0.4573** | 0.4377 | **0.1538** | **0.8573** |
| Constant predictor | 0.6930 | 0.6924 | 0.6916 | 0.2496 | 0.5000 |

**Comparison to the earlier 200,000-state run:** Logistic Regression validation Log-Loss changed from **0.4573 to 0.4571**; Random Forest improved from **0.4599 to 0.4573**. The Random Forest train/validation gap fell from **0.4439 / 0.4599** to **0.4508 / 0.4573**, consistent with less overfitting. The difference between current LR and RF Log-Loss is only **0.0002**, so their relative quality should not be overinterpreted without uncertainty estimation. RF has marginally better Brier and ROC-AUC.

### 4. Remaining limitations

- This is a **full-train, validation-only baseline correction**, not a new held-out test benchmark.
- Notebook 03's LightGBM baseline uses additional context/engineered predictors; the revised full-training size removes the sample-size confound but **does not isolate model-family effects**. For a strict model-family comparison, fit LightGBM on the same 28 features.
- Logistic Regression and Random Forest use fixed, untuned hyperparameters; `GroupKFold` hyperparameter search, planned 10-bin ECE, and the published SOTA benchmark are separate future tasks.
- The correction was verified from the 10 December Colab run's saved outputs; full clean-environment reproduction has not been independently repeated here.

---

## Audit Entry #4 — Alexandre: Duplicated feature schema in AI-assisted modeling notebooks

**Detected:** Team review, 9 December 2026  
**Affected files:** `notebooks/03_spatiotemporal_sequences.ipynb`, `notebooks/04_final_analysis.ipynb` (original versions, kept on the team's shared Drive and never committed)  
**Issue category:** Feature contract drift / reproducibility risk  
**Severity:** Methodologically significant if notebooks diverge; no demonstrated train/test leakage from this duplication alone.  
**AI provenance:** Both notebooks were generated with ChatGPT during Alexandre's M3 development (see `PROMPT_LOG.md` Entry #5); Audit Entry #5 independently classifies the same modeling code as AI-generated. The original development chat is no longer accessible, so the flaw is attributed to the AI-generated notebook code as a whole, not to one quoted AI response.

### 1. Flaw observed in the original notebook code

Each notebook maintained a separate hard-coded `FEATURES = [...]` list of team aggregates. It also constructed `BASE` by appending the literal `round_num` rather than reading the context policy from `src/data.py`. This duplicated a shared contract already defined centrally:

```python
# Before: representative original pattern
FEATURES = ['elapsed_s', 'time_since_plant', 'is_pistol', ...]
BASE = FEATURES + ['round_num', 'alive_adv', 'hp_adv', 'equip_adv', 'bomb_time_left']
```

This did not in itself demonstrate target leakage, but it created a route to unnoticed feature-set drift across notebooks, incorrect comparison claims, and brittle future changes. Timothée flagged the issue in team review; Alexandre then constrained ChatGPT to correct it and verified the executed result himself (`PROMPT_LOG.md` Entry #5).

### 2. Root cause and statistical consequence

Model-design details were copied into independent notebook cells instead of imported from a single feature contract. If a team member removed, renamed or reclassified a predictor in `src/data.py`, the notebook copies would not automatically follow. Two models could then be reported as comparable even though their explanatory variables differed. A distinct concern was that `round_num` was used although the reference-paper feature set did not include it.

### 3. Correction applied

The historical corrected notebook copies were updated to use the shared module:

```python
from src import data as cs2data

FEATURES = list(cs2data.TEAM_FEATURES)
CONTEXT_FEATURES = list(cs2data.CONTEXT_COLUMNS)
assert len(FEATURES) == 28 and len(set(FEATURES)) == 28
assert 'round_num' in CONTEXT_FEATURES

BASE = list(dict.fromkeys(
    FEATURES + CONTEXT_FEATURES +
    ['alive_adv', 'hp_adv', 'equip_adv', 'bomb_time_left']
))
```

The notebook setup in those historical corrected copies was also modified to retrieve the shared `src/data.py` module when the project was not already mounted. The original notebook versions were preserved, and separately named corrected copies were placed on Drive. **This historical correction should not be confused with the current repository notebooks:** `notebooks/04_final_analysis_contract_ready.ipynb` imports `TEAM_FEATURES` directly, whereas `notebooks/03_advanced_models.ipynb` still declares a local 28-feature list and checks equality against the central contract when `src/data.py` is available. That is an implemented consistency check, **not** complete elimination of duplicated lists.

### 4. Verification and evidence

- The shared module actually contains **28** `TEAM_FEATURES`, **100** player columns, **128** base feature columns, and `CONTEXT_COLUMNS = ['round_num']`.
- Notebook 03's saved execution output shows **558,888** training snapshots, **120,535** validation snapshots, and **120,289** reserved test snapshots.
- Notebook 03's final-test gate prints **“Final test not run.”**
- Both historical corrected notebook copies on Drive have saved execution outputs; their names do not identify two files currently committed to this GitHub repository. The active Notebook 03 uses a checked local list, while the active Notebook 04 imports the centralized list.
- An additional validation-only ablation (cell 19 of the corrected Notebook 03 copy, commit `792b85f`) uses the same model/settings and changes only `round_num`:

| Validation metric | Without `round_num` | With `round_num` |
|---|---:|---:|
| Log-loss ↓ | **0.44498** | 0.44539 |
| Brier ↓ | **0.15012** | 0.15029 |
| ROC-AUC ↑ | **0.86117** | 0.86085 |

The comparison suggests no benefit from `round_num` on this Mirage validation run. It does **not** establish a statistically significant harm or prove that the feature is never useful. The final model choice should be based on validation, and any held-out test result reported only after model selection.

### 5. Residual limitations and prevention

1. Some player subsets and task-specific engineered features are still constructed locally. The correction centralizes the **shared team/context contract**, not every downstream engineered variable.
2. A notebook's saved output is evidence of execution, but does not replace a documented clean-environment reproduction of all dependencies and paths.
3. The exact prompt behind each duplicated line cannot be quoted, because the original development chat is no longer accessible. The attribution rests on the notebooks having been produced with ChatGPT (Entry #5) and is consistent with Audit Entry #5.
4. The current Notebook 03 includes a conditional feature-schema consistency assertion; Notebook 04 imports the schema. A complete central-import refactor of Notebook 03 is **not claimed** here.

**Before/after artifacts (historical Drive versions):** `03_spatiotemporal_sequences.ipynb`, `04_final_analysis.ipynb`, and the separately named `_contract_ready` copies. **Current repository files:** `notebooks/03_advanced_models.ipynb`, `notebooks/04_final_analysis_contract_ready.ipynb`, `src/data.py`. The corrected Notebook 03 copy was also committed to GitHub (`792b85f`) before being removed in `809f501`; it remains recoverable with `git show 792b85f:notebooks/03_spatiotemporal_sequences_contract_ready.ipynb`.

---

## Audit Entry #5 — `round_num` Used as a Feature While the Column Contract Excluded It (Contract/Code Inconsistency)

* **Author:** Timothée Soulez Barselo
* **Module / File:** `notebooks/03_tactical_models.ipynb` cell 17, `notebooks/04_model_interpretation.ipynb` cell 12 vs `src/data.py` (`ID_COLUMNS`). Both notebooks were later removed from the repository (`87a6caa`, `e03f815`) and remain recoverable from git history.
* **Date:** 2026-12-09
* **Severity:** Substantive (Governance / reproducibility of the stated protocol)

### 1. Flaw Detected in AI Output

The AI-generated modeling notebooks included `round_num` in the model feature set (`BASE = FEATURES + ['round_num', ...]`), while the AI-generated column contract in `src/data.py` listed `round_num` among `ID_COLUMNS`, documented as "never model features". The repo therefore contradicted itself: README and notebook 01 §10 stated that identifiers are never fed to a model, while notebooks 03/04 did feed one.

### 2. Root-Cause Analysis

* `round_num` had been lumped into `ID_COLUMNS` by default. The memorization/leakage argument in that comment only applies to quasi-unique keys (`tick`, `fe_tick`, `demo_id`, `match_id`). `round_num` is bounded (~0–30+) and shared by every match: it is **known live at time t** and cannot identify a match — it is legitimate match context (pistol/anti-eco rounds, score momentum, match point, overtime), and a coach watching the game knows it.
* The contract was therefore wrong about `round_num`, not the notebooks. Keeping the feature is a deliberate, justified choice; silently keeping the contradiction was not.

### 3. Code Fix (Before vs. After)

**Before:** `ID_COLUMNS = ["demo_id", "match_id", "round_num", "tick", "fe_tick"]`, `EXCLUDED_COLUMNS` = 8 columns, contract "28 + 100 + 8 = 136".

**After (verified):** new `CONTEXT_COLUMNS = ["round_num"]` ("match context known live at time t — NOT an identifier"); `ID_COLUMNS = ["demo_id", "match_id", "tick", "fe_tick"]`; `EXCLUDED_COLUMNS` = 7 columns; `ALL_STATE_COLUMNS = FEATURE_COLUMNS + CONTEXT_COLUMNS + EXCLUDED_COLUMNS` = 136 (asserts updated in `check_column_contract`, which now also returns `context: 1`). Aligned: notebook 01 cells 96/97/104, `report/Week1_Report/Week1_Specification.md` §7 and `.tex` §7.

### 4. Verification & Impact

* `check_column_contract(ALL_STATE_COLUMNS)` passes: `{'team_features': 28, 'player_features': 100, 'context': 1, 'excluded': 7, 'total': 136}`; context and excluded sets are disjoint.
* **Comparability caveat / evidence status:** The original CS2RB paper's 28 aggregate predictors do not include `round_num`. A **historical, separately executed validation ablation** in the earlier spatiotemporal notebook (cell 19, commit `792b85f`) compared one fixed model with and without this feature: Log-Loss **0.44498 without** versus **0.44539 with**; Brier **0.15012 versus 0.15029**; ROC-AUC **0.86117 versus 0.86085**. These results are **not a new experiment in the currently committed `notebooks/03_advanced_models.ipynb`**, and no dedicated match-bootstrap confidence interval for that ablation is available. Consequently, no statistical-significance claim about `round_num` is made.
* **Final-model status:** Reclassifying `round_num` as an allowed *context feature* fixed the schema contradiction; the audit does **not** require removing it globally or changing already reported test scores. The current Notebook 03 uses the derived `round_idx` in all four compared LightGBM variants; Notebook 04 uses `round_num` for its tactical task. These are distinct modeling configurations. The effects on rare overtime rounds (`round_num` > 24) were **not separately quantified**; this is a limitation, not a completed verification or pending requirement for the submitted results.


---

**Completion check (11 December 2026):** Entries #1, #2, #3, and #5 each document substantive corrected AI-assisted flaws with code-level evidence; #3 includes a complete full-training execution. Entry #4 documents Alexandre's corrected flaw in ChatGPT-generated notebooks (feature-schema duplication), with original-versus-corrected evidence; only the exact prompt behind each line cannot be quoted. The group has five documented flaws and at least one entry per student (Timothée #1, #2, #5; Baptiste #3; Alexandre #4).

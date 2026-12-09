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

## Audit Entry #3 — Baseline Scores Reported Without Their Training-Size Cap (Confounded Baseline → LightGBM Comparison)

* **Author:** Baptiste Wehry
* **Module / File:** `notebooks/02_features_baseline.ipynb` (cells 14, 22, 30)
* **Date:** 2026-12-09
* **Severity:** Substantive (comparability of reported results)
* **Provenance:** Notebook code generated with Claude (Anthropic) from my prompts; flaw detected during my constrained review of the notebook (`PROMPT_LOG.md` Entry #4).
* **Detected & documented by:** Baptiste Wehry

### 1. Flaw Detected in AI Output

Cell 14 caps model training at `MAX_TRAIN_STATES = 200_000`, i.e. 200,000 snapshots from 560 of the 1,574 Mirage training matches (~36% of the 558,888 training snapshots). The cap itself is a reasonable speed choice for a first run and is sampled by complete matches (no leakage). However, the results table (cell 22) and the exported `outputs/summaries/week2_mirage_validation.csv` report the baseline scores (Logistic Regression 0.4573, Random Forest 0.4599 validation Log-Loss) **without any column recording the training size**. Notebook 03 trains LightGBM on the **full** 558,888 snapshots, with 5 additional features (`round_num`, `alive_adv`, `hp_adv`, `equip_adv`, `bomb_time_left`), and reaches 0.44539. Read side by side, the ~0.012 Log-Loss gap is attributed entirely to the model, although it mixes three effects: model, 2.8× more training data, and a larger feature set.

Secondary inconsistency: cell 22 clips probabilities to $[10^{-6}, 1-10^{-6}]$ (CS2RB protocol), but the per-bomb-phase Log-Loss in cell 30 is computed on **unclipped** probabilities, so the two tables do not use the same metric definition.

### 2. Root-Cause Analysis

* The cap was introduced as a run-time convenience but was not propagated to the outputs consumed downstream: the CSV and the results table carry no trace of it, only a markdown note does.
* Clipping was implemented inline in one evaluation cell instead of in a shared scoring helper, so the second evaluation cell did not inherit it.

### 3. Code Fix (Before vs. After)

**Before:**

```python
MAX_TRAIN_STATES = 200_000  # None = use the full training split
...
rows.append({
    'Model': name,
    'Train Log-Loss': log_loss(y_train, p_train, labels=[0, 1]),
    ...
})
...
'Log-Loss': log_loss(y_valid.to_numpy()[mask], p[mask], labels=[0, 1]),
```

**After (proposed, to be applied with the full re-run):**

```python
MAX_TRAIN_STATES = None  # reported scores use the full training split; 200_000 only for quick dev runs

def clipped(p):
    """CS2RB protocol: clip probabilities before any Log-Loss."""
    return np.clip(p, 1e-6, 1 - 1e-6)
...
rows.append({
    'Model': name,
    'Train snapshots': len(y_train),
    'Train matches': train['match_id'].nunique(),
    'Train Log-Loss': log_loss(y_train, clipped(pred_train[name]), labels=[0, 1]),
    ...
})
...
'Log-Loss': log_loss(y_valid.to_numpy()[mask], clipped(p)[mask], labels=[0, 1]),
```

### 4. Verification & Impact

* After a full Colab re-run, the CSV must show `Train snapshots = 558,888` and `Train matches = 1,574`. Full-train validation Log-Loss, (capped run: LR 0.4573 / RF 0.4599):
  * **LR ≈ 0.457** (expected change < 0.001): the capped run shows no overfitting (train 0.4635 vs. validation 0.4573), so a low-variance linear model should gain almost nothing from 2.8× more data.
  * **RF ≈ 0.455–0.458**: the capped run overfits slightly (train 0.4439 vs. validation 0.4599); more matches should reduce variance, with the gain bounded by the fixed `max_depth=12`.
  * If confirmed, about 0.010–0.012 of the gap to LightGBM (0.44539) would remain, attributable to model and features rather than training size. These estimates are hypotheses and must be replaced by measured values after the re-run.
* The baseline vs. LightGBM comparison then isolates the **model** effect once training data are identical; running LightGBM on the same 28 features would also isolate the feature-set effect.
* Clipping in cell 30: no change expected for Logistic Regression, whose outputs are never exactly 0 or 1. It protects the Random Forest, whose averaged pure leaves can produce exact 0/1 probabilities. Whether this occurs cannot be verified from the saved outputs.
* The same review found that notebook 03's `metrics()` also computes Log-Loss on unclipped probabilities; reported to Module M3 so that all modules follow one metric protocol.
* **Residual limitations:** the baselines are still untuned (RF `max_depth=12`, `min_samples_leaf=30`, `n_estimators=80`, LR default `C=1.0`). A `GroupKFold`-by-`match_id` search on the training partition (`cs2data.group_kfold_folds`) is the next step. The 10-bin ECE planned in the specification (§9) is not yet computed.

---

## Audit Entry #4 — Alexandre: Duplicated feature schema in AI-assisted modeling notebooks

**Detected:** Team review, 9 December 2026  
**Affected files:** `notebooks/03_spatiotemporal_sequences.ipynb`, `notebooks/04_final_analysis.ipynb`  
**Issue category:** Feature contract drift / reproducibility risk  
**Severity:** Methodologically significant if notebooks diverge; no demonstrated train/test leakage from this duplication alone.  
**Provenance qualification:** These are AI-assisted notebooks, but the inaccessible earlier chat prevents us from independently attributing each duplicated line to a specific AI response. Confirm that attribution before labeling it a proven AI-generated error in the final submission.

### 1. Flaw observed in the original notebook code

Each notebook maintained a separate hard-coded `FEATURES = [...]` list of team aggregates. It also constructed `BASE` by appending the literal `round_num` rather than reading the context policy from `src/data.py`. This duplicated a shared contract already defined centrally:

```python
# Before: representative original pattern
FEATURES = ['elapsed_s', 'time_since_plant', 'is_pistol', ...]
BASE = FEATURES + ['round_num', 'alive_adv', 'hp_adv', 'equip_adv', 'bomb_time_left']
```

This did not in itself demonstrate target leakage, but it created a route to unnoticed feature-set drift across notebooks, incorrect comparison claims, and brittle future changes. A teammate caught the issue during review.

### 2. Root cause and statistical consequence

Model-design details were copied into independent notebook cells instead of imported from a single feature contract. If a team member removed, renamed or reclassified a predictor in `src/data.py`, the notebook copies would not automatically follow. Two models could then be reported as comparable even though their explanatory variables differed. A distinct concern was that `round_num` was used although the reference-paper feature set did not include it.

### 3. Correction applied

The updated notebooks use the shared module:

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

The notebook setup was also modified to retrieve the shared `src/data.py` module when the project is not already mounted. The original notebook versions were preserved, and separately named corrected copies were placed on Drive.

### 4. Verification and evidence

- The shared module actually contains **28** `TEAM_FEATURES`, **100** player columns, **128** base feature columns, and `CONTEXT_COLUMNS = ['round_num']`.
- Notebook 03's saved execution output shows **558,888** training snapshots, **120,535** validation snapshots, and **120,289** reserved test snapshots.
- Notebook 03's final-test gate prints **“Final test not run.”**
- Both corrected notebooks have executed cells and resulting model outputs. No Python error outputs were found in the reviewed execution results.
- An additional validation-only ablation uses the same model/settings and changes only `round_num`:

| Validation metric | Without `round_num` | With `round_num` |
|---|---:|---:|
| Log-loss ↓ | **0.44498** | 0.44539 |
| Brier ↓ | **0.15012** | 0.15029 |
| ROC-AUC ↑ | **0.86117** | 0.86085 |

The comparison suggests no benefit from `round_num` on this Mirage validation run. It does **not** establish a statistically significant harm or prove that the feature is never useful. The final model choice should be based on validation, and any held-out test result reported only after model selection.

### 5. Residual limitations and prevention

1. Some player subsets and task-specific engineered features are still constructed locally. The correction centralizes the **shared team/context contract**, not every downstream engineered variable.
2. A notebook's saved output is evidence of execution, but does not replace a documented clean-environment reproduction of all dependencies and paths.
3. The provenance of the specific duplicated code as an **AI** error needs confirmation from the student who used the assistant. If that cannot be confirmed, retain this as a code-review finding and use a different demonstrably AI-generated flaw for the individual AI-audit requirement.
4. Include a feature-schema assertion or automated consistency check when the notebooks are integrated into the final repository.

**Before/after artifacts:** Original `03_spatiotemporal_sequences.ipynb` and `04_final_analysis.ipynb`; corrected `03_spatiotemporal_sequences_contract_ready.ipynb` and `04_final_analysis_contract_ready.ipynb`; `src/data.py`.

---

## Audit Entry #5 — `round_num` Used as a Feature While the Column Contract Excluded It (Contract/Code Inconsistency)

* **Author:** Timothée Soulez Barselo
* **Module / File:** `notebooks/03_tactical_models.ipynb` cell 17, `notebooks/04_model_interpretation.ipynb` cell 12 vs `src/data.py` (`ID_COLUMNS`)
* **Date:** 2026-12-09
* **Severity:** Substantive (Governance / reproducibility of the stated protocol)

### 1. Flaw Detected in AI Output

The AI-generated modeling notebooks included `round_num` in the model feature set (`BASE = FEATURES + ['round_num', ...]`), while the AI-generated column contract in `src/data.py` listed `round_num` among `ID_COLUMNS`, documented as "never model features". The repo therefore contradicted itself: README and notebook 01 §10 stated that identifiers are never fed to a model, while notebooks 03/04 did feed one.

### 2. Root-Cause Analysis

* `round_num` had been lumped into `ID_COLUMNS` by default. The memorization/leakage argument in that comment only applies to quasi-unique keys (`tick`, `fe_tick`, `demo_id`, `match_id`). `round_num` is bounded (~0–30+) and shared by every match: it is **known live at time t** and cannot identify a match — it is legitimate match context (pistol/anti-eco rounds, score momentum, match point, overtime), and a coach watching the game knows it.
* The contract was therefore wrong about `round_num`, not the notebooks. Keeping the feature is a deliberate, justified choice; silently keeping the contradiction was not.

### 3. Code Fix (Before vs. After)

**Before:** `ID_COLUMNS = ["demo_id", "match_id", "round_num", "tick", "fe_tick"]`, `EXCLUDED_COLUMNS` = 8 columns, contract "28 + 100 + 8 = 136".

**After (verified):** new `CONTEXT_COLUMNS = ["round_num"]` ("match context known live at time t — NOT an identifier"); `ID_COLUMNS = ["demo_id", "match_id", "tick", "fe_tick"]`; `EXCLUDED_COLUMNS` = 7 columns; `ALL_STATE_COLUMNS = FEATURE_COLUMNS + CONTEXT_COLUMNS + EXCLUDED_COLUMNS` = 136 (asserts updated in `check_column_contract`, which now also returns `context: 1`). Aligned: notebook 01 cells 96/97/104, `report/Week1_Specification.md` §7 and `.tex` §7.

### 4. Verification & Impact

* `check_column_contract(ALL_STATE_COLUMNS)` passes: `{'team_features': 28, 'player_features': 100, 'context': 1, 'excluded': 7, 'total': 136}`; context and excluded sets are disjoint.
* **Comparability caveat (documented for the report):** CS2RB's reference scores (test Log-Loss 0.445–0.461) use only the 28 team aggregates, without `round_num`. Our scores will be reported both ways (with/without match context) via an ablation `BASE ± round_num` on validation with match-level bootstrap CI (same protocol as notebook 03 cell 20) — TODO before the final report.
* Known residual risk: overtime rounds (`round_num` > 24) are rare in training → check the ablation slice `round_num <= 24` vs `> 24`.


---

**Completion check (9 December 2026):** Entries #1, #2, #3 and #5 document substantive flaws in AI-generated outputs with stated fixes, which meets the four-flaw requirement.  Entry #4 documents Alexandre's verified feature-schema refactor, but its classification as an AI-generated flaw remains conditional on confirming code provenance: until then, the one-entry-per-student requirement is met for Timothée and Baptiste and **conditional for Alexandre**.

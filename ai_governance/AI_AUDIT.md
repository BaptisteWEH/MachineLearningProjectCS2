# AI Governance — Audit Log (`AI_AUDIT.md`)

> **Governance Rule:** Document at least **4 substantive flaws** detected in AI-generated outputs and corrected by the team (minimum 1 entry per student).

---

## Audit Entry #1 — Continuous Statistics Computed on Sentinel-Coded Categorical Features (`ct_buy`, `t_buy`)

* **Author:** Timothée Soulez Barselo
* **Module / File:** `EDA.ipynb` (Section 2 — Mirage feature glossary & summary statistics)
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
* **Module / File:** `EDA.ipynb` (Section 2 — Player measurements table)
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

## Audit Entry #3 — `[TO FILL: Week 2 — Preprocessing / Baseline Audit]`

* **Author:** Baptiste Wehry
* **Module / File:** `notebooks/02_features_baselines.ipynb`
* **Date:** `[TO FILL]`
* **Severity:** `[TO FILL]`

*(To be completed during Week 2 implementation.)*

---

## Audit Entry #4 — `[TO FILL: Week 3 — Advanced Modeling / SHAP Audit]`

* **Author:** Alexandre Flavigny
* **Module / File:** `notebooks/03_models_shap.ipynb`
* **Date:** `[TO FILL]`
* **Severity:** `[TO FILL]`

*(To be completed during Week 3 implementation.)*

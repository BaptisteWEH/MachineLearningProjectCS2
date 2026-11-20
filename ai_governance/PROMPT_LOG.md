# Prompt Log

Critical AI interactions only (target: 4 to 6 entries, at least 1 per student).
Each entry shows the move from a bare prompt to a constrained prompt.

---

## Entry 1: Dataset schema audit and leakage risks

- **Author:** NAME
- **Date:** YYYY-MM-DD
- **Tool / model:** e.g. Claude, ChatGPT
- **Goal:** Audit the CS2RB schema before any modelling and identify leakage risks.

**Bare prompt (not used as is):**
> Analyze this CS2 dataset.

**Constrained prompt (used):**
> You are auditing the CS2RB v1.0 dataset (one row = one live game state sampled every ~5 s; target `label_ct`, 1 = CT wins the round). Do the following steps in order and do not train any model.
> 1. Load the data in chunks. Report the number of rows, columns, dtypes and memory usage.
> 2. Report the missing-value rate per column and say whether missingness depends on another variable (e.g. plant-related columns before the bomb is planted).
> 3. Report the class balance of `label_ct`, overall and per map.
> 4. Identify the grouping columns (`match_id`, `round_id`) and count rows per round and per match.
> 5. List every column that could leak the outcome (information measured after the snapshot time, or statistics computed on the full dataset).
> 6. Constraints: never use a random row-level split; any split must keep all rows of a `match_id` in one partition; no scaler or imputer may be fitted before the split.
> 7. If a check cannot be done (missing column, memory error), say so explicitly instead of guessing, and propose a match-level subsample.

**What changed vs the bare prompt:** TO FILL after running it.

**What we kept / corrected:** TO FILL (link to the related `AI_AUDIT.md` entry if a flaw was found).

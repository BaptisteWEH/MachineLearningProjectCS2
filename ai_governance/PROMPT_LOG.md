# AI Governance — Critical Prompt Log (`PROMPT_LOG.md`)

> **Governance Rule:** Critical AI interactions only (target: **4 to 6 entries**, at least **1 entry per student**). Each entry documents the move from a bare prompt to a constrained prompt specifying schema, statistical assumptions, and anti-leakage guardrails.

---

## Prompt Log Entry #1 — Iterative Scoping, Metric Justification & Domain Framing (Week 1)

* **Author:** Timothée Soulez Barselo
* **Tool:** Gemini
* **Date:** 2026-11-20
* **Stage / Scope:** Week 1 Project Specification (`report/Week1_Specification.tex`)

### 1. Initial Prompt (Broad / Exploratory)
> Provided the CS2RB GitHub repository, `CS2RB.pdf`, the team roadmap, and the course guidelines (`Project-Guidelines-ML-2026.pdf`, `PROJECT BRIEF GOVERNANCE POLICY.pdf`), and asked for help completing Step 3 (Week 1 scoping in English).

### 2. Human Constraint & Iterative Refinement
When the LLM initially generated a complete one-shot draft, I explicitly rejected full generation and constrained the workflow to a step-by-step co-authoring process:
1. **Structural guidance only:** Requested a clear mapping of which sections of `CS2RB.pdf` and the guidelines to read for each block instead of a pre-written document.
2. **Human-first drafting & domain check:** Wrote my own draft of the Business Scope, then used the AI to refine academic English phrasing, fix terminology (*CS2* instead of *CS:GO*), and strengthen the link to the Data & AI major. Added a specific constraint to include a concise CS2 rules/jargon introduction (CT vs. T, freeze-time, Sites A/B, bomb timers) for non-gamer readers.
3. **Statistical & methodological verification:** Before writing the Problem Formalization, asked for mathematical definitions and trade-offs for **Log-Loss**, **Brier Score**, and **ROC-AUC** (and why accuracy is inappropriate for continuous win probabilities), and verified whether baseline models had to be fixed in Week 1.
4. **Requirements alignment (`LAB4.pdf`):** Uploaded `LAB4.pdf` to audit the draft against the 10 mandatory kick-off sections, adding the **Baseline Strategy** (Logistic Regression + Random Forest), **Dataset Limitations**, and **Initial Work Plan**, then generated a strictly constrained specification prompt (zero fabrication, relative paths only, explicit schema and anti-leakage guardrails) to assemble the repository deliverables.

### 3. Outcome & Verification
* Produced a structured, 100% English Week 1 specification aligned with all 10 sections and the 2–3 page limit of `LAB4.pdf`, with every dataset figure cross-checked directly against `CS2RB.pdf`.

---

## Prompt Log Entry #2 — Statistical Auditing & Anti-Leakage Verification of Teammate's EDA

* **Author:** Timothée Soulez Barselo
* **Tool:** Gemini
* **Date:** 2026-11-20
* **Stage / Scope:** EDA Review & Preprocessing Guardrails (`notebooks/01_ingestion_eda.ipynb`, `ai_governance/AI_AUDIT.md`)

### 1. Constrained Audit Prompt
> Uploaded `EDA.ipynb` and explicitly targeted two suspected methodological issues:
> 1. **Schema & summary statistics check:** Flagged that the Mirage summary table appeared to compute continuous statistics (`Mean`, `Std`) on encoded categorical variables (`ct_buy`, `t_buy`).
> 2. **Anti-leakage validation check:** Flagged that the EDA conclusion mentioned CS2RB's chronological match-level splits without mentioning `GroupKFold`, asking to verify consistency with our team's anti-leakage protocol.
> 3. **Code walkthrough:** Requested a line-by-line explanation of the round-duration boxplot cell (`last_observed_s`) and CS2 gameplay plots (`1.4`–`1.8`) to ensure full team ownership of the EDA.

### 2. Human Judgment & Pushback on AI Output
* When the AI proposed filtering out dead players (`alive == 0`) from *all* individual-player summary statistics (`p0_`–`p9_`), I challenged that recommendation: keeping zero-padded dead slots for `hp`, `side`, and `alive` is meaningful for team-slot health averages, whereas dead-player zeros only distort **spatial and kinematic features** (`x, y, z, yaw, vx, vy`).
* Provided the teammate's `awpy` radar/heatmap code to confirm that downstream spatial plots already filtered on `alive == 1`, then requested an updated fix keeping `KEEP_DEAD_SUFFIXES = {'side', 'alive', 'hp'}` for full notebook consistency.
* Executed the revised `ct_buy`/`t_buy` distribution check on `de_mirage.parquet` and verified empirically that sentinel code `-1.0` accounts for exactly `0.63%` on both sides—matching the `0.63%` missing rate of `ct_equip`/`t_equip`—and `0.0` accounts for `8.80%` (pistol rounds).

### 3. Outcome & Verification
* Logged both verified flaws and empirical checks in `ai_governance/AI_AUDIT.md`.
* Confirmed that combining CS2RB's chronological match-level holdout (`train`/`val`/`test`) with `GroupKFold(by=match_id)` inside the training split guarantees zero data leakage.

---

## Prompt Log Entry #3 — Constrained Week 1 Specification & Governance Assembly

* **Author:** Timothée Soulez Barselo
* **Tool:** Antigravity Agent
* **Date:** 2026-11-20
* **Stage / Scope:** Week 1 Deliverable Assembly & Repo Audit (`report/Week1_Specification.tex`, `requirements.txt`, `ai_governance/`)

### 1. Exact Constrained Prompt
> You are assisting an engineering student team (3 members, Data & AI major) on our Week 1 deliverable for the ML-2026 project.
>
> **1. Context Inspection (Read First):** Before writing or modifying any file, read all reference documents in this workspace (`LAB4.pdf`, `Project-Guidelines-ML-2026.pdf`, `PROJECT BRIEF GOVERNANCE POLICY.pdf`, `converted-document-3.pdf`, `CS2RB.pdf`, `EDA.ipynb`, and existing markdown drafts).
>
> **2. Deliverables to Generate / Update:**
> - Week 1 Project Specification (`report/Week1_Specification.tex` + compiled PDF if LaTeX is installed, otherwise clean Markdown + `.tex` source): strictly 100% English, 2–3 pages max, exact 10 sections from `LAB4.pdf`, concise 4–5 line CS2 rules primer, explicit research question, measurable objectives (beating baselines, CS2RB SOTA ~0.44–0.46, Brier/ECE calibration, SHAP "Coach Mode"), verified CS2RB v1.0 volumetry (4,768,984 live states, 273,053 rounds, 12,742 recordings, 5,725 matches, 7 maps, DOI `10.5281/zenodo.22970589`, CC BY 4.0), verified EDA findings (`ct_buy`/`t_buy` `-1` sentinel = 0.63% matching `ct_equip`/`t_equip` NaNs), explicit rejection of external Elo/economy merging, concrete limitations, Logistic Regression + Random Forest baselines treating `ct_buy`/`t_buy` as categorical (`-1` = unknown), Log-Loss clipped to $[10^{-6}, 1-10^{-6}]$ + Brier/ROC-AUC, strict anti-leakage protocol (no random row splits or `win_reason`, CS2RB chronological 70/15/15 + `GroupKFold` by `match_id`, `Pipeline` fitted on train folds only), and 3-module work plan.
> - Repository Structure & Governance Verification: match exact required hierarchy (`requirements.txt`, `notebooks/` or `src/`, `report/`, `ai_governance/CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md`) without overwriting teammate work (`EDA.ipynb`, git history), and ensure `AI_AUDIT.md` includes the two verified EDA entries.
>
> **3. Strict Guardrails:** Zero fabrication (every count/percentage/metric verified directly against `CS2RB.pdf` and `EDA.ipynb`, no model training in Week 1); no generic boilerplate; relative paths only; end with a Verification Checklist.

### 2. Outcome & Verification
* Generated [report/Week1_Specification.tex](../report/Week1_Specification.tex) and [report/Week1_Specification.md](../report/Week1_Specification.md) covering all 10 `LAB4.pdf` sections in English, verified for LaTeX syntax (balanced braces, escaped `%`/`_`) and zero absolute paths.
* Cross-checked all dataset counts against `data/dataset_manifest.json` and `CS2RB.pdf`, and all Mirage EDA numbers against `EDA.ipynb` Cell 34 outputs.
* Aligned the GitHub repository structure (`requirements.txt`, `notebooks/01_ingestion_eda.ipynb`, `report/`, `ai_governance/`) with the mandatory Moodle archive hierarchy.

---

## Prompt Log Entry #4 — `[TO FILL: Week 2 — Feature Engineering & Leak-Free Pipeline Prompt]`

* **Author:** Baptiste Wehry
* **Date:** `[TO FILL]`
* **Stage / Scope:** Week 2 — Data Preparation & Baselines (`notebooks/02_features_baselines.ipynb`)
* **Constraints Enforced:** `[TO FILL: schema, One-Hot Encoding for ct_buy/t_buy with -1 as unknown, GroupKFold by match_id, Pipeline fit on train folds only]`
* **Outcome & Verification:** `[TO FILL]`

---

## Prompt Log Entry #5 — `[TO FILL: Week 3 — Advanced Models, Calibration & SHAP Prompt]`

* **Author:** Alexandre Flavigny
* **Date:** `[TO FILL]`
* **Stage / Scope:** Week 3 — Advanced Models & SHAP (`notebooks/03_models_shap.ipynb`)
* **Constraints Enforced:** `[TO FILL: Log-Loss clipping [1e-6, 1-1e-6], chronological validation early stopping, Brier/ECE calibration, TreeSHAP non-causal caveat]`
* **Outcome & Verification:** `[TO FILL]`

# AI Governance — Critical Prompt Log (`PROMPT_LOG.md`)

> **Governance Rule:** Critical AI interactions only (target: **4 to 6 entries**, at least **1 entry per student**). Each entry documents the move from a bare prompt to a constrained prompt specifying schema, statistical assumptions, and anti-leakage guardrails.

> **Note (2026-12-09):** Week 1 prompts (entries #1–#3, #6) quote `EDA.ipynb` as it was named at the time in the shared working folder. That notebook has since been cleaned up and lives in this repo as `notebooks/01_ingestion_eda.ipynb`; the old `EDA.ipynb` in the sibling `CS2-ML-Project` folder is obsolete and disregarded. Historical entries are intentionally left unmodified.

---

## Prompt Log Entry #1 — Iterative Scoping, Metric Justification & Domain Framing (Week 1)

* **Author:** Timothée Soulez Barselo
* **Tool:** Gemini
* **Date:** 2026-11-20
* **Stage / Scope:** Week 1 Project Specification (`report/Week1_Report/Week1_Specification.tex`)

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
* **Stage / Scope:** Week 1 Deliverable Assembly & Repo Audit (`report/Week1_Report/Week1_Specification.tex`, `requirements.txt`, `ai_governance/`)

### 1. Exact Constrained Prompt
> You are assisting an engineering student team (3 members, Data & AI major) on our Week 1 deliverable for the ML-2026 project.
>
> **1. Context Inspection (Read First):** Before writing or modifying any file, read all reference documents in this workspace (`LAB4.pdf`, `Project-Guidelines-ML-2026.pdf`, `PROJECT BRIEF GOVERNANCE POLICY.pdf`, `converted-document-3.pdf`, `CS2RB.pdf`, `EDA.ipynb`, and existing markdown drafts).
>
> **2. Deliverables to Generate / Update:**
> - Week 1 Project Specification (`report/Week1_Report/Week1_Specification.tex` + compiled PDF if LaTeX is installed, otherwise clean Markdown + `.tex` source): strictly 100% English, 2–3 pages max, exact 10 sections from `LAB4.pdf`, concise 4–5 line CS2 rules primer, explicit research question, measurable objectives (beating baselines, CS2RB SOTA ~0.44–0.46, Brier/ECE calibration, SHAP "Coach Mode"), verified CS2RB v1.0 volumetry (4,768,984 live states, 273,053 rounds, 12,742 recordings, 5,725 matches, 7 maps, DOI `10.5281/zenodo.22970589`, CC BY 4.0), verified EDA findings (`ct_buy`/`t_buy` `-1` sentinel = 0.63% matching `ct_equip`/`t_equip` NaNs), explicit rejection of external Elo/economy merging, concrete limitations, Logistic Regression + Random Forest baselines treating `ct_buy`/`t_buy` as categorical (`-1` = unknown), Log-Loss clipped to $[10^{-6}, 1-10^{-6}]$ + Brier/ROC-AUC, strict anti-leakage protocol (no random row splits or `win_reason`, CS2RB chronological 70/15/15 + `GroupKFold` by `match_id`, `Pipeline` fitted on train folds only), and 3-module work plan.
> - Repository Structure & Governance Verification: match exact required hierarchy (`requirements.txt`, `notebooks/` or `src/`, `report/`, `ai_governance/CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md`) without overwriting teammate work (`EDA.ipynb`, git history), and ensure `AI_AUDIT.md` includes the two verified EDA entries.
>
> **3. Strict Guardrails:** Zero fabrication (every count/percentage/metric verified directly against `CS2RB.pdf` and `EDA.ipynb`, no model training in Week 1); no generic boilerplate; relative paths only; end with a Verification Checklist.

### 2. Outcome & Verification
* Generated [report/Week1_Report/Week1_Specification.tex](../report/Week1_Report/Week1_Specification.tex) and [report/Week1_Report/Week1_Specification.md](../report/Week1_Report/Week1_Specification.md) covering all 10 `LAB4.pdf` sections in English, verified for LaTeX syntax (balanced braces, escaped `%`/`_`) and zero absolute paths.
* Cross-checked all dataset counts against `data/dataset_manifest.json` and `CS2RB.pdf`, and all Mirage EDA numbers against `EDA.ipynb` Cell 34 outputs.
* Aligned the GitHub repository structure (`requirements.txt`, `notebooks/01_ingestion_eda.ipynb`, `report/`, `ai_governance/`) with the mandatory Moodle archive hierarchy.

---

## Prompt Log Entry #4 — From Code Comprehension to a Constrained Audit of the M2 Baseline Notebook (Week 2)

* **Author:** Baptiste Wehry
* **Tool:** Claude Code (VS Code extension)
* **Date:** 2026-12-09
* **Stage / Scope:** Week 2 — `notebooks/02_features_baseline.ipynb` (my module, M2), written with Claude → `ai_governance/AI_AUDIT.md` Entry #3; follow-ups: Week 2 report (§5) and Week 3 report (§6)

### 1. Initial Prompts (summarised — exploratory, comprehension-oriented)

Before auditing, I made sure I could defend every line of my own notebook. With the cells selected in the IDE, I asked the assistant to:
1. Walk me through the preprocessing cell (`make_features`, `make_preprocessor`) line by line;
2. Clarify whether the string cast applies only to the `-1` sentinel or to every buy code;
3. Justify the choice of Log-Loss as the primary metric (and its unit), then explain the Brier Score, the round-weighted Log-Loss and ROC-AUC.

### 2. Constrained Prompt (verbatim)

> Review my Week 2 notebook notebooks/02_features_baseline.ipynb (Module M2). Do not modify any file.
>
> 1. Leakage: check that no identifier, label_ct or win_reason is used as a feature, that all preprocessing is fitted on the training data only (inside the Pipeline), and that the test set is never used.
> 2. Metrics: check that every Log-Loss uses the CS2RB clipping [1e-6, 1-1e-6], and explain what each metric in section 6 measures.
> 3. Comparability: list what differs between these baselines and the LightGBM model in notebook 03.
>
> For each problem found: cell number, evidence from the code, and a suggested fix (not applied). Say clearly if something cannot be verified from the code.

### 3. Human Judgment on the AI Output

1. **Buy encoding verified against the code:** the whole column is cast (`pd.to_numeric(...).fillna(-1).astype(int).astype(str)`). Only `fillna(-1)` is specific to missing values, and it merges `NaN` into the existing `-1` sentinel before One-Hot Encoding. This is consistent with Audit #1.
2. **Metrics I can recompute and defend from the cell-22 table:**
   * Log-Loss is in nats per snapshot; $\ln 2 = 0.693$ is the coin-flip reference, matched by the constant baseline (0.6925);
   * $e^{-0.4573} \approx 0.63$: Logistic Regression gives, on average (geometric mean), 63% probability to the actual outcome;
   * Brier skill vs. constant: $1 - 0.1540/0.2497 \approx 38\%$.
3. **An AI explanation rejected as unproven:** the assistant attributed the lower round-weighted Log-Loss (0.4347 vs. 0.4573) to "short rounds being easier". I treat this as a hypothesis to test (Log-Loss by round-length bin), not as a result for the report.
4. **Decisions kept under my control:** no fix was applied by the AI. I chose to document the findings first (Audit #3) and to schedule the full-data re-run myself.

### 4. Outcome & Verification

* **Leakage — no issue found:** `FEATURES` holds only the 28 team aggregates, and cell 11 asserts that no identifier, `label_ct` or `win_reason` is among them. Preprocessing is fitted inside the `Pipeline` on the training partition only. The constant baseline uses the training prior. Subsampling is by complete matches, and test rows are discarded right after loading.
* **Two findings confirmed and documented in Audit #3:** (a) the baseline scores are exported without their 200,000-snapshot training cap, so the baseline → LightGBM comparison mixes model, data size (200,000 vs. 558,888 snapshots) and feature set (28 vs. 33 features); (b) the per-phase Log-Loss (cell 30) is unclipped, unlike cell 22.
* **Cross-module finding:** notebook 03's `metrics()` also computes Log-Loss without CS2RB clipping, reported to Module M3.
* **Stated as unverifiable from the code:** that the saved outputs match the current code (no local re-run), the frozen chronology of `splits.parquet` (checked by `verify_splits()` in `src/data.py`), and whether the Random Forest outputs exact 0/1 probabilities.
* **Gap vs. specification identified:** the 10-bin ECE (§9) is not yet computed.
* Governance text drafted with Claude Code from this session, reviewed and validated by me before being added to the repository.

### 5. Follow-up Interaction — Constrained Drafting of the Week 2 LaTeX Report

Same session, same tool. I reused the verified results above to draft the Week 2 deliverable (`report/Week2_Report/Week2_Report.tex`).

**Constrained prompt (translated from French; course PDFs `LAB5-FullProject.pdf` and `Project-Guidelines-ML-2026.pdf` attached):**

> Write our weekly reports in LaTeX based on the report we already wrote.Use alsothe attached instructions and our actual code. Check that every instruction is respected, then run a separate verification agent on the result. Include screenshots of the graphs we produced on our data, and reuse our based promtp. The PDF must be clear, not overloaded, and not too specific. Ask me your questions before writing.

**My decisions on the AI's clarifying questions:**

| AI question | My decision | Why |
|---|---|---|
| Items required by the instructions but missing from our code (AutoML v0.1, state of the art) | State of the art taken from the CS2RB reference results; our pipeline described as v0.1, with its missing parts (hyperparameter search, feature selection) listed as next steps | No invented results |
| Test-set scores (notebook 03 prints "Final test not run") | **Validation results only** | Test-set provenance not reproducible yet |
| Scope | Week 2 report only for now | Week 3 work still in progress |
| Compilation | Overleaf (no local LaTeX) | Reproducible for the whole team |

**Verification:**

* All figures were extracted directly from the executed notebooks (01, 02), not redrawn.
* An independent verification agent found no numeric error. It flagged 13 issues, including: likely over 3 pages; two data-quality claims resting on unexecuted notebook cells; an over-confident "best baseline" claim without confidence intervals; underfitting, correlations and outliers not discussed; and a wrong title for the CS2RB reference.
* All flagged issues were fixed before compiling. The final page count and rendering are checked on Overleaf.

### 6. Follow-up Interaction — Constrained Drafting of the Week 3 LaTeX Report

Same tool (Claude Code, VS Code extension), 2026-12-11. I used it to draft the Week 3 deliverable (`report/Week3_Report/Week3_Report.tex` + `.pdf`), from the M3 results of `notebooks/03_advanced_models.ipynb`.

**Prompt (translated from French and rephrased for clarity; course PDFs `LAB5-FullProject.pdf` and `Project-Guidelines-ML-2026.pdf` attached):**

> These are the official course instructions. Write our Week 3 report (Model Development and Experiments) in LaTeX, in the same format, tone and length as the Week 2 report. Before writing, read our final report and notebook 03, and check that every Week 3 requirement of the brief is covered (limits of v0.1, advanced models, learning/testing plan, ensemble, out-of-course algorithm justified by a paper, comparison with the baseline, critical analysis). Every number must come from the executed notebook. Then compile it to PDF.

**Constraints carried over from the Week 2 prompt and applied:** validation results only (the frozen test set is never quoted for the new models); no invented results; figures taken from our executed notebooks; clear and not overloaded.

**What the AI did, and what I checked:**

| Step | Check / decision |
|---|---|
| Mapped the 8 points of Guidelines "Step 3" and the Week 3 criteria of LAB5 to six report sections | Checked against both PDFs |
| Took every number from the saved outputs of notebook 03 (cells 16, 20, 24, 28, 32, 35, 38, 41) | All values match the notebook and the final report |
| Raised a point that was not in the final report: the GridSearchCV optimum (15 leaves) lies on the **edge** of the grid, and CV Log-Loss rises with tree size (0.4616 → 0.4678 → 0.4791) | Kept as a limitation and a Week 4 action (extend the grid) |
| Kept SHAP, error analysis and the test-set evaluation out of the report | My decision: these are Week 4 work |
| Self-corrected two unverified statements before delivery: "GRUs have fewer parameters than LSTMs" (not what Chung et al. claim) and "about 10–20 snapshots per round" (a guess) | Replaced by "as well as LSTMs, with a simpler design" and by the measured average (558,888 / 33,465 ≈ 17 snapshots per round) |
| Compiled with Tectonic 0.17.0, fixed an overfull table and merged two figures to keep 4 pages; checked every page visually | I reviewed and validated the final PDF |

**Repository and governance edits in the same session:** at my request, the same tool also reorganised `report/` (one folder per week, final PDF at `report/Report_Group_DIA3.pdf` as required by the Moodle structure, oral-defence slides added), reconciled the `round_num` ablation status across `AI_AUDIT.md`, `PROMPT_LOG.md` and the final report after checking the executed notebook in git history (`792b85f`, cell 19), rephrased the prompts of Entry #5 (labelled as rephrased), clarified the AI provenance of Audit Entry #4, and updated `CONTRIBUTIONS.md` and `README.md`. I requested and reviewed each change.

---

## Prompt Log Entry #5 — Alexandre: Shared feature contract, leakage controls and `round_num` ablation

**Date:** 9 December 2026  
**AI system:** ChatGPT  
**Module:** Notebook 03 (`03_spatiotemporal_sequences`) and notebook 04 (`04_final_analysis`)  
**Task:** Review and correct AI-assisted modeling notebooks after teammate feedback about duplicated feature definitions and comparability with the CS2RB paper.

### Traceable user prompts (translated from French and rephrased for clarity)

The three instructions below come from the accessible conversation. They were short, informal messages in French; they are given here in a clearer English form, with the same content and order.

> **1. Identify the right version and fix the review findings.** "Here is our shared Drive with all the notebooks. There are several versions of each one: identify which version is the current one, then help me fix the problems raised in the team review (duplicated feature definitions, comparability with the CS2RB paper)."

> **2. Check my changes.** "I have added the files you asked for. Check them and update the notebooks to match these changes."

> **3. Verify against the reviewer's request.** "I have executed the updated notebooks. Check that what I did matches what Timothée asked for, and help me write this interaction up properly for the prompt log."

The earlier project-development chat is no longer accessible. These are **the actual available user instructions**, rephrased but not extended: no constraint was added to them. The schema restrictions below describe the **requirements used and verified during the subsequent review**, rather than claiming they all appeared in the original wording.

### Specification and guardrails applied during the review

- **Data schema:** Shared `src/data.py` exposes `TEAM_FEATURES` (28 team aggregates), `PLAYER_FEATURES` (100 player-slot columns), `FEATURE_COLUMNS` (128 total), and `CONTEXT_COLUMNS = ['round_num']`. The supervised label is `label_ct`.
- **Availability at inference time:** Do not use identifiers such as `demo_id`, `match_id`, `tick`, or `fe_tick` as predictors. Exclude the outcome label and post-round `win_reason`. The round number is known at prediction time, but its predictive value must be tested rather than assumed.
- **Feature consistency (historical requested fix):** Replace manually duplicated lists in the historical notebooks 03 and 04 with `list(cs2data.TEAM_FEATURES)` and obtain context fields through `cs2data.CONTEXT_COLUMNS`. This describes the requested correction for the historical Drive copies, **not the exact implementation of every current GitHub notebook**.
- **Leakage prevention:** Retain the supplied match-disjoint training, validation and test partitions; never tune on the final test partition. Treat matches, not snapshots, as the independent unit for grouped evaluation.
- **Statistical comparison:** On the **same training and validation rows**, use the same model-generation function, hyperparameters and feature preparation, varying only the inclusion of `round_num`. Report log-loss (primary), Brier score and ROC-AUC. Do not equate small differences with established statistical significance.
- **Reproducibility:** Retain the feature contract, the existing notebook setup, deterministic settings and a disabled final-test flag until model selection is frozen.

### AI-produced assistance and human review

ChatGPT reviewed the historical notebook versions in the shared Drive, proposed central feature imports, and provided separately named corrected copies. Alexandre uploaded the shared `src/data.py` contract and executed those copies in Colab; their saved outputs were reviewed on 9 December 2026. **Current repository status differs:** `notebooks/04_final_analysis_contract_ready.ipynb` imports the centralized feature list, while `notebooks/03_advanced_models.ipynb` declares the same 28 names locally and conditionally checks them against `src/data.py`. Centralization is therefore not claimed as complete for current Notebook 03.

### Verifiable evidence

| Check | Evidence in executed notebook | Result |
|---|---|---|
| Historical corrected copies | Earlier Notebook 03 and 04 copies used the shared contract and produced saved outputs | Verified for those Drive copies; not identical to current GitHub files |
| Current repository files | Notebook 03 has a local feature list with a conditional equality assertion; Notebook 04 imports the shared list | Partially centralized, with consistency check |
| Dataset partitions | Notebook 03 reports 558,888 training and 120,535 validation snapshots; 120,289 test snapshots reserved | Confirmed in saved output |
| Feature ablation | Historical spatiotemporal Notebook 03, *Validation ablation — impact of `round_num`* | Available only for historical experiment, not rerun in current `03_advanced_models.ipynb` |
| Final test (historical copy) | Earlier Notebook 03 `RUN_FINAL_TEST = False` | `Final test not run` in that run; current `03_advanced_models.ipynb` also excludes test rows |

**Mirage validation ablation (same model and data, one feature changed):**

| Configuration | Log-loss ↓ | Brier ↓ | ROC-AUC ↑ |
|---|---:|---:|---:|
| Without `round_num` | 0.44498 | 0.15012 | 0.86117 |
| With `round_num` | 0.44539 | 0.15029 | 0.86085 |

**Interpretation:** Adding `round_num` did not improve any reported metric in **this historical validation run**. The observed log-loss difference (with minus without) is +0.000414. No dedicated bootstrap confidence interval was obtained for this ablation, so a robust or significant effect is **not** claimed. The feature was **not globally removed** from the later models, and this result is not to be presented as a fresh experiment in the final Notebook 03.

### Limitations and follow-up

This entry demonstrates a constrained **review iteration**, not the exact original wording of a now-unavailable development prompt. The original source of every manually duplicated line has not been independently established. Some locally constructed player subsets remain in the notebooks; these are not claimed to be fully centralized. A fresh end-to-end rerun from a clean environment and/or a new, truly independent test is distinct from merely inspecting saved output.

**References:** `src/data.py`; historically executed Drive copies (`03_spatiotemporal_sequences_contract_ready.ipynb` and `04_final_analysis_contract_ready.ipynb`), the Notebook 03 copy also committed in `792b85f` (ablation in cell 19; removed in `809f501`, recoverable from git history); current repository files `notebooks/03_advanced_models.ipynb` and `notebooks/04_final_analysis_contract_ready.ipynb`.


### Final submission review (11 December 2026)

Alexandre asked ChatGPT to review the final scientific report and the three governance/reproducibility criteria. He requested small corrections while retaining the team's writing and asked that the latest team commit be checked before modifying files. Verbatim excerpt: “actually my teamate pushed and changed the github so verify it before modifying please”. The subsequent request was “ok then let's do those changes quickly those three to get 14/14 fast”.

The review used the current repository and existing saved outputs rather than generating new results. The AI-assisted edits correct the distinction between LightGBM and the XGBoost reference, the interpretation of match dependence and confidence intervals, the calibration discussion, and the limitations of sequence and snapshot models. They preserve the historical round-number ablation and the validation/test distinction. The original model settings, measured scores, notebook code and test protocol are unchanged. The review also produced a structural Python verifier and a proposed CPU dependency profile; the latter is not yet a verified installation.

Alexandre ran the verifier locally on Windows with Python 3.12.10 and reported zero failed checks: 35/35, 15/15, 21/21 and 14/14 counted code-cell executions, with zero saved Python errors. The documentation and verifier were pushed in commit `3e973c6`. This establishes the archive's structural consistency, not a clean dependency installation or a fresh notebook run. The AI-assisted final report revision and further verification documentation are disclosed here as a follow-up to Entry #5, not a seventh high-stakes prompt or an invented historical AI interaction.

---

## Prompt Log Entry #6 — M1 Anti-Leakage: human-constrained audit → validated plan → verified implementation (Week 1 close)

* **Author:** Timothée Soulez Barselo
* **Tool:** Mistral Vibe (CLI agent)
* **Date:** 2026-12-08
* **Stage / Scope:** Module M1 — `src/data.py` (new), `notebooks/01_ingestion_eda.ipynb` §10 (+9 cells), `.gitignore`; commit `869f891` on `origin/main`

### 1. Initial prompt (verbatim)
> "RÈGLE STRICTE : n'édite et ne crée AUCUN fichier pour l'instant. Fais d'abord l'audit et pose-moi tes questions /
> propose un plan avant d'implémenter quoi que ce soit."
> Audit checklist supplied with it: notebook structure (PNG outputs skipped), diff vs `EDA.ipynb`, repo + parquet schemas,
> and the 3 M1 deliverables (RAM-safe ingestion, quantified quality audit, anti-leakage protocol: column contract,
> frozen 70/15/15 split verification, GroupKFold by `match_id`).

### 2. My decisions (human) that constrained the AI
| # | My decision | Consequence on the work |
|---|---|---|
| 1 | No file created/edited before audit + plan + my validation | AI ran read-only scripts only; nothing written until my approval |
| 2 | I answered the 7 scoping questions myself | Kept auto-discovery (no symlink); check all 7 maps; `random_state=42` everywhere; `map_name` among the 8 excluded columns; strict asserts for structure, reported rates for measurements; code goes in `src/data.py` + notebook §10; report both state- and round-weighted rates |
| 3 | "Go" = my approval of the proposed plan | Implementation started only then, strictly within the validated scope |
| 4 | Notebook 02 (M2) left to Baptiste | I did not touch another member's module (ownership per CONTRIBUTIONS.md) |
| 5 | Pull before push; push only on my explicit request | `git pull --ff-only` first (caught upstream commits adding `notebooks/02_features_baseline.ipynb`, `03_tactical_models.ipynb`, `04_model_interpretation.ipynb` — no conflict); one commit `869f891`; one push to `origin/main` |
| 6 | Keep the `Co-Authored-By: Mistral Vibe` trailer in the commit | AI use stays disclosed (brief: undisclosed AI use = −4 pts); refused amend + force-push to remove it |

### 3. What the AI produced under these constraints
- `src/data.py`: column contract (28 team + 100 player + 8 excluded = 136, asserted), RAM-safe per-map loaders,
  `verify_splits` (7 maps), `verify_state_coverage`, `group_kfold_folds` (GroupKFold by `match_id`, disjoint + full-coverage asserts), `RANDOM_STATE = 42`.
- Notebook §10, 9 cells appended / 0 modified: contract assert on the real schema; 7-map split verification tables;
  GroupKFold folds on Mirage train (1,574 matches → 5 folds); quantified audit with hard mask-equality asserts —
  (a) `-1` == equip-NaN mask (0.63 % round-weighted), (b) `t_*_dA/B` NaN == `t_alive==0 & planted` (1.83 %),
  (c) dead slots 21.45 % zero-padded, cos²+sin²=0.
- `.gitignore`: `.ipynb_checkpoints/`.

### 4. Verification & outcome (all checked before the commit)
- Notebook still valid nbformat (105 cells); diff vs previous commit is 100 % additive (cells 0–95 identical in source/outputs/metadata).
- The 4 new code cells were re-executed standalone on the real data: every assert passes; measured rates match the spec (~0.63 % / ~1.83 % / ~21 %).
- Push done: `origin/main = 869f891`, clean working tree.
- Flagged to the team: notebook 02 duplicates the feature list and split check inline → should import `src.data` instead (single source of truth).

---

**Completion check (9 December 2026):** All six entries contain material (six documented interactions, within the 4–6 target), and each student has at least one entry: Timothée (#1, #2, #3, #6), Baptiste (#4) and Alexandre (#5). Entries #4 and #5 state whether each prompt is verbatim, summarised or rephrased, and do not invent unrecoverable messages. Entry #4 also discloses the AI-assisted drafting of the Week 2 and Week 3 reports (§5, §6). Entry #5 also distinguishes historical executed copies from active GitHub notebooks, and does not claim complete feature-list centralization or unperformed ablation/bootstrap work.

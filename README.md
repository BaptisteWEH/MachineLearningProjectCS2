# Real-Time Round-Win Probability Prediction & Tactical Explainability ("Coach Mode") in Counter-Strike 2

**ESILV A4 — Machine Learning Project (ML-2026) | Data & AI Engineering Major**

## Overview

This project estimates calibrated, real-time Counter-Terrorist (CT) round-win probabilities $\hat{P}(y=1 \mid x_t)$ from live professional *Counter-Strike 2* (CS2) telemetry and uses **SHAP** (*SHapley Additive exPlanations*) to decompose instantaneous *Win Probability Swings* into actionable tactical factors ("Coach Mode").

- **Dataset:** [CS2RB v1.0](https://doi.org/10.5281/zenodo.22970589) (William Bishop, Sept. 2026 — CC BY 4.0; [reference code](https://github.com/williambishop-research/cs2rb)) — **4,768,984** live states, **273,053** rounds, **12,742** recordings, **5,725** matches across 7 competitive maps.
- **Primary Metrics:** Log-Loss (clipped to $[10^{-6}, 1 - 10^{-6}]$), Brier Score, 10-bin ECE, and ROC-AUC.
- **Anti-Leakage Protocol:** Frozen chronological match-level splits (`70% / 15% / 15%`), `GroupKFold` by `match_id` on training data only, and all preprocessing fitted strictly inside `scikit-learn` `Pipeline` on training folds (`random_state=42`).

## Repository Structure

```text
MachineLearningProjectCS2/
├── requirements.txt                    # Pinned Python dependencies
├── notebooks/
│   └── 01_ingestion_eda.ipynb          # Week 1: 7-map & Mirage EDA (relative paths only)
├── src/                                # Modular preprocessing & modeling code (Weeks 2-4)
├── report/
│   ├── Week1_Specification.tex         # Week 1 Project Specification (LaTeX, 10 sections)
│   └── Week1_Specification.md          # Week 1 Project Specification (Markdown mirror)
└── ai_governance/
    ├── CONTRIBUTIONS.md                # 3-module ownership matrix
    ├── PROMPT_LOG.md                   # Constrained AI prompts log
    └── AI_AUDIT.md                     # Verified AI error audit & fixes
```

## Setup & Data Placement

Dataset Parquet files are excluded from Git (`.gitignore`). To run the notebooks locally:

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `cs2rb_v1_data.zip` from [Zenodo (`doi:10.5281/zenodo.22970589`)](https://doi.org/10.5281/zenodo.22970589) and extract its contents into `data/` at the repository root (`data/states/de_*.parquet`, `data/matches.parquet`, `data/rounds.parquet`, `data/splits.parquet`).
3. Run `notebooks/01_ingestion_eda.ipynb` (uses dynamic relative path resolution from either repo root or `notebooks/`).

## Team & Module Ownership

| Module | Owner | Main File |
| :--- | :--- | :--- |
| **1. Data & Anti-Leakage** | Timothée Soulez Barselo | `notebooks/01_ingestion_eda.ipynb` |
| **2. Features & Baselines** | Baptiste Wehry | `notebooks/02_features_baselines.ipynb` |
| **3. Advanced Models & SHAP** | Alexandre Flavigny | `notebooks/03_models_shap.ipynb` |

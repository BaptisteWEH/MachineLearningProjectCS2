# Reproduction guide — CS2RB / DIA3

Baseline reviewed: GitHub `main` at `42b4d9e6c567128979ce05b485c8972df3f3db0c` (11 December 2026). This guide supplements the README; it does not claim a new notebook execution.

## Data and environment

Use Python 3.13, the original CS2RB v1.0 dataset (https://doi.org/10.5281/zenodo.22970589), and the project root as the working directory. Place all seven `de_*.parquet` files in `data/states/`, and `splits.parquet`, `rounds.parquet` and `matches.parquet` in `data/`. The large data files are not included in the repository. Notebook 01 requires all seven maps; the modeling notebooks focus on Mirage. The partition is the dataset's existing chronological per-map split. Do not select or tune models on test rows.

### Original CUDA profile

The existing `requirements.txt` is preserved, including `torch==2.14.1+cu130`, as recorded for the GRU experiment. In a new virtual environment, run:

```bash
python -m venv .venv
# activate .venv (Windows PowerShell: .venv\Scripts\Activate.ps1; Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m pip check
python verify_submission.py --environment --data
```

A compatible CUDA 13 NVIDIA environment is required for GPU acceleration. The CPU/GPU numerical results may differ. Fixed seeds do not guarantee bitwise determinism across hardware.

### CPU profile (verified on Windows)

Use a disposable local clone/copy of the repository, not the canonical submission. Copy `requirements-cpu.txt` over `requirements.txt` **in that disposable copy only**: Notebooks 01–03 explicitly install the root `requirements.txt`, so installing a CPU wheel first without replacing this local file is insufficient. Verify that a compatible `torch==2.14.1+cpu` wheel exists for your Python and platform. If installation fails, record the error rather than claiming success; choose and document an actually available CPU wheel only after testing it. The original CUDA requirements and saved outputs must stay unchanged.

```bash
# In disposable clone; Windows: Copy-Item requirements-cpu.txt requirements.txt
cp requirements-cpu.txt requirements.txt
python -m venv .venv
# activate .venv as above
python -m pip install -r requirements.txt
python -m pip check
python verify_submission.py --environment --data
```

Notebook 04 currently installs LightGBM and SHAP without explicit pins in its setup cell; the preinstalled versions in the chosen environment should be checked after execution. Colab Drive fallbacks are optional; use the local dataset layout for an independent reproduction.

## Evidence and verification

At the reviewed commit, saved notebook execution counts were 35/35, 15/15, 21/21 and 14/14, respectively, and no saved Python error outputs were present. Notebook 01 includes saved column-contract, split/coverage, grouped-fold and sentinel checks. These are inspection results, not a clean rerun. Run `python verify_submission.py` to repeat the structural inspection; `--environment` checks package imports, pins and `pip check`; `--data` checks metadata and feature contracts. No option scores the held-out test set.

For full reproduction, run the notebooks in numeric order in the verified environment; save outputs and record any differences in the validation metrics. Notebook 04's archived test table is historical, not a new held-out evaluation. Do not run any final-test gate as part of environment checks.

Capture the actual results, including the Python version, OS, profile, dependency checks and date, in a small text log. A passed import/metadata check is not equivalent to executing the full modeling pipeline. Only describe a clean installation or full rerun as verified once it actually succeeds.

## Local structural verification (11 December 2026)

Alexandre ran `python verify_submission.py` on Windows with Python 3.12.10. Result: 0 failed checks, with 35/35, 15/15, 21/21 and 14/14 counted code-cell executions and no saved Python errors. The recorded model-training environment uses Python 3.13; Python 3.12.10 was used only for the dependency-free structural check. No models were fitted and no held-out test predictions were produced.

For a CPU installation smoke test, create a fresh virtual environment with Python 3.13 and install `requirements-cpu.txt` without changing the tracked CUDA profile. Run `python verify_submission.py --environment --requirements requirements-cpu.txt` with that environment's Python. This checks package versions/imports and dependency consistency. If the CPU wheel or another pin is unavailable, record the failure. For a full notebook rerun, follow the separate disposable-copy procedure above. The CPU installation has now been verified; see the results below. A full notebook rerun remains unverified.


## Clean CPU environment verification (11 December 2026)

- Platform: Windows
- Python: 3.13.17
- Profile: requirements-cpu.txt
- All 12 pinned dependencies installed and imported successfully.
- SHAP 0.47.1 verified.
- PyTorch 2.14.1+cpu verified.
- pip check: no broken requirements.
- PyTorch tensor smoke test: 3.0.
- Notebook structural checks: 85/85 counted executions.
- Saved Python errors: 0.
- Total failed checks: 0.

The CPU environment was successfully installed and verified in a
fresh virtual environment by Alexandre Flavigny. This verification
supersedes the installation-status limitation recorded when the final
scientific report was compiled. No models were retrained, and no new
held-out test predictions were generated.

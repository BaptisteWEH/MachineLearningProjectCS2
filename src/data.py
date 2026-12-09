"""Module M1 — Data & Anti-Leakage: reusable, RAM-safe ingestion and split verification.

CS2RB v1.0 (https://doi.org/10.5281/zenodo.22970589) — ESILV A4, ML-2026.
Shared by notebooks 01 (M1, this module), 02 (M2) and 03 (M3): everyone imports the
same column contract, loaders and split checks instead of copy-pasting cells.

Anti-leakage protocol enforced here:
- features are the 128 contract columns (28 team aggregates + 100 player slots)
  plus the match-context column ``round_num`` (known live at time t, kept as a
  feature); identifiers, the target, post-round metadata and the map name are
  never fed to a model;
- frozen chronological per-map 70/15/15 splits from ``data/splits.parquet`` are
  *verified*, never re-created (comparability with the CS2RB reference scores);
- cross-validation on the training partition only, via ``GroupKFold`` by
  ``match_id`` (deterministic; ``RANDOM_STATE`` seeds every downstream estimator).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42  # single seed for every estimator / sampler / shuffle downstream

MAPS = (
    "de_ancient", "de_anubis", "de_dust2", "de_inferno",
    "de_mirage", "de_nuke", "de_overpass",
)

ROUND_KEYS = ["demo_id", "round_num"]  # two columns identify a round

# ---------------------------------------------------------------------------
# Column contract: 136 columns = 28 team aggregates + 100 player slots + 8 excluded
# ---------------------------------------------------------------------------

#: Identifiers / grouping keys — never model features (they would let a model
#: memorize matches and leak across partitions: quasi-unique per snapshot/match).
ID_COLUMNS = ["demo_id", "match_id", "tick", "fe_tick"]

#: Match context known live at time t (current round number) — NOT an identifier,
#: bounded and shared by all matches, so it cannot memorize a match. Kept as a
#: model feature: pistol/anti-eco rounds, score momentum, match point, overtime.
CONTEXT_COLUMNS = ["round_num"]

#: Target: 1 if CT eventually wins the round.
TARGET = "label_ct"

#: Post-round metadata: known only after the round ends -> leakage if used as a feature.
POST_ROUND_COLUMNS = ["win_reason"]

MAP_COLUMN = "map_name"

#: The 7 columns excluded from the feature matrix.
EXCLUDED_COLUMNS = ID_COLUMNS + [TARGET] + POST_ROUND_COLUMNS + [MAP_COLUMN]

#: 28 team-level aggregates, precomputed per snapshot.
TEAM_FEATURES = [
    "ct_alive", "t_alive", "ct_hp", "t_hp",
    "elapsed_s", "planted", "time_since_plant", "site_a", "site_b",
    "ct_equip", "t_equip", "ct_buy", "t_buy", "is_pistol",
    "ct_min_dA", "ct_min_dB", "t_min_dA", "t_min_dB",
    "ct_mean_dA", "ct_mean_dB", "t_mean_dA", "t_mean_dB",
    "ct_spread", "t_spread", "ct_on_site", "t_on_site",
    "ct_z_spread", "t_z_spread",
]

PLAYER_SLOTS = [f"p{i}" for i in range(10)]  # 5 CT + 5 T, living players first
PLAYER_SUFFIXES = ["side", "x", "y", "z", "cos_yaw", "sin_yaw", "hp", "alive", "vx", "vy"]

#: 100 individual-player token features (10 slots x 10 suffixes).
PLAYER_FEATURES = [f"{slot}_{suffix}" for slot in PLAYER_SLOTS for suffix in PLAYER_SUFFIXES]

#: The full feature matrix X: 28 + 100 = 128 columns.
FEATURE_COLUMNS = TEAM_FEATURES + PLAYER_FEATURES

#: All 136 state columns = 128 contract features + 1 match-context + 7 excluded.
ALL_STATE_COLUMNS = FEATURE_COLUMNS + CONTEXT_COLUMNS + EXCLUDED_COLUMNS


def check_column_contract(columns) -> dict:
    """Assert that ``columns`` is exactly the 136-column CS2RB contract.

    Returns the counts as a dict. Raises ``AssertionError`` on any mismatch.
    """
    assert len(TEAM_FEATURES) == 28, "contract drift: team aggregates"
    assert len(PLAYER_FEATURES) == 100, "contract drift: player slots"
    assert len(CONTEXT_COLUMNS) == 1, "contract drift: match context"
    assert len(EXCLUDED_COLUMNS) == 7, "contract drift: excluded columns"
    assert len(ALL_STATE_COLUMNS) == 136, "contract drift: 28 + 100 + 1 + 7 must equal 136"
    cols = list(columns)
    missing = set(ALL_STATE_COLUMNS) - set(cols)
    extra = set(cols) - set(ALL_STATE_COLUMNS)
    assert not missing and not extra, f"contract mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
    return {
        "team_features": len(TEAM_FEATURES),
        "player_features": len(PLAYER_FEATURES),
        "context": len(CONTEXT_COLUMNS),
        "excluded": len(EXCLUDED_COLUMNS),
        "total": len(cols),
    }


# ---------------------------------------------------------------------------
# Project / dataset location
# ---------------------------------------------------------------------------

def _looks_like_project(folder: Path) -> bool:
    return (folder / "data" / "states" / "de_mirage.parquet").is_file()


def find_project_root(explicit: str | os.PathLike | None = None) -> Path:
    """Locate the project folder containing ``data/states/de_mirage.parquet``.

    Search order: ``explicit`` argument, ``CS2RB_PROJECT_ROOT`` env var, the
    current directory and its parents, then a sibling ``CS2-ML-Project`` folder
    of each of those (the shared-drive layout used by this team).
    """
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_root = os.getenv("CS2RB_PROJECT_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    cwd = Path.cwd()
    candidates += [cwd, *cwd.parents]
    candidates += [p / "CS2-ML-Project" for p in [cwd, *cwd.parents]]
    for folder in candidates:
        folder = Path(folder).expanduser()
        if _looks_like_project(folder):
            return folder.resolve()
    raise FileNotFoundError(
        "Cannot locate data/states/de_mirage.parquet. Pass explicit=..., set the "
        "CS2RB_PROJECT_ROOT env var, or run from the project folder."
    )


def data_dir(root: str | os.PathLike | None = None) -> Path:
    root = Path(root) if root is not None else find_project_root()
    return root / "data"


def map_path(map_name: str, root: str | os.PathLike | None = None) -> Path:
    """Path of one map's state table; accepts ``'de_mirage'`` or ``'Mirage'``."""
    name = map_name.lower()
    if not name.startswith("de_"):
        name = "de_" + name
    path = data_dir(root) / "states" / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Unknown map or missing file: {path}")
    return path


# ---------------------------------------------------------------------------
# RAM-safe loaders
# ---------------------------------------------------------------------------

def load_map(map_name: str, columns: list[str] | None = None,
             root: str | os.PathLike | None = None) -> pd.DataFrame:
    """Load one map's states. Pass ``columns`` to project at Parquet level and
    keep RAM low — never load all seven 136-column tables at once."""
    return pd.read_parquet(map_path(map_name, root), columns=columns)


def list_map_files(root: str | os.PathLike | None = None) -> list[Path]:
    states = data_dir(root) / "states"
    files = sorted(states.glob("de_*.parquet"))
    assert len(files) == len(MAPS), f"expected {len(MAPS)} map tables, found {len(files)} in {states}"
    return files


def load_splits(root: str | os.PathLike | None = None) -> pd.DataFrame:
    """Frozen per-map splits: one row per (map_name, match_id) with partition."""
    return pd.read_parquet(data_dir(root) / "splits.parquet")


def load_matches(root: str | os.PathLike | None = None) -> pd.DataFrame:
    return pd.read_parquet(data_dir(root) / "matches.parquet")


def load_rounds(root: str | os.PathLike | None = None) -> pd.DataFrame:
    return pd.read_parquet(data_dir(root) / "rounds.parquet")


# ---------------------------------------------------------------------------
# Frozen split verification (structure -> hard asserts)
# ---------------------------------------------------------------------------

PARTITIONS = ["train", "validation", "test"]


def verify_splits(root: str | os.PathLike | None = None, strict: bool = True) -> pd.DataFrame:
    """Verify the frozen chronological 70/15/15 splits for **all 7 maps**.

    Per map, checks: partition proportions ~70/15/15, zero ``match_id`` overlap
    between any two partitions, strict chronological order
    ``max(train) < min(validation) < max(validation) < min(test)`` using
    ``matches.parquet`` dates. With ``strict=True`` (default) any violation
    raises ``AssertionError``.

    Note: the leakage unit is ``(map_name, match_id)`` — a match played on
    several maps legitimately appears in different per-map partitions.
    """
    root = Path(root) if root is not None else find_project_root()
    splits = load_splits(root)
    matches = load_matches(root)
    m = splits.merge(matches, on=["match_id", "map_name"], how="left", validate="many_to_one")
    assert m["datetime_utc"].notna().all(), "every (map, match) in splits must have a date in matches.parquet"
    m["datetime_utc"] = pd.to_datetime(m["datetime_utc"])

    rows = []
    for map_name, grp in m.groupby("map_name"):
        rec = {"map_name": map_name, "n_recordings": len(grp)}
        sets = {}
        for p in PARTITIONS:
            sub = grp[grp["partition"] == p]
            sets[p] = set(sub["match_id"])
            rec[f"n_{p}"] = len(sub)
            rec[f"pct_{p}"] = round(100 * len(sub) / len(grp), 2)
            rec[f"min_{p}"] = sub["datetime_utc"].min()
            rec[f"max_{p}"] = sub["datetime_utc"].max()
        rec["overlap_train_validation"] = len(sets["train"] & sets["validation"])
        rec["overlap_train_test"] = len(sets["train"] & sets["test"])
        rec["overlap_validation_test"] = len(sets["validation"] & sets["test"])
        rec["proportions_70_15_15"] = bool(
            abs(rec["pct_train"] - 70) <= 0.5
            and abs(rec["pct_validation"] - 15) <= 0.5
            and abs(rec["pct_test"] - 15) <= 0.5
        )
        rec["chrono_strict"] = bool(
            rec["max_train"] < rec["min_validation"] and rec["max_validation"] < rec["min_test"]
        )
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("map_name").sort_index()
    if strict:
        overlaps = df[["overlap_train_validation", "overlap_train_test", "overlap_validation_test"]]
        assert (overlaps == 0).all().all(), f"match_id leakage across partitions:\n{overlaps}"
        assert df["chrono_strict"].all(), f"chronology violated:\n{df['chrono_strict']}"
        assert df["proportions_70_15_15"].all(), f"proportions not 70/15/15:\n{df.filter(like='pct_')}"
    return df


def verify_state_coverage(root: str | os.PathLike | None = None, strict: bool = True) -> pd.DataFrame:
    """Check that every ``(map_name, match_id)`` present in the state tables is
    covered by ``splits.parquet``. Reads only 2 columns per map (RAM-safe)."""
    root = Path(root) if root is not None else find_project_root()
    split_keys = set(map(tuple, load_splits(root)[["map_name", "match_id"]].to_numpy()))
    rows = []
    for path in list_map_files(root):
        keys = pd.read_parquet(path, columns=["map_name", "match_id"]).drop_duplicates()
        state_keys = set(map(tuple, keys.to_numpy()))
        uncovered = len(state_keys - split_keys)
        rows.append({"map_name": path.stem, "state_map_match_pairs": len(state_keys), "uncovered_by_splits": uncovered})
        if strict:
            assert uncovered == 0, f"{path.stem}: {uncovered} (map, match) pairs missing from splits.parquet"
    return pd.DataFrame(rows).set_index("map_name")


# ---------------------------------------------------------------------------
# GroupKFold by match_id on the training partition
# ---------------------------------------------------------------------------

def train_match_ids(map_name: str, root: str | os.PathLike | None = None) -> pd.Series:
    """``match_id`` values of the training partition for one map."""
    splits = load_splits(root)
    name = map_name.lower()
    if not name.startswith("de_"):
        name = "de_" + name
    sub = splits[(splits["map_name"] == name) & (splits["partition"] == "train")]
    return sub["match_id"].reset_index(drop=True)


def make_group_kfold(n_splits: int = 5):
    """``GroupKFold`` by ``match_id``. It is deterministic (no ``random_state``
    parameter exists): use :data:`RANDOM_STATE` for every downstream estimator,
    sampler or shuffle."""
    from sklearn.model_selection import GroupKFold

    return GroupKFold(n_splits=n_splits)


def group_kfold_folds(match_ids, n_splits: int = 5) -> list[dict]:
    """Materialize deterministic CV folds over ``match_ids``.

    Each dict has ``fold``, ``train_idx``, ``val_idx``, ``n_train_matches``,
    ``n_val_matches``. Asserts that validation folds are disjoint and together
    cover the whole input (no match leaks between folds).
    """
    ids = pd.Series(match_ids).reset_index(drop=True)
    gkf = make_group_kfold(n_splits)
    folds, seen = [], set()
    for k, (tr, va) in enumerate(gkf.split(np.zeros(len(ids)), groups=ids.to_numpy())):
        va_ids = set(ids.iloc[va])
        assert not (va_ids & seen), "GroupKFold leak: a match_id appears in two validation folds"
        seen |= va_ids
        folds.append({
            "fold": k,
            "train_idx": tr,
            "val_idx": va,
            "n_train_matches": int(len(tr)),
            "n_val_matches": int(len(va)),
        })
    assert seen == set(ids), "validation folds must cover the whole training partition"
    return folds

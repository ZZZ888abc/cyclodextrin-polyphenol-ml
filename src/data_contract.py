"""Exploratory, native-CD-only surrogate for a historical Vina score.

The inputs are molecular features and the target is a Vina score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "training"
PAIRS = DATA / "pair_scores.csv"
DESCRIPTORS = DATA / "guest_descriptors.csv"
LINEAGE = DATA / "lineage.json"
TARGET = "subrun_best_score_kcal_mol_hierarchical_mean"
NUMERIC = [
    "formal_charge",
    "molecular_weight",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "aromatic_rings",
    "phenolic_oxygen_count",
]
CATEGORICAL = ["cd_type"]
FEATURES = NUMERIC + CATEGORICAL
DESCRIPTOR_COLUMNS = ["guest_id", "scaffold", *NUMERIC[1:]]
PAIR_COLUMNS = [
    "pair_id",
    "guest_id",
    "host_model_id",
    "cd_type",
    "formal_charge",
    TARGET,
    "status",
    "scientific_ranking_status",
]
HOSTS = {"alpha": "H_ALPHA_CD", "beta": "H_BETA_CD", "gamma": "H_GAMMA_CD"}
SOURCE_HASHES = {
    "pair_metrics_v1_0.csv": "46463bb338ba89000ff7642f2a67e46880caedc382c3cc6c30708c06873c4f4d",
    "guest_descriptors_v1_0.csv": "773e6ce5743dab3a5a1f6aba9be9c040bf32685a281e9e6e2765256b2dee3515",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def snapshot(pair_source: Path, descriptor_source: Path) -> None:
    """Extract only preregistered columns after checking the immutable sources."""
    for source in (pair_source, descriptor_source):
        expected = SOURCE_HASHES.get(source.name)
        if expected is None or sha256(source) != expected:
            raise ValueError(f"Unexpected source or SHA-256 mismatch: {source.name}")
    pairs = pd.read_csv(pair_source, usecols=PAIR_COLUMNS)
    descriptors = pd.read_csv(descriptor_source, usecols=DESCRIPTOR_COLUMNS)
    DATA.mkdir(parents=True, exist_ok=True)
    pairs[PAIR_COLUMNS].sort_values(["guest_id", "cd_type"]).to_csv(PAIRS, index=False)
    descriptors[DESCRIPTOR_COLUMNS].sort_values("guest_id").to_csv(DESCRIPTORS, index=False)
    lineage = {
        "scope": "SCOPED_EXPLORATORY_VINA_SCORE_ONLY",
        "formal_A0_readiness_claim": False,
        "source_files": SOURCE_HASHES,
        "snapshot_files": {PAIRS.name: sha256(PAIRS), DESCRIPTORS.name: sha256(DESCRIPTORS)},
        "target": TARGET,
        "model_features": FEATURES,
        "nonfeature_fields": ["pair_id", "guest_id", "host_model_id", "scaffold", "status", "scientific_ranking_status"],
        "source_state": "QC_PASSED_NONRANKING / NOT_RELEASED_ENGINEERING_FEATURES_ONLY",
        "note": "Source-derived engineering data; retrospective surrogate, not formal candidate ranking or biological validation.",
    }
    write_json(LINEAGE, lineage)
    audit()


def validate_hosts(frame: pd.DataFrame) -> None:
    if "host_model_id" not in frame:
        raise ValueError("host_model_id is required to exclude modified cyclodextrins")
    if not set(frame["cd_type"]).issubset(HOSTS):
        raise ValueError("Only native alpha/beta/gamma CD is supported")
    expected = frame["cd_type"].map(HOSTS)
    if not frame["host_model_id"].equals(expected):
        raise ValueError("host_model_id and cd_type disagree, or a modified host was supplied")


def validate_features(frame: pd.DataFrame) -> None:
    missing = set(FEATURES + ["host_model_id"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction fields: {sorted(missing)}")
    validate_hosts(frame)
    for field in NUMERIC:
        numeric = pd.to_numeric(frame[field], errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite or nonnumeric {field}")
    if not set(frame["formal_charge"]).issubset({-1, 0}):
        raise ValueError("Charge microstate outside the historical training domain")


def audit() -> pd.DataFrame:
    lineage = json.loads(LINEAGE.read_text(encoding="utf-8"))
    if lineage["source_files"] != SOURCE_HASHES:
        raise ValueError("Historical source SHA-256 lineage changed")
    if lineage["model_features"] != FEATURES or lineage["target"] != TARGET:
        raise ValueError("Feature whitelist or target changed")
    for path in (PAIRS, DESCRIPTORS):
        if sha256(path) != lineage["snapshot_files"][path.name]:
            raise ValueError(f"Snapshot SHA-256 mismatch: {path.name}")
    pairs = pd.read_csv(PAIRS)
    descriptors = pd.read_csv(DESCRIPTORS)
    if list(pairs.columns) != PAIR_COLUMNS or list(descriptors.columns) != DESCRIPTOR_COLUMNS:
        raise ValueError("Snapshot columns differ from the frozen whitelist")
    if len(pairs) != 96 or len(descriptors) != 32:
        raise ValueError("Expected exactly 96 pairs and 32 unique guests")
    if pairs["pair_id"].duplicated().any() or descriptors["guest_id"].duplicated().any():
        raise ValueError("Duplicate pair or guest identity")
    if set(pairs["guest_id"]) != set(descriptors["guest_id"]):
        raise ValueError("Pair and descriptor guest identities do not match")
    if not all(set(part["cd_type"]) == set(HOSTS) and len(part) == 3 for _, part in pairs.groupby("guest_id")):
        raise ValueError("Each guest must have exactly one alpha, beta and gamma pair")
    if not pairs["status"].eq("QC_PASSED_NONRANKING").all() or not pairs["scientific_ranking_status"].eq("NOT_RELEASED_ENGINEERING_FEATURES_ONLY").all():
        raise ValueError("Historical source release state changed")
    if pairs[TARGET].isna().any() or not np.isfinite(pairs[TARGET].to_numpy()).all():
        raise ValueError("Missing or non-finite target")
    if pairs.groupby("guest_id")["formal_charge"].nunique().max() != 1:
        raise ValueError("Guest charge differs across hosts")
    joined = pairs.merge(descriptors, on="guest_id", validate="many_to_one")
    validate_features(joined)
    return joined



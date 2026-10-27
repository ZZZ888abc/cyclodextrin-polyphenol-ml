"""Rebuild the frozen stage-one docking top-ten table, separate from ML."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "data" / "historical"
OUTPUT = PROJECT / "results" / "historical"
OUTPUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / "selection_evidence.json"
SOURCE_SHA256 = "2194bafe6f7033f970415e8ae6d5454bcd928edf712746d8c855a0a9f1faba04"
FIELDS = (
    "rank", "pair_id", "host_id", "guest_id", "guest_name", "guest_scaffold",
    "mean_vina_score_kcal_mol", "score_sd_kcal_mol", "source_subrun_count",
    "engineering_pass_pose_fraction", "geometry_cluster_support_fraction",
)


def rebuild() -> list[dict[str, object]]:
    actual = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError("Frozen historical selection evidence hash mismatch")
    evidence = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = sorted(evidence["selected_pairs"], key=lambda row: row["rank"])
    if len(rows) != 10 or [row["rank"] for row in rows] != list(range(1, 11)):
        raise ValueError("Frozen top-ten ranks are incomplete")
    if evidence["authority"].get("scientific_ranking_beyond_docking") is not False:
        raise ValueError("Historical authority differs from expected docking-only scope")
    with (OUTPUT / "top10.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in FIELDS} for row in rows)
    return rows


if __name__ == "__main__":
    selected = rebuild()
    print(f"Frozen docking top ten rebuilt; rank 1: {selected[0]['pair_id']}")

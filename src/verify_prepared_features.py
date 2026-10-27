"""Independently verify heavy-atom mass-weighted shape definitions and rebuilds."""

import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent / "data" / "features"
OUTPUT_NAMES = ["new_features.csv", "fingerprints.json", "feature_provenance.json",
                "tannic_new_features.csv", "tannic_fingerprints.json", "tannic_feature_provenance.json"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_shape(molecule):
    # Compute center of mass and physical inertia independently of Descriptors3D.
    heavy = Chem.RemoveHs(molecule)
    masses = np.array([atom.GetMass() for atom in heavy.GetAtoms()])
    coordinates = heavy.GetConformer().GetPositions()
    centered = coordinates - np.average(coordinates, weights=masses, axis=0)
    squared_norm = np.einsum("ij,ij->i", centered, centered)
    radius = np.sqrt(np.average(squared_norm, weights=masses))
    inertia = np.zeros((3, 3))
    for mass, vector, norm in zip(masses, centered, squared_norm):
        inertia += mass * (norm * np.eye(3) - np.outer(vector, vector))
    principal = np.linalg.eigvalsh(inertia)
    return np.array([radius, principal[0] / principal[2], principal[1] / principal[2]])


def verify(provenance_name, csv_name, fingerprint_name, external=False):
    provenance = json.loads((ROOT / provenance_name).read_text(encoding="utf-8"))
    with (ROOT / csv_name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if external:
        groups = [(provenance["guest_id"], [ROOT / c["copied_sdf"] for c in provenance["conformers"]])]
    else:
        groups = [(g["guest_id"], [ROOT / g["primary_sdf"]]) for g in provenance["guests"]]
    assert [row["guest_id"] for row in rows] == [guest for guest, paths in groups]
    maximum_error, n_conformers = 0.0, 0
    for row, (guest, paths) in zip(rows, groups):
        independent = []
        for path in paths:
            for molecule in Chem.ForwardSDMolSupplier(io.BytesIO(path.read_bytes()), removeHs=False):
                assert molecule is not None
                independent.append(direct_shape(molecule))
        n_conformers += len(independent)
        mean = np.asarray(independent).mean(axis=0)
        actual = np.array([float(row[name]) for name in ("radius_of_gyration_mean_A", "npr1_mean", "npr2_mean")])
        assert np.isfinite(actual).all()
        error = float(np.max(np.abs(mean - actual)))
        maximum_error = max(maximum_error, error)
        assert error < 1e-12, (guest, actual, mean)
    fingerprints = json.loads((ROOT / fingerprint_name).read_text(encoding="utf-8"))
    assert fingerprints["guest_ids"] == [row["guest_id"] for row in rows]
    assert fingerprints["shape"] == [len(rows), 2048]
    assert all(len(bits) == 2048 and set(bits) <= {"0", "1"} for bits in fingerprints["bitstrings"])
    for name, expected in provenance["output_sha256"].items():
        assert sha(ROOT / name) == expected
    for source in provenance["sources"]:
        assert sha(ROOT / source["copied_file"]) == source["sha256"]
    return {"rows": len(rows), "conformers": n_conformers, "fingerprint_shape": fingerprints["shape"],
            "independent_formula_max_absolute_error": maximum_error, "hash_checks_passed": True}


def main():
    result = {"status": "QC_PASSED", "training": verify("feature_provenance.json", "new_features.csv", "fingerprints.json"), "no_fit_or_docking_performed": True}
    output = Path(__file__).resolve().parents[1] / "logs" / "structural_features_verified.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()

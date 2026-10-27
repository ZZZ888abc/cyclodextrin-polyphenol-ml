"""Prepare SHA-bound pre-docking features; never fit or select a model.

First run: exact historical RDKit runtime + --historical-root PATH.
Later runs: no arguments, rebuilding solely from the copied inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors3D, rdFingerprintGenerator

ROOT = Path(__file__).resolve().parent.parent / "data" / "features"
INPUTS = ROOT / "inputs"
GUEST_IDS = [f"PP{i:03d}" for i in range(1, 33)]
RDKIT_VERSION = "2024.03.6"
PINNED = {
    "polyphenol_library.csv": (
        "templates/polyphenol_library.csv",
        "58c889a6f05f73667442763c7ad9a8ccfbb01fccd97b4ae46c2c65bf6668d7a6",
    ),
    "g0_manifest.json": (
        "data/processed/guests/g0_v1.0/manifest.json",
        "ac37158541287ac512956d753826fbf2847bb9d4cafdf132d0071fbf54104098",
    ),
}
PAIR_SHA256 = "73ffeebbdffefb77db6a47f2eeabc031fbd771678d9b09a72f3b592d1a6a0a76"
FEATURE_COLUMNS = [
    "guest_id", "formal_charge", "radius_of_gyration_mean_A", "npr1_mean", "npr2_mean",
]
ENSEMBLE_POLICY = (
    "Use every conformer in each frozen primary microstate SDF, equally weighted; "
    "no energy, docking score, pose, host outcome, or model outcome filtering. "
    "All hydrogens are removed before mass-weighted shape calculations. "
    "For PP030, the frozen parent is diketo curcumin and the primary docking "
    "microstate is neutral_keto_enol. Its central enol E/Z is unspecified in "
    "the microstate SMILES and instantiated by the frozen coordinates; retain "
    "all such frozen conformers and require every explicitly defined stereo element. "
    "Parent fingerprints always use the frozen neutral parent SMILES, preserving "
    "the distinction between parent identity and docking microstate."
)
TANNIC_GUEST_ID = "NEW_TANNIC_ACID_CID16129778"
TANNIC_SOURCE_HASHES = {
    "pubchem_16129778.json": "4b44c0e525c87037decd8b26f1cdb4ef399b2c3b3f7bc6ab3921b4aa280cbb3f",
    "preparation_qc.json": "40a683c5f0c8a7514ac7554f8793f743c55306e6d872b0509be4c04b67dd87d2",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def copy_frozen(data: bytes, destination: Path) -> None:
    if destination.exists():
        require(destination.read_bytes() == data, f"Existing frozen input differs: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)


def initialize_snapshot(historical_root: Path, pairs_file: Path) -> None:
    """Check all source bytes before creating any frozen input copies."""
    copies = []
    for name, (relative, expected) in PINNED.items():
        source = historical_root / relative
        data = source.read_bytes()
        require(sha256_bytes(data) == expected, f"Historical source hash mismatch: {source}")
        copies.append((source, INPUTS / name, data))
    pair_data = pairs_file.read_bytes()
    require(sha256_bytes(pair_data) == PAIR_SHA256, "Training pair snapshot hash mismatch")
    copies.append((pairs_file, INPUTS / "pair_scores.csv", pair_data))
    library = list(csv.DictReader(io.StringIO(copies[0][2].decode("utf-8-sig"))))
    require([r["guest_id"] for r in library] == GUEST_IDS, "Unexpected parent guest order or identities")
    for row in library:
        source = historical_root / row["structure_file"]
        data = source.read_bytes()
        require(sha256_bytes(data) == row["structure_sha256"], f"Primary SDF hash mismatch: {source}")
        copies.append((source, INPUTS / "structures" / source.name, data))
    entries = []
    for source, target, data in copies:
        copy_frozen(data, target)
        entries.append({
            "source_absolute_path": str(source.resolve()),
            "copied_file": target.relative_to(ROOT).as_posix(),
            "sha256": sha256_bytes(data),
            "size_bytes": len(data),
        })
    snapshot = {"schema_version": 1, "raw_bytes_preserved": True, "files": entries}
    copy_frozen(json_bytes(snapshot), INPUTS / "snapshot_manifest.json")


def verify_snapshot() -> dict:
    snapshot = json.loads((INPUTS / "snapshot_manifest.json").read_text(encoding="utf-8"))
    require(snapshot.get("raw_bytes_preserved") is True, "Input snapshot must preserve raw bytes")
    require(len(snapshot["files"]) == 35, "Expected identity, G0, pair snapshot and 32 primary SDFs")
    for record in snapshot["files"]:
        path = ROOT / record["copied_file"]
        require(file_sha256(path) == record["sha256"], f"Copied input hash mismatch: {path}")
        require(path.stat().st_size == record["size_bytes"], f"Copied input size mismatch: {path}")
    for name, (_, expected) in PINNED.items():
        require(file_sha256(INPUTS / name) == expected, f"Pinned snapshot hash mismatch: {name}")
    require(file_sha256(INPUTS / "pair_scores.csv") == PAIR_SHA256, "Pinned pair snapshot hash mismatch")
    return snapshot


def calculate() -> dict:
    require(rdBase.rdkitVersion == RDKIT_VERSION, f"Use RDKit {RDKIT_VERSION}; found {rdBase.rdkitVersion}")
    snapshot = verify_snapshot()
    library = read_rows(INPUTS / "polyphenol_library.csv")
    require([r["guest_id"] for r in library] == GUEST_IDS, "Expected ordered 32 frozen parent identities")
    require(len({r["inchikey"] for r in library}) == 32, "Parents must have distinct InChIKeys")
    freeze = json.loads((INPUTS / "g0_manifest.json").read_text(encoding="utf-8"))
    require(freeze["freeze_status"] == "QC_PASSED", "Frozen G0 source must be QC_PASSED")
    require(freeze["polyphenol_library_sha256_after"] == PINNED["polyphenol_library.csv"][1], "G0 library lineage mismatch")
    by_guest = {r["guest_id"]: r for r in freeze["records"]}
    require(set(by_guest) == set(GUEST_IDS), "G0 manifest guest identities differ")
    pairs = read_rows(INPUTS / "pair_scores.csv")
    require(len(pairs) == 96, "Training snapshot must have 96 pair rows")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True,
    )
    features, fingerprint_strings, guests = [], [], []
    for row in library:
        guest_id = row["guest_id"]
        record = by_guest[guest_id]
        parent_record = record["parent_identity"]
        require(row["identity_review_status"] == "APPROVED", f"Unapproved identity: {guest_id}")
        require(row["structure_qc_status"] == "QC_PASSED", f"Unpassed primary structure: {guest_id}")
        require(parent_record["pubchem_inchikey"] == row["inchikey"], f"InChIKey lineage mismatch: {guest_id}")
        require(parent_record["pubchem_cid"] == row["source_id"], f"PubChem CID lineage mismatch: {guest_id}")
        parent = Chem.MolFromSmiles(row["isomeric_smiles"])
        require(parent is not None, f"Invalid parent SMILES: {guest_id}")
        require(len(Chem.GetMolFrags(parent)) == 1, f"Parent fragments: {guest_id}")
        require(Chem.GetFormalCharge(parent) == 0, f"Parent must remain neutral: {guest_id}")
        require(Chem.MolToInchiKey(parent) == row["inchikey"], f"Parent structural identity mismatch: {guest_id}")
        states = [s for s in record["states"] if s["structure_file"] == row["structure_file"]]
        require(len(states) == 1, f"Primary microstate must map uniquely: {guest_id}")
        state = states[0]
        require(state["structure_sha256"] == row["structure_sha256"], f"Primary SDF lineage mismatch: {guest_id}")
        charge = int(row["guest_formal_charge"])
        require(charge == state["formal_charge"], f"Primary formal charge mismatch: {guest_id}")
        guest_pairs = [p for p in pairs if p["guest_id"] == guest_id]
        require(len(guest_pairs) == 3 and {p["cd_type"] for p in guest_pairs} == {"alpha", "beta", "gamma"}, f"Incomplete pair identity: {guest_id}")
        require(all(int(p["formal_charge"]) == charge for p in guest_pairs), f"Training formal charge mismatch: {guest_id}")
        primary_file = INPUTS / "structures" / Path(row["structure_file"]).name
        require(file_sha256(primary_file) == state["structure_sha256"], f"Primary SDF differs: {guest_id}")
        # RDKit's Windows C++ path reader cannot reliably open Unicode paths.
        # Python reads the SHA-checked bytes; the same SD parser consumes them.
        molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(primary_file.read_bytes()), removeHs=False))
        require(len(molecules) == state["conformer_count"], f"Frozen conformer count mismatch: {guest_id}")
        require(bool(molecules) and all(m is not None for m in molecules), f"SDF parsing failed: {guest_id}")
        template = Chem.MolFromSmiles(state["microstate_isomeric_smiles"])
        require(template is not None, f"Invalid primary microstate SMILES: {guest_id}")
        values, conformer_records = [], []
        for rank, molecule in enumerate(molecules, start=1):
            heavy = Chem.RemoveHs(molecule)
            require(all(a.GetAtomicNum() != 1 for a in heavy.GetAtoms()), f"Hydrogen survived removal: {guest_id}/{rank}")
            require(Chem.GetFormalCharge(heavy) == charge, f"SDF charge mismatch: {guest_id}/{rank}")
            require(heavy.GetNumAtoms() == template.GetNumAtoms() and heavy.GetNumBonds() == template.GetNumBonds(), f"SDF graph size mismatch: {guest_id}/{rank}")
            require(Chem.MolToSmiles(heavy, isomericSmiles=False) == Chem.MolToSmiles(template, isomericSmiles=False), f"SDF primary graph mismatch: {guest_id}/{rank}")
            require(heavy.HasSubstructMatch(template, useChirality=True), f"Explicit frozen stereochemistry changed: {guest_id}/{rank}")
            require(molecule.GetProp("GUEST_ID") == guest_id and molecule.GetProp("MICROSTATE_ID") == state["microstate_id"], f"SDF identity metadata mismatch: {guest_id}/{rank}")
            require(molecule.GetProp("PARENT_INCHIKEY") == row["inchikey"], f"SDF parent metadata mismatch: {guest_id}/{rank}")
            require(int(molecule.GetProp("CONFORMER_RANK")) == rank, f"SDF conformer order mismatch: {guest_id}/{rank}")
            require(int(molecule.GetProp("FORMAL_CHARGE")) == charge, f"SDF charge metadata mismatch: {guest_id}/{rank}")
            conf = heavy.GetConformer()
            require(conf.Is3D() and np.isfinite(conf.GetPositions()).all(), f"Invalid 3D coordinates: {guest_id}/{rank}")
            args = {"confId": conf.GetId(), "useAtomicMasses": True}
            measures = [
                float(Descriptors3D.RadiusOfGyration(heavy, **args)),
                float(Descriptors3D.NPR1(heavy, **args)),
                float(Descriptors3D.NPR2(heavy, **args)),
            ]
            require(all(math.isfinite(v) for v in measures), f"Nonfinite features: {guest_id}/{rank}")
            require(measures[0] > 0 and 0 <= measures[1] <= 1 and 0 <= measures[2] <= 1, f"Out-of-range shape: {guest_id}/{rank}")
            values.append(measures)
            conformer_records.append({
                "rank": rank, "radius_of_gyration_A": measures[0], "npr1": measures[1], "npr2": measures[2],
                "heavy_atom_isomeric_smiles_readback": Chem.MolToSmiles(heavy, isomericSmiles=True),
                "frozen_energy_kcal_mol_metadata_only": molecule.GetProp("ENERGY_KCAL_MOL"),
                "etkdg_seed_metadata_only": molecule.GetProp("ETKDG_RANDOM_SEED"),
            })
        mean = np.asarray(values, dtype=float).mean(axis=0)
        features.append(dict(zip(FEATURE_COLUMNS, [guest_id, charge, *mean.tolist()])))
        fingerprint_strings.append(generator.GetFingerprint(parent).ToBitString())
        guests.append({
            "guest_id": guest_id, "parent_inchikey": row["inchikey"], "parent_pubchem_cid": row["source_id"],
            "parent_smiles_source": row["isomeric_smiles"],
            "parent_smiles_canonical": Chem.MolToSmiles(parent, isomericSmiles=True),
            "primary_microstate_id": state["microstate_id"], "formal_charge": charge,
            "microstate_smiles_source": state["microstate_isomeric_smiles"],
            "n_confs": len(molecules), "primary_sdf": primary_file.relative_to(ROOT).as_posix(),
            "primary_sdf_sha256": state["structure_sha256"], "conformers": conformer_records,
        })
    matrix = np.array([[int(v) for v in bits] for bits in fingerprint_strings], dtype=np.uint8)
    require(matrix.shape == (32, 2048), "Fingerprint shape mismatch")
    require(len(set(fingerprint_strings)) == 32, "Expected 32 distinct chirality-aware parent fingerprints")
    require(sum(g["n_confs"] for g in guests) == 103, "Expected all 103 primary pre-docking conformers")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FEATURE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(features)
    feature_data = stream.getvalue().encode("utf-8")
    fingerprints = {
        "guest_ids": GUEST_IDS, "bitstrings": fingerprint_strings,
        "shape": [32, 2048], "source": "frozen neutral parent isomeric SMILES",
        "definition": {"generator": "RDKit Morgan", "radius": 2, "fpSize": 2048, "includeChirality": True,
                       "other_generator_options": "RDKit 2024.03.6 defaults; GetFingerprint bit vectors"},
    }
    outputs = {"new_features.csv": feature_data, "fingerprints.json": json_bytes(fingerprints)}
    provenance = {
        "schema_version": 1, "status": "FEATURE_PREPARATION_QC_PASSED_NO_FIT",
        "scope": "32 frozen guests, historical Vina score features only; no experimental or biological target",
        "ensemble_policy": ENSEMBLE_POLICY,
        "feature_definitions": {
            "radius_of_gyration_mean_A": "Arithmetic mean of Descriptors3D.RadiusOfGyration over all primary SDF conformers; heavy atoms only; useAtomicMasses=True; Angstrom",
            "npr1_mean": "Arithmetic mean of Descriptors3D.NPR1 over all primary SDF conformers; heavy atoms only; useAtomicMasses=True; dimensionless",
            "npr2_mean": "Arithmetic mean of Descriptors3D.NPR2 over all primary SDF conformers; heavy atoms only; useAtomicMasses=True; dimensionless",
            "formal_charge": "Frozen primary microstate charge; checked against all three original CD training pair rows",
        },
        "rdkit_version": rdBase.rdkitVersion, "python_version": platform.python_version(),
        "python_full_version": sys.version, "python_executable": sys.executable,
        "python_executable_sha256": file_sha256(Path(sys.executable)), "numpy_version": np.__version__,
        "platform": platform.platform(), "script_sha256": file_sha256(Path(__file__)),
        "source_snapshot_manifest_sha256": file_sha256(INPUTS / "snapshot_manifest.json"),
        "sources": snapshot["files"], "guest_count": 32, "primary_conformer_count": 103,
        "fingerprint_shape": [32, 2048], "distinct_fingerprints": 32,
        "no_fitting": True, "no_docking": True, "no_outcome_selection": True,
        "output_sha256": {name: sha256_bytes(value) for name, value in outputs.items()},
        "guests": guests,
    }
    outputs["feature_provenance.json"] = json_bytes(provenance)
    for name, data in outputs.items():
        (ROOT / name).write_bytes(data)
    return {"status": provenance["status"], "guests": 32, "primary_conformers": 103,
            "fingerprint_shape": [32, 2048], "distinct_fingerprints": 32,
            "output_sha256": {name: file_sha256(ROOT / name) for name in outputs}}


def external_tannic_acid(source_root: Path | None) -> dict:
    """Compute external input features only, never read docking outputs or labels."""
    external = INPUTS / "tannic_acid_external"
    snapshot_path = external / "snapshot_manifest.json"
    if source_root is not None:
        copies = []
        for name, expected in TANNIC_SOURCE_HASHES.items():
            source = source_root / name
            data = source.read_bytes()
            require(sha256_bytes(data) == expected, f"Tannic source hash mismatch: {source}")
            copies.append((source, external / name, data))
        qc = json.loads(copies[1][2].decode("utf-8"))
        require(qc["rdkit"] == RDKIT_VERSION, "Tannic frozen preparation RDKit mismatch")
        require([r["guest_conformer"] for r in qc["selected"]] == list(range(1, 6)), "Expected five frozen TA conformers")
        for report in qc["selected"]:
            source = source_root / "inputs" / f"tannic_gc{report['guest_conformer']:02d}.sdf"
            data = source.read_bytes()
            require(sha256_bytes(data) == report["sdf_sha256"], f"Tannic SDF hash mismatch: {source}")
            require(report["stereo_3d_matches"] is True, "Tannic source stereo QC must pass")
            copies.append((source, external / source.name, data))
        entries = []
        for source, target, data in copies:
            copy_frozen(data, target)
            entries.append({"source_absolute_path": str(source.resolve()), "copied_file": target.relative_to(ROOT).as_posix(),
                            "sha256": sha256_bytes(data), "size_bytes": len(data)})
        copy_frozen(json_bytes({"schema_version": 1, "raw_bytes_preserved": True, "files": entries}), snapshot_path)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    require(snapshot["raw_bytes_preserved"] is True and len(snapshot["files"]) == 7, "Incomplete TA snapshot")
    for record in snapshot["files"]:
        path = ROOT / record["copied_file"]
        require(file_sha256(path) == record["sha256"] and path.stat().st_size == record["size_bytes"], f"TA snapshot changed: {path}")
    for name, expected in TANNIC_SOURCE_HASHES.items():
        require(file_sha256(external / name) == expected, f"TA pinned source changed: {name}")
    source = json.loads((external / "pubchem_16129778.json").read_text(encoding="utf-8"))["PropertyTable"]["Properties"][0]
    require(source["CID"] == 16129778 and source["Charge"] == 0, "Unexpected TA identity/charge")
    parent = Chem.MolFromSmiles(source["SMILES"])
    require(parent is not None and Chem.GetFormalCharge(parent) == 0, "Invalid TA neutral parent")
    require(Chem.MolToInchiKey(parent) == source["InChIKey"], "TA parent InChIKey mismatch")
    require(len(Chem.GetMolFrags(parent)) == 1, "TA parent is fragmented")
    qc = json.loads((external / "preparation_qc.json").read_text(encoding="utf-8"))
    values, conformer_records = [], []
    for rank in range(1, 6):
        path = external / f"tannic_gc{rank:02d}.sdf"
        report = qc["selected"][rank - 1]
        require(file_sha256(path) == report["sdf_sha256"], "TA preparation lineage mismatch")
        molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(path.read_bytes()), removeHs=False))
        require(len(molecules) == 1 and molecules[0] is not None, f"TA SDF parsing failed: {rank}")
        molecule = molecules[0]
        heavy = Chem.RemoveHs(molecule)
        require(Chem.MolToInchiKey(heavy) == source["InChIKey"] and Chem.GetFormalCharge(heavy) == 0, f"TA SDF identity mismatch: {rank}")
        stereo3d = Chem.Mol(heavy)
        Chem.AssignAtomChiralTagsFromStructure(stereo3d, confId=stereo3d.GetConformer().GetId(), replaceExistingTags=True)
        Chem.AssignStereochemistry(stereo3d, cleanIt=True, force=True)
        require(Chem.MolToInchiKey(stereo3d) == source["InChIKey"], f"TA coordinate stereochemistry changed: {rank}")
        require(all(a.GetAtomicNum() != 1 for a in heavy.GetAtoms()), "TA heavy atom only requirement failed")
        conf = heavy.GetConformer()
        require(conf.Is3D() and np.isfinite(conf.GetPositions()).all(), f"TA coordinates invalid: {rank}")
        args = {"confId": conf.GetId(), "useAtomicMasses": True}
        measures = [float(Descriptors3D.RadiusOfGyration(heavy, **args)),
                    float(Descriptors3D.NPR1(heavy, **args)), float(Descriptors3D.NPR2(heavy, **args))]
        require(all(math.isfinite(v) for v in measures), f"TA shape nonfinite: {rank}")
        values.append(measures)
        conformer_records.append({"rank": rank, "copied_sdf": path.relative_to(ROOT).as_posix(),
                                  "sdf_sha256": report["sdf_sha256"], "radius_of_gyration_A": measures[0],
                                  "npr1": measures[1], "npr2": measures[2], "stereo_3d_verified": True})
    mean = np.asarray(values, dtype=float).mean(axis=0)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FEATURE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerow(dict(zip(FEATURE_COLUMNS, [TANNIC_GUEST_ID, 0, *mean.tolist()])))
    bits = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True).GetFingerprint(parent).ToBitString()
    require(len(bits) == 2048 and set(bits) <= {"0", "1"}, "TA fingerprint shape mismatch")
    fingerprints = {"guest_ids": [TANNIC_GUEST_ID], "bitstrings": [bits], "shape": [1, 2048],
                    "source": "frozen neutral parent isomeric SMILES", "definition": {
                        "generator": "RDKit Morgan", "radius": 2, "fpSize": 2048, "includeChirality": True,
                        "other_generator_options": "RDKit 2024.03.6 defaults; GetFingerprint bit vectors"}}
    outputs = {"tannic_new_features.csv": stream.getvalue().encode("utf-8"), "tannic_fingerprints.json": json_bytes(fingerprints)}
    provenance = {
        "schema_version": 1, "status": "EXTERNAL_INPUT_FEATURE_QC_PASSED_NO_TARGET_LABELS",
        "guest_id": TANNIC_GUEST_ID, "parent_pubchem_cid": 16129778, "parent_inchikey": source["InChIKey"],
        "parent_smiles_source": source["SMILES"], "formal_charge": 0, "n_confs": 5,
        "identity_policy": "One defined PubChem neutral TA molecule; explicit neutral assumption without pH assignment; not a characterized commercial TA mixture",
        "ensemble_policy": "Use all five already frozen pre-docking MMFF conformers, equal arithmetic weight; no new geometry generation, energy selection, docking outcome selection or fitting",
        "shape_definition": "RDKit Descriptors3D RadiusOfGyration/NPR1/NPR2; Chem.RemoveHs; useAtomicMasses=True; same implementation and mean aggregation as32guest training preparation",
        "rdkit_version": rdBase.rdkitVersion, "python_version": platform.python_version(), "python_executable": sys.executable,
        "script_sha256": file_sha256(Path(__file__)), "snapshot_manifest_sha256": file_sha256(snapshot_path),
        "sources": snapshot["files"], "conformers": conformer_records,
        "target_labels_read": False, "training_rows_modified": False, "fitting_performed": False,
        "output_sha256": {name: sha256_bytes(value) for name, value in outputs.items()},
    }
    outputs["tannic_feature_provenance.json"] = json_bytes(provenance)
    for name, data in outputs.items():
        (ROOT / name).write_bytes(data)
    return {"status": provenance["status"], "guest_id": TANNIC_GUEST_ID, "conformers": 5,
            "output_sha256": {name: file_sha256(ROOT / name) for name in outputs}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-root", type=Path, help="Initialize exact copied source bytes once")
    parser.add_argument("--pair-scores", type=Path, default=ROOT.parent.parent / "data" / "pair_scores.csv")
    parser.add_argument("--external-tannic-acid", action="store_true", help="Prepare separate external TA inputs; never read target labels")
    parser.add_argument("--tannic-root", type=Path, default=ROOT.parent / "tannic_acid_cpu_20261003", help="Original frozen TA input path used only to initialize its snapshot")
    args = parser.parse_args()
    if args.historical_root is not None:
        initialize_snapshot(args.historical_root.resolve(), args.pair_scores.resolve())
    result = {"training": calculate()}
    if args.external_tannic_acid:
        cached = INPUTS / "tannic_acid_external" / "snapshot_manifest.json"
        result["external_tannic_acid"] = external_tannic_acid(None if cached.exists() else args.tannic_root.resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

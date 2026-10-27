"""Neutral phenolic SDF -> the frozen model's inputs; no fitting or docking.

Only the seven parent descriptors, explicit charge zero, and the chirality-aware
Morgan fingerprint are prepared here. No coordinates, outcome labels, or model
predictions are used to select a molecular conformation or protonation state.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDKIT_VERSION = "2024.03.6"
MAX_BYTES = 2 * 1024 * 1024
MAX_ATOMS = 200
NUMERIC = ["formal_charge", "molecular_weight", "tpsa", "hbd", "hba",
           "rotatable_bonds", "aromatic_rings", "phenolic_oxygen_count"]
LABELS = ["微状态形式电荷", "分子量", "拓扑极性表面积", "氢键供体数",
          "氢键受体数", "可旋转键数", "芳香环数", "酚性氧原子数"]
HOSTS = {"alpha": "H_ALPHA_CD", "beta": "H_BETA_CD", "gamma": "H_GAMMA_CD"}
FROZEN_HASHES = {
    "data/features/inputs/polyphenol_library.csv": "58c889a6f05f73667442763c7ad9a8ccfbb01fccd97b4ae46c2c65bf6668d7a6",
    "data/features/inputs/g0_manifest.json": "ac37158541287ac512956d753826fbf2847bb9d4cafdf132d0071fbf54104098",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json_save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _training(root: Path) -> tuple[list, list, list, dict, dict]:
    """Keep identities, ranges and known-ID checks bound to frozen inputs."""
    for rel, expected in FROZEN_HASHES.items():
        if _sha((root / rel).read_bytes()) != expected:
            raise RuntimeError("训练来源校验失败，请恢复完整提交包：" + Path(rel).name)
    folder = root / "data/training"
    lineage = _json(folder / "lineage.json")
    for name in ("guest_descriptors.csv", "pair_scores.csv"):
        if _sha((folder / name).read_bytes()) != lineage["snapshot_files"][name]:
            raise RuntimeError("训练数据校验失败，请恢复完整提交包：" + name)
    manifest = _json(root / "models/model_manifest.json")
    fp_path = root / "data/features/fingerprints.json"
    data_hashes = {name.replace("\\", "/"): value for name, value in manifest["data_sha256"].items()}
    if _sha(fp_path.read_bytes()) != data_hashes["data/features/fingerprints.json"]:
        raise RuntimeError("训练指纹校验失败，请恢复完整提交包。")
    fp = _json(fp_path)
    return (_rows(folder / "guest_descriptors.csv"), _rows(folder / "pair_scores.csv"),
            _rows(root / "data/features/inputs/polyphenol_library.csv"),
            _json(root / "data/features/inputs/g0_manifest.json"),
            dict(zip(fp["guest_ids"], fp["bitstrings"])))


def _read_neutral(sdf_bytes: bytes):
    if not isinstance(sdf_bytes, bytes) or not sdf_bytes:
        raise ValueError("SDF 文件为空，请选择一个分子结构文件。")
    if len(sdf_bytes) > MAX_BYTES:
        raise ValueError("SDF 文件超过 2 MB，请仅上传一个分子的结构。")
    if b"\x00" in sdf_bytes:
        raise ValueError("SDF 含无效二进制内容，请使用标准文本 SDF。")
    # Reject an ensemble as well as multiple different molecules: this interface
    # has one input identity and must never silently take the first record.
    parts = re.split(rb"(?m)^\$\$\$\$\s*\r?$", sdf_bytes)
    if sum(bool(part.strip()) for part in parts) != 1:
        raise ValueError("每次只支持一个 SDF 分子记录；请拆分多分子或多构象文件后上传。")
    try:
        supplier = Chem.ForwardSDMolSupplier(io.BytesIO(sdf_bytes), removeHs=False,
                                            sanitize=True, strictParsing=True)
        molecules = list(supplier)
    except Exception as exc:
        raise ValueError("无法读取 SDF；请检查键级、价态和文件格式。") from exc
    if len(molecules) != 1 or molecules[0] is None:
        raise ValueError("SDF 不是一个有效的分子记录；请重新导出结构。")
    mol = molecules[0]
    if not 1 <= mol.GetNumAtoms() <= MAX_ATOMS:
        raise ValueError("单个分子最多支持 200 个原子（含显式氢）。")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("检测到盐、溶剂或多个组分；本版只接受单组分中性母体，请单独导出母体结构。")
    if any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()):
        raise ValueError("检测到带电原子；本版只接受中性母体，不自动中和、不推断 pH 或质子化状态。")
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        raise ValueError("不支持自由基结构，请提供常规闭壳层中性母体。")
    # Metals and dummy/query atoms have no basis in this phenolic training set.
    allowed = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
    if any(atom.GetAtomicNum() not in allowed for atom in mol.GetAtoms()):
        raise ValueError("检测到金属、占位原子或本版不支持的元素；支持 H/C/N/O/F/P/S/Cl/Br/I。")
    try:
        heavy = Chem.RemoveHs(mol)
        smiles = Chem.MolToSmiles(heavy, isomericSmiles=True)
        parent = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(parent)
    except Exception as exc:
        raise ValueError("无法规范化分子身份；请检查结构及立体化学。") from exc
    if parent is None or not key:
        raise ValueError("无法确定分子身份，请重新导出有效结构。")
    return parent, smiles, key


def prepare_sdf(sdf_bytes: bytes, filename: str, output_dir: Path, package_root: Path) -> dict:
    """Prepare one uploaded neutral phenolic molecule for all three original CDs.

    Outputs are features.csv, fingerprints.json, features.provenance.json and a
    freshly drawn molecule.svg. The caller owns the unique output directory.
    """
    if rdBase.rdkitVersion != RDKIT_VERSION:
        raise RuntimeError(f"请使用 RDKit {RDKIT_VERSION}；当前为 {rdBase.rdkitVersion}。请按网页环境说明安装依赖。")
    parent, smiles, key = _read_neutral(sdf_bytes)
    phenolic_count = sum(1 for atom in parent.GetAtoms()
                         if atom.GetAtomicNum() == 8 and atom.GetDegree() == 1
                         and atom.GetNeighbors()[0].GetIsAromatic()
                         and (atom.GetTotalNumHs() > 0 or atom.GetFormalCharge() < 0))
    if phenolic_count < 1:
        raise ValueError("未检测到游离酚羟基；本工具限于与酚类训练库相关的候选，不支持任意药物或宿主结构。")
    values = {
        "formal_charge": 0,
        "molecular_weight": float(Descriptors.MolWt(parent)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(parent)),
        "hbd": int(Lipinski.NumHDonors(parent)),
        "hba": int(Lipinski.NumHAcceptors(parent)),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(parent, strict=True)),
        "aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(parent)),
        "phenolic_oxygen_count": phenolic_count,
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("分子描述符计算出现非有限值，请检查结构。")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    bitstring = generator.GetFingerprint(parent).ToBitString()
    descriptors, pairs, identities, freeze, train_fps = _training(Path(package_root))
    ranges = []
    for field, label in zip(NUMERIC, LABELS):
        reference = pairs if field == "formal_charge" else descriptors
        lower, upper = min(float(row[field]) for row in reference), max(float(row[field]) for row in reference)
        ranges.append({"feature": field, "label": label, "value": values[field],
                       "training_min": lower, "training_max": upper,
                       "within_range": lower <= values[field] <= upper})
    within = all(row["within_range"] for row in ranges)
    found = next((row for row in identities if row["inchikey"] == key), None)
    # InChI normalizes some tautomers. Require the actual graph, charge and frozen
    # features too before reusing an ID; charge-zero input must not impersonate
    # an anionic historical docking microstate of the same parent.
    known = {"matched": found is not None, "training_guest_id": found["guest_id"] if found else None,
             "name": found["common_name"] if found else None, "exact_training_microstate": False}
    identity_status = "NOVEL_PARENT"
    guest_id = "SDF_" + key.replace("-", "_") + "_" + _sha(smiles.encode())[:10]
    warnings = []
    if found:
        gid = found["guest_id"]
        rec = next(row for row in freeze["records"] if row["guest_id"] == gid)
        states = [state for state in rec["states"] if state["structure_file"] == found["structure_file"]]
        if len(states) != 1:
            raise RuntimeError("冻结的微状态映射不完整，请恢复提交包。")
        state = states[0]
        canonical_state = Chem.MolToSmiles(Chem.MolFromSmiles(state["microstate_isomeric_smiles"]), isomericSmiles=True)
        expected_descriptor = next(row for row in descriptors if row["guest_id"] == gid)
        feature_match = all(abs(values[field] - float(expected_descriptor[field])) <= 1e-6 for field in NUMERIC[1:])
        exact = (state["formal_charge"] == 0 and canonical_state == smiles
                 and train_fps[gid] == bitstring and feature_match)
        known["exact_training_microstate"] = exact
        known["training_formal_charge"] = state["formal_charge"]
        known["training_microstate"] = state["microstate_id"]
        if exact:
            guest_id = gid
            identity_status = "KNOWN_GUEST_FULL_FIT_NOT_VALIDATION"
            warnings.append("该结构和微状态已存在于训练集，使用已核验的训练分子 ID。")
        else:
            identity_status = "KNOWN_PARENT_DIFFERENT_MICROSTATE_OR_GRAPH"
            warnings.append("已识别训练库中的母体，但当前电荷、互变异构体或结构特征与冻结训练输入不同，已使用独立输入 ID。")
    else:
        warnings.append("这是训练库以外的新分子，已生成结构身份 ID。")
    if not within:
        warnings.append("部分描述符超出训练范围，具体数值已列入特征表。")
    if any(atom.GetIsotope() for atom in parent.GetAtoms()):
        warnings.append("结构含同位素标记，该化学情况未经过专门验证。")
    domain_flag = ("KNOWN_GUEST_FULL_FIT_NOT_VALIDATION" if known["exact_training_microstate"]
                   else "NOVEL_GUEST_UNVALIDATED" if within else "OUTSIDE_TRAINING_RANGES_UNVALIDATED")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "features.csv"
    with feature_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["guest_id", "host_model_id", "cd_type", *NUMERIC, "parent_smiles"])
        writer.writeheader()
        for cd, host in HOSTS.items():
            writer.writerow({"guest_id": guest_id, "host_model_id": host, "cd_type": cd,
                             **values, "parent_smiles": smiles})
    fp_path = output_dir / "fingerprints.json"
    _json_save(fp_path, {"guest_ids": [guest_id], "shape": [1, 2048], "bitstrings": [bitstring],
                         "definition": {"generator": "RDKit Morgan", "radius": 2, "fpSize": 2048, "includeChirality": True}})
    # Redraw coordinates, never echo arbitrary input XML or SDF properties.
    drawer = rdMolDraw2D.MolDraw2DSVG(760, 420)
    drawing = Chem.Mol(parent)
    drawing.RemoveAllConformers()
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, drawing)
    drawer.FinishDrawing()
    (output_dir / "molecule.svg").write_text(drawer.GetDrawingText(), encoding="utf-8")
    display_filename = str(filename).replace("\\", "/").split("/")[-1]
    display_filename = "".join(char for char in display_filename if ord(char) >= 32)[:255]
    provenance = {
        "schema_version": 1, "status": "FEATURES_PREPARED_NO_FIT_NO_DOCKING",
        "source_sdf_file": display_filename, "source_sdf_sha256": _sha(sdf_bytes),
        "guest_id": guest_id, "name": found["chinese_name"] if found else "自定义酚类分子",
        "inchikey": key, "parent_smiles": smiles, "formula": rdMolDescriptors.CalcMolFormula(parent),
        "rdkit_version": rdBase.rdkitVersion, "formal_charge": 0,
        "known_identity": known, "identity_status": identity_status, "domain_flag": domain_flag,
        "not_in_training_identities": found is None, "within_all_univariate_ranges": within,
        "feature_ranges": ranges,
        "fingerprint": {"radius": 2, "bits": 2048, "includeChirality": True, "active_bits": bitstring.count("1")},
        "warnings": warnings, "microstate_policy": "Uploaded neutral parent graph; no protonation or tautomer conversion",
        "descriptor_policy": "Same seven RDKit parent descriptors as the frozen training rules; hydrogens removed; graph SMILES round-trip",
        "scope": "Original alpha/beta/gamma CDs; predicted Vina score",
        "files": {"features": "features.csv", "fingerprints": "fingerprints.json", "provenance": "features.provenance.json", "structure": "molecule.svg"},
        "features_csv_sha256": _sha(feature_path.read_bytes()), "fingerprints_json_sha256": _sha(fp_path.read_bytes()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_save(output_dir / "features.provenance.json", provenance)
    return provenance

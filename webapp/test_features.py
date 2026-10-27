"""Run with the web environment: python -m unittest webapp.test_features -v."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from rdkit import Chem
from webapp.features import MAX_BYTES, NUMERIC, prepare_sdf

ROOT = Path(__file__).resolve().parents[1]
MORIN = "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12"


def sdf(smiles: str) -> bytes:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise AssertionError("Invalid test fixture")
    return (Chem.MolToMolBlock(molecule) + "\n$$$$\n").encode("utf-8")


def read_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))


class FeaturePreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name)

    def prepare(self, value: bytes) -> dict:
        return prepare_sdf(value, "自定义结构.sdf", self.output, ROOT)

    def test_morin_matches_frozen_demo_descriptors_and_fingerprint(self):
        report = self.prepare(sdf(MORIN))
        self.assertEqual(report["inchikey"], "YXOLAZRVSSWPPT-UHFFFAOYSA-N")
        self.assertFalse(report["known_identity"]["matched"])
        self.assertTrue(report["within_all_univariate_ranges"])
        self.assertEqual(report["domain_flag"], "NOVEL_GUEST_UNVALIDATED")
        actual = read_rows(self.output / "features.csv")
        reference = read_rows(ROOT / "data/examples/morin.csv")
        self.assertEqual(len(actual), 3)
        for row in actual:
            for field in NUMERIC:
                self.assertAlmostEqual(float(row[field]), float(reference[0][field]), places=8)
        fp = json.loads((self.output / "fingerprints.json").read_text(encoding="utf-8"))
        ref = json.loads((ROOT / "data/examples/morin_fingerprints.json").read_text(encoding="utf-8"))
        self.assertEqual(fp["bitstrings"], ref["bitstrings"])
        self.assertEqual(fp["shape"], [1, 2048])
        self.assertTrue((self.output / "molecule.svg").exists())
        self.assertEqual(report, json.loads((self.output / "features.provenance.json").read_text(encoding="utf-8")))

    def test_other_new_phenolic_molecule_gets_different_features(self):
        # Orcinol: a real neutral phenolic structure outside this 32-guest set.
        report = self.prepare(sdf("Cc1cc(O)cc(O)c1"))
        self.assertFalse(report["known_identity"]["matched"])
        self.assertEqual(report["formula"], "C7H8O2")
        self.assertEqual(report["domain_flag"], "OUTSIDE_TRAINING_RANGES_UNVALIDATED")
        self.assertFalse(report["within_all_univariate_ranges"])
        self.assertNotEqual(report["inchikey"], "YXOLAZRVSSWPPT-UHFFFAOYSA-N")

    def test_known_neutral_egcg_reuses_verified_training_id(self):
        identities = read_rows(ROOT / "data/molecule_identity.csv")
        row = next(row for row in identities if row["guest_id"] == "PP008")
        report = self.prepare(sdf(row["isomeric_smiles"]))
        self.assertEqual(report["guest_id"], "PP008")
        self.assertTrue(report["known_identity"]["exact_training_microstate"])
        self.assertEqual(report["domain_flag"], "KNOWN_GUEST_FULL_FIT_NOT_VALIDATION")

    def test_known_parent_with_different_training_charge_has_new_id(self):
        identities = read_rows(ROOT / "data/molecule_identity.csv")
        row = next(row for row in identities if row["guest_id"] == "PP021")
        report = self.prepare(sdf(row["isomeric_smiles"]))
        self.assertTrue(report["known_identity"]["matched"])
        self.assertFalse(report["known_identity"]["exact_training_microstate"])
        self.assertEqual(report["known_identity"]["training_formal_charge"], -1)
        self.assertNotEqual(report["guest_id"], "PP021")

    def test_known_parent_tautomer_does_not_impersonate_frozen_microstate(self):
        row = next(row for row in read_rows(ROOT / "data/molecule_identity.csv") if row["guest_id"] == "PP030")
        report = self.prepare(sdf(row["isomeric_smiles"]))
        self.assertTrue(report["known_identity"]["matched"])
        self.assertFalse(report["known_identity"]["exact_training_microstate"])
        self.assertNotEqual(report["guest_id"], "PP030")

    def test_reject_invalid_multirecord_salt_charge_radical_and_nonphenolic(self):
        bad = [b"", b"invalid molecule", sdf(MORIN) + sdf(MORIN),
               sdf("Oc1ccccc1.[Na+]"), sdf("[O-]c1ccccc1"), sdf("[CH2]c1ccc(O)cc1"),
               sdf("OCCO"), sdf("Oc1ccccc1[Fe]"), b"\x00invalid"]
        for value in bad:
            with self.subTest(input=value[:30]):
                with self.assertRaises(ValueError):
                    self.prepare(value)

    def test_reject_oversized_bytes_and_too_many_atoms(self):
        for value in [b" " * (MAX_BYTES + 1), sdf("C" * 201 + "c1ccc(O)cc1")]:
            with self.assertRaises(ValueError):
                self.prepare(value)

    def test_2d_and_3d_coordinates_do_not_change_descriptor_target(self):
        from rdkit.Chem import AllChem
        mol = Chem.AddHs(Chem.MolFromSmiles(MORIN))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=42), 0)
        first = self.prepare(sdf(MORIN))
        three_d = (Chem.MolToMolBlock(mol) + "\n$$$$\n").encode()
        second = self.prepare(three_d)
        self.assertEqual(first["guest_id"], second["guest_id"])
        self.assertEqual(first["feature_ranges"], second["feature_ranges"])
        self.assertEqual(first["fingerprint"], second["fingerprint"])


if __name__ == "__main__":
    unittest.main()

"""Integration checks against an already-running local web interface.

Start run_web.py separately, then run:
    python -m unittest webapp.test_http -v

Optional environment variable: CD_WEB_BASE_URL=http://127.0.0.1:8768
The tests upload synthetic molecules and the bundled Morin example. Successful
requests create ordinary jobs in the server's configured output directory.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import zipfile

from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
BASE = os.environ.get("CD_WEB_BASE_URL", "http://127.0.0.1:8767").rstrip("/")
EXPECTED_MORIN = {"beta": -6.266593309049632,
                  "gamma": -6.14237574263114,
                  "alpha": -5.05603929769207}


def sdf(smiles: str) -> bytes:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise AssertionError("Invalid test SMILES")
    return (Chem.MolToMolBlock(molecule) + "\n$$$$\n").encode("ascii")


class LocalHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = urlsplit(BASE)
        if target.scheme != "http" or target.hostname not in {"127.0.0.1", "localhost"}:
            raise AssertionError("Tests only run against a localhost HTTP service")
        cls.morin = (ROOT / "webapp/examples/morin.sdf").read_bytes()
        status, body, _ = cls.request("GET", "/api/info")
        if status != 200:
            raise AssertionError(f"Local service unavailable: HTTP {status}")
        cls.info = json.loads(body)
        cls.token = cls.info["token"]

    @classmethod
    def request(cls, method, path, body=None, headers=None):
        request = Request(BASE + path, data=body, method=method,
                          headers=headers or {})
        try:
            response = urlopen(request, timeout=45)
        except HTTPError as error:
            return error.code, error.read(), error.headers
        with response:
            return response.status, response.read(), response.headers

    def post(self, path, body, extra_headers=None):
        headers = {"X-Session-Token": self.token,
                   "Content-Type": "application/octet-stream"}
        headers.update(extra_headers or {})
        return self.request("POST", path, body, headers)

    def prepare(self, body, filename="test.sdf"):
        return self.post("/api/prepare?" + urlencode({"filename": filename}), body)

    def reject(self, response, expected_status):
        status, body, _ = response
        self.assertEqual(status, expected_status, body.decode("utf-8", errors="replace"))
        parsed = json.loads(body)
        self.assertTrue(parsed.get("error"))
        self.assertNotIn("job_id", parsed)

    def test_info_and_static_page(self):
        self.assertTrue(self.info["ready"])
        self.assertEqual(self.info["family"], "fingerprint_kernel")
        self.assertEqual(self.info["alpha"], 1.0)
        self.assertEqual(self.info["max_bytes"], 2 * 1024 * 1024)
        self.assertGreaterEqual(len(self.token), 32)
        for path in ["/", "/app.js", "/style.css", "/example.sdf"]:
            status, body, headers = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertTrue(body)
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_morin_prepare_predict_and_download(self):
        status, body, _ = self.prepare(self.morin, "Morin.sdf")
        self.assertEqual(status, 200, body.decode("utf-8"))
        prepared = json.loads(body)
        self.assertEqual(prepared["inchikey"], "YXOLAZRVSSWPPT-UHFFFAOYSA-N")
        self.assertEqual(prepared["formal_charge"], 0)
        self.assertTrue(prepared["within_all_univariate_ranges"])
        self.assertEqual(len(prepared["feature_ranges"]), 8)
        self.assertEqual(prepared["fingerprint"]["bits"], 2048)
        self.assertEqual(prepared["source_sdf_sha256"], hashlib.sha256(self.morin).hexdigest())
        job = prepared["job_id"]
        payload = json.dumps({"job_id": job}).encode()
        status, body, _ = self.post("/api/predict", payload)
        self.assertEqual(status, 200, body.decode("utf-8"))
        predictions = json.loads(body)["predictions"]
        self.assertEqual(len(predictions), 3)
        for row, cd in zip(predictions, ["beta", "gamma", "alpha"]):
            self.assertTrue(row["composition"].startswith(cd + "-CD"))
            self.assertAlmostEqual(float(row["predicted_value"]), EXPECTED_MORIN[cd], places=10)
        self.assertEqual([int(row["rank_by_predicted_score"]) for row in predictions], [1, 2, 3])

        status, csv_bytes, headers = self.request("GET", f"/api/download/{job}/predictions.csv")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers["Content-Disposition"])
        downloaded = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
        self.assertEqual(downloaded, predictions)

        status, bundle_bytes, _ = self.request("GET", f"/api/download/{job}/bundle.zip")
        self.assertEqual(status, 200)
        with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as archive:
            expected = {"input.sdf", "features.csv", "fingerprints.json", "features.provenance.json",
                        "predictions.csv", "run.json", "molecule.svg"}
            self.assertEqual(set(archive.namelist()), expected)
            self.assertEqual(archive.read("input.sdf"), self.morin)
            self.assertEqual(archive.read("predictions.csv"), csv_bytes)
            run = json.loads(archive.read("run.json"))
            for filename, checksum in run["input_and_output_hashes"].items():
                self.assertEqual(hashlib.sha256(archive.read(filename)).hexdigest(), checksum)
            fingerprint = json.loads(archive.read("fingerprints.json"))
            self.assertEqual(fingerprint["shape"], [1, 2048])
            self.assertEqual(len(fingerprint["bitstrings"][0]), 2048)

        status, repeated, _ = self.post("/api/predict", payload)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(repeated)["predictions"], predictions)

    def test_orcinol_new_upload(self):
        status, body, _ = self.prepare(sdf("Cc1cc(O)cc(O)c1"), "Orcinol.sdf")
        self.assertEqual(status, 200, body.decode("utf-8"))
        prepared = json.loads(body)
        self.assertEqual(prepared["formula"], "C7H8O2")
        self.assertEqual(prepared["formal_charge"], 0)
        status, body, _ = self.post("/api/predict", json.dumps({"job_id": prepared["job_id"]}).encode())
        self.assertEqual(status, 200, body.decode("utf-8"))
        rows = json.loads(body)["predictions"]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(math.isfinite(float(row["predicted_value"])) for row in rows))

    def test_invalid_sdf(self):
        self.reject(self.prepare(b"not a molecular structure\n$$$$\n"), 400)

    def test_multiple_sdf_records(self):
        self.reject(self.prepare(self.morin + b"\n" + self.morin), 400)

    def test_empty_upload(self):
        self.reject(self.prepare(b""), 413)

    def test_oversize_upload(self):
        self.reject(self.prepare(b"x" * (2 * 1024 * 1024 + 1)), 413)

    def test_salt_rejected(self):
        self.reject(self.prepare(sdf("Oc1ccccc1.[Na+].[Cl-]")), 400)

    def test_charged_structure_rejected(self):
        self.reject(self.prepare(sdf("[O-]c1ccccc1")), 400)

    def test_nonphenolic_rejected(self):
        self.reject(self.prepare(sdf("CCO")), 400)

    def test_extension_rejected(self):
        self.reject(self.prepare(self.morin, "input.txt"), 400)

    def test_wrong_job_id(self):
        for job_id in ["invalid", "0" * 32]:
            self.reject(self.post("/api/predict", json.dumps({"job_id": job_id}).encode()), 400)
        self.reject(self.request("GET", "/api/download/" + "0" * 32 + "/predictions.csv"), 404)

    def test_invalid_predict_json_shape(self):
        for body in [b"[]", b"null", b'"text"', b"{"]:
            with self.subTest(body=body):
                self.reject(self.post("/api/predict", body), 400)

    def test_wrong_token(self):
        self.reject(self.post("/api/prepare?filename=test.sdf", self.morin,
                              {"X-Session-Token": "incorrect"}), 403)

    def test_cross_origin_rejected(self):
        self.reject(self.post("/api/prepare?filename=test.sdf", self.morin,
                              {"Origin": "https://example.invalid"}), 403)
        self.reject(self.request("GET", "/api/info", headers={"Sec-Fetch-Site": "cross-site"}), 403)

    def test_unexpected_host_rejected(self):
        self.reject(self.request("GET", "/api/info", headers={"Host": "example.invalid"}), 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)

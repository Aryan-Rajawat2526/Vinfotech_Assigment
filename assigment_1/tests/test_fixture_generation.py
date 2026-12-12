"""Verify temporary fixture provenance, isolation and expected-result scoring."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from assembly.geometry import read_image
from fixture_generation import SOURCE_NAMES, evaluate, original_path, prepare
from test_inspection import DATA, FIXTURE_DATA, ORIGINAL_NAMES


class FixtureGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((FIXTURE_DATA / "test_images" / "test_manifest.json").read_text())
        cls.total = len(cls.manifest["images"])

    def perfect_summary(self):
        rows = []
        for case in self.manifest["images"]:
            disposition = case["allowed_dispositions"][0]
            rows.append({"image": case["filename"],
                         "decoded_bgr_sha256": case["decoded_bgr_sha256"],
                         "verdict": "OK" if disposition == "accepted" else "NOT OK",
                         "inspection_status": "incomplete" if disposition == "recapture_required" else "complete",
                         "faults": list(case["required_faults"])})
        return {"results": rows}

    def test_inventory_sources_and_hashes(self):
        self.assertGreaterEqual(self.total, len(ORIGINAL_NAMES))
        self.assertEqual(self.manifest["total"], self.total)
        self.assertEqual(self.manifest["original_count"], len(ORIGINAL_NAMES))
        self.assertEqual(len(list((FIXTURE_DATA / "test_images").glob("*.png"))), self.total)
        self.assertEqual({p.name for p in DATA.iterdir()}, {"reference_good", "test_images"})
        synthetic_count = sum(case["origin"] == "synthetic" for case in self.manifest["images"])
        self.assertEqual(synthetic_count, self.manifest["synthetic_count"])
        self.assertEqual(len(ORIGINAL_NAMES) + synthetic_count, self.total)
        decoded_hashes = set()
        for case in self.manifest["images"]:
            path = FIXTURE_DATA / "test_images" / case["filename"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), case["sha256"])
            decoded = hashlib.sha256(read_image(path).tobytes()).hexdigest()
            self.assertEqual(decoded, case["decoded_bgr_sha256"])
            decoded_hashes.add(decoded)
        self.assertEqual(len(decoded_hashes), self.total)
        for name, source_name in zip(ORIGINAL_NAMES, SOURCE_NAMES):
            self.assertEqual(original_path(DATA, source_name), DATA / "test_images" / name)
            entry = next(c for c in self.manifest["images"] if c["filename"] == name)
            self.assertEqual(hashlib.sha256(original_path(DATA, source_name).read_bytes()).hexdigest(),
                             entry["source_sha256"])

    def test_generator_uses_test_images_without_creating_extra_input_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            pack = Path(directory)
            images = pack / "test_images"
            images.mkdir()
            for name in ORIGINAL_NAMES:
                shutil.copy2(DATA / "test_images" / name, images / name)
            with patch("fixture_generation.scenarios", return_value=[]):
                manifest = prepare(pack)
            self.assertEqual(manifest["original_count"], len(ORIGINAL_NAMES))
            self.assertEqual({p.name for p in pack.iterdir()}, {"test_images"})
            self.assertTrue((images / "test_manifest.json").is_file())
            for name in ORIGINAL_NAMES:
                self.assertEqual((images / name).read_bytes(), (DATA / "test_images" / name).read_bytes())
            changed = ORIGINAL_NAMES[0]
            (images / changed).write_bytes(b"changed original")
            with self.assertRaisesRegex(ValueError, "Original differs from recorded hash"):
                prepare(pack)

    def test_evaluator_checks_faults_and_quality_separately(self):
        summary = self.perfect_summary()
        self.assertEqual(evaluate(self.manifest, summary)["matched"], self.total)
        changed = copy.deepcopy(summary)
        changed["results"][0].update(verdict="OK", faults=[])
        self.assertEqual(evaluate(self.manifest, changed)["mismatched"], 1)
        changed = copy.deepcopy(summary)
        changed["results"][1].update(verdict="NOT OK", faults=["connector"])
        self.assertEqual(evaluate(self.manifest, changed)["mismatched"], 1)
        changed = copy.deepcopy(summary)
        changed["results"][1].update(verdict="NOT OK", inspection_status="incomplete")
        self.assertEqual(evaluate(self.manifest, changed)["mismatched"], 1)
        changed = copy.deepcopy(summary)
        case = next(case for case in self.manifest["images"] if case["condition"] == "blur_moderate")
        row = next(row for row in changed["results"] if row["image"] == case["filename"])
        row.update(verdict="NOT OK", inspection_status="incomplete")
        self.assertEqual(evaluate(self.manifest, changed)["matched"], self.total)

    def test_separate_fixture_storage_preserves_sources_and_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            pack = Path(directory) / "source"
            images = pack / "test_images"
            images.mkdir(parents=True)
            for name in ORIGINAL_NAMES:
                shutil.copy2(DATA / "test_images" / name, images / name)
            fixtures = Path(directory) / "fixtures"
            before = {p.name: p.read_bytes() for p in images.iterdir()}
            with patch("fixture_generation.scenarios", return_value=[]):
                manifest = prepare(pack, fixture_dir=fixtures)
                self.assertEqual(manifest["total"], len(ORIGINAL_NAMES))
                self.assertEqual({p.name: p.read_bytes() for p in images.iterdir()}, before)
                self.assertTrue((fixtures / "test_images/test_manifest.json").is_file())
                for name in ORIGINAL_NAMES:
                    self.assertEqual((fixtures / "test_images" / name).read_bytes(), before[name])
                changed = fixtures / "test_images" / ORIGINAL_NAMES[0]
                changed.write_bytes(b"untracked fixture edit")
                with self.assertRaisesRegex(ValueError, "Original fixture differs from source"):
                    prepare(pack, fixture_dir=fixtures)
                self.assertEqual(changed.read_bytes(), b"untracked fixture edit")
            with self.assertRaisesRegex(ValueError, "separate from the input dataset"):
                prepare(pack, fixture_dir=pack / "generated")

    def test_evaluator_rejects_stale_or_incomplete_results(self):
        changed = self.perfect_summary()
        changed["results"][0]["decoded_bgr_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different image"):
            evaluate(self.manifest, changed)
        changed = self.perfect_summary()
        changed["results"].pop()
        with self.assertRaisesRegex(ValueError, f"exactly the {self.total}"):
            evaluate(self.manifest, changed)
        changed = self.perfect_summary()
        changed["results"].append(copy.deepcopy(changed["results"][0]))
        with self.assertRaisesRegex(ValueError, f"exactly the {self.total}"):
            evaluate(self.manifest, changed)


if __name__ == "__main__":
    unittest.main()

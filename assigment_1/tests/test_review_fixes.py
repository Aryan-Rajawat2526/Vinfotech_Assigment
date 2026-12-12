"""Regressions for CLI provenance, placement, and contrasting plate coatings.

Recolouring is a controlled pixel edit, not evidence from a new camera capture.
Fault expectations come from the original scene, before changing its coating.
"""

import hashlib
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from assembly.geometry import InspectionError, align_plate, read_image
from assembly.inspection import Inspector
from inspect_assembly import inspect_paths
from test_inspection import DATA, FIXTURE_DATA, EXPECTED, ROOT, edit_circle, scene


def recolour_plate(image, hue):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Original blue coating; excludes the more purple circlips and brass gear.
    coating = (hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 110) & (hsv[:, :, 1] > 25)
    hsv[:, :, 0][coating] = hue
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class ReviewFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.inspector = Inspector(DATA / "reference_good")

    def test_contrasting_plate_colours_preserve_good_and_faulty_findings(self):
        for name in ["test_01.png", "test_02.png", "test_04.png", "test_06.png"]:
            image = read_image(DATA / "test_images" / name)
            for hue in (0, 60, 150):
                for noise in (0, 3):
                    with self.subTest(image=name, hue=hue, noise=noise):
                        changed = recolour_plate(image, hue).astype(np.float32) * .9
                        rng = np.random.default_rng(1941)
                        changed = np.clip(changed + rng.normal(0, noise, changed.shape), 0, 255).astype(np.uint8)
                        result = self.inspector.inspect(changed)
                        self.assertEqual(set(result["faults"]), EXPECTED.get(name, set()))
                        self.assertEqual(result["inspection_status"], "complete")

    def test_brass_coloured_plate_requires_recapture(self):
        image = read_image(DATA / "test_images/test_02.png")
        with self.assertRaises(InspectionError):
            self.inspector.inspect(recolour_plate(image, 25))

    def test_recoloured_blurred_plate_still_requires_recapture(self):
        image = read_image(DATA / "test_images/test_02.png")
        changed = cv2.GaussianBlur(recolour_plate(image, 60), (0, 0), 4)
        with self.assertRaises(InspectionError) as caught:
            self.inspector.inspect(changed)
        self.assertEqual(caught.exception.code, "poor_image_quality")

    def test_compound_gear_displacement_is_not_pulled_inside_tolerance(self):
        image, _ = align_plate(read_image(DATA / "reference_good/good_ref_01.png"))
        for shift in [(0, 0), (6, 0), (12, 0), (20, 0)]:
            with self.subTest(shift=shift):
                changed = (scene(image) if shift == (0, 0) else
                           edit_circle(image, (819, 340), 200, image[200, 100], shift))
                result = self.inspector.inspect(changed)
                gear = next(c for c in result["components"] if c["key"] == "compound_gear")
                self.assertEqual(gear["status"], "present" if shift[0] <= 8 else "misplaced")
                if shift[0] > 8:
                    self.assertGreater(gear["offset_px"], gear["tolerance_px"])

    def test_screenshot_corner_is_found_but_misplaced(self):
        result = self.inspector.inspect(read_image(FIXTURE_DATA / "test_images/test_46.png"))
        self.assertEqual(set(result["faults"]), {"bolt_bottom_left", "washer_bottom_left"})
        for component in result["components"]:
            if component["key"] in result["faults"]:
                self.assertEqual(component["status"], "misplaced")
                self.assertIsNotNone(component["observed"])
                self.assertAlmostEqual(component["offset_px"], np.hypot(22, -14), delta=2)

    def test_displaced_washers_just_beyond_previous_search_are_localized(self):
        for number, key in [(74, "washer_bottom_right"), (96, "washer_bottom_left")]:
            with self.subTest(image=number):
                result = self.inspector.inspect(read_image(FIXTURE_DATA / "test_images" / f"test_{number:02d}.png"))
                washer = next(c for c in result["components"] if c["key"] == key)
                self.assertEqual(washer["status"], "misplaced")
                self.assertIsNotNone(washer["observed"])
                self.assertGreater(washer["offset_px"], 32)
                self.assertEqual(washer["tolerance_px"], 8)
                self.assertEqual(set(result["faults"]), {key, key.replace("washer_", "bolt_")})

    def test_same_rotation_without_bolt_edit_is_ok(self):
        from fixture_generation import make_variant, original_path

        manifest = json.loads((FIXTURE_DATA / "test_images" / "test_manifest.json").read_text())
        case = next(c for c in manifest["images"] if c["filename"] == "test_75.png")
        control = dict(case, operations=[op for op in case["operations"] if op["type"] != "edit"])
        self.assertEqual(control["operations"], [{"type": "pose", "angle_ccw": 4, "shift": [0, 0]}])
        image = make_variant(read_image(original_path(DATA, case["source"])), control, {})
        self.assertEqual(self.inspector.inspect(image)["verdict"], "OK")

    def test_displaced_compound_gears_with_noise_and_exposure(self):
        for name in ["test_02.png", "test_03.png", "test_05.png"]:
            image, _ = align_plate(read_image(DATA / "test_images" / name))
            for shift in [(12, 0), (-12, 0), (0, 12)]:
                with self.subTest(image=name, shift=shift):
                    changed = edit_circle(image, (819, 340), 200, image[200, 100], shift)
                    rng = np.random.default_rng(320)
                    changed = np.clip(changed.astype(np.float32) * .9 +
                                      rng.normal(0, 3, changed.shape), 0, 255).astype(np.uint8)
                    result = self.inspector.inspect(changed)
                    gear = next(c for c in result["components"] if c["key"] == "compound_gear")
                    self.assertEqual(gear["status"], "misplaced")

    def test_compound_shaft_alone_does_not_prove_a_gear_exists(self):
        image, _ = align_plate(read_image(DATA / "reference_good/good_ref_01.png"))
        yy, xx = np.indices(image.shape[:2])
        radius = np.hypot(xx - 819, yy - 340)
        image[(radius > 55) & (radius < 205)] = image[100, 100]
        result = self.inspector.inspect(scene(image))
        self.assertIn("compound_gear", result["faults"])

    def test_relative_output_from_another_working_directory(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as destination, tempfile.TemporaryDirectory() as cwd:
            output = Path(destination)
            process = subprocess.run([
                sys.executable, str(ROOT / "inspect_assembly.py"), "--image",
                str(DATA / "test_images/test_02.png"), "--output", output.name],
                cwd=cwd, capture_output=True, text=True, timeout=30)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            with (output / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["verdict"], "OK")
            self.assertTrue((output / rows[0]["annotation"]).is_file())
            self.assertFalse(list(output.glob("*.json")))

    def test_decodable_incomplete_image_keeps_its_hash(self):
        with tempfile.TemporaryDirectory() as destination:
            output = Path(destination)
            inputs = FIXTURE_DATA / "test_images"
            result = inspect_paths([inputs / "test_34.png"], inputs, output, self.inspector)[0]
            self.assertEqual(result["inspection_status"], "incomplete")
            self.assertEqual(result["faults"], [])
            expected = hashlib.sha256(read_image(FIXTURE_DATA / "test_images/test_34.png").tobytes()).hexdigest()
            self.assertEqual(result["decoded_bgr_sha256"], expected)
            self.assertTrue((output / "summary.csv").exists())
            self.assertFalse(list(output.glob("*.json")))

    def test_inspection_records_remain_available_without_json_files(self):
        with tempfile.TemporaryDirectory() as destination:
            inputs = DATA / "test_images"
            results = inspect_paths([inputs / "test_02.png"], inputs, Path(destination), self.inspector)
            self.assertEqual(results[0]["verdict"], "OK")
            self.assertEqual(len(results[0]["components"]), 27)
            self.assertEqual(len(results[0]["coverage"]["partially_observed"]), 4)
            self.assertEqual(results[0]["decoded_bgr_sha256"],
                             hashlib.sha256(read_image(inputs / "test_02.png").tobytes()).hexdigest())
            self.assertEqual({p.name for p in Path(destination).iterdir()},
                             {"summary.csv", "test_02.png.annotated.png"})

    def test_folder_cannot_write_annotations_into_its_input(self):
        with tempfile.TemporaryDirectory() as destination:
            inputs = Path(destination)
            (inputs / "good.png").write_bytes((DATA / "test_images/test_02.png").read_bytes())
            process = subprocess.run([
                sys.executable, str(ROOT / "inspect_assembly.py"), "--folder", str(inputs),
                "--output", str(inputs / "output")], capture_output=True, text=True, timeout=30)
            self.assertEqual(process.returncode, 2)
            self.assertIn("outside the input folder", process.stderr)
            self.assertFalse((inputs / "output").exists())


if __name__ == "__main__":
    unittest.main()

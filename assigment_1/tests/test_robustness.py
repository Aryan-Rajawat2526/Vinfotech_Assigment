"""Generalization regressions and bounded input-quality checks.

Synthetic changes exercise software behaviour; they are not independent factory
captures, physically rendered relighting, or evidence of arbitrary-view accuracy.
"""

import json
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from assembly.geometry import InspectionError, align_plate, read_image
from assembly.inspection import Inspector
from assembly.reporting import write_json
from test_inspection import DATA, EXPECTED, ORIGINAL_IMAGES, ROOT, scene


class RobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.inspector = Inspector(DATA / "reference_good")
        cls.paths = ORIGINAL_IMAGES

    def assert_findings(self, image, filename):
        result = self.inspector.inspect(image)
        self.assertEqual(set(result["faults"]), EXPECTED.get(filename, set()))
        self.assertEqual(result["inspection_status"], "complete")

    def test_reference_holdouts_and_faults(self):
        references = sorted((DATA / "reference_good").glob("*.png"))
        for held_out in references:
            with TemporaryDirectory() as temporary:
                directory = Path(temporary)
                for reference in references:
                    if reference != held_out:
                        (directory / reference.name).write_bytes(reference.read_bytes())
                inspector = Inspector(directory)
                with self.subTest(held_out=held_out.name):
                    self.assertEqual(inspector.inspect(read_image(held_out))["faults"], [])
                # Passing holdouts must not come from simply accepting all inputs.
                for filename, expected in EXPECTED.items():
                    with self.subTest(held_out=held_out.name, fault=filename):
                        self.assertEqual(set(inspector.inspect(read_image(DATA / "test_images" / filename))["faults"]), expected)

    def test_local_shadows_preserve_findings(self):
        for path in self.paths:
            image = read_image(path)
            yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
            for x, y in [(490, 715), (840, 700), (1210, 310)]:
                with self.subTest(image=path.name, shadow=(x, y)):
                    gain = 1 - .35 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 100 ** 2))
                    changed = np.clip(image.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)
                    self.assert_findings(changed, path.name)

    def test_white_balance_preserves_findings(self):
        for path in self.paths:
            image = read_image(path)
            for gains in [(.9, 1, 1.1), (1.1, 1, .9)]:
                with self.subTest(image=path.name, channel_gains=gains):
                    changed = np.clip(image.astype(np.float32) * gains, 0, 255).astype(np.uint8)
                    self.assert_findings(changed, path.name)

    def test_mild_planar_perspective_preserves_findings(self):
        for path in self.paths:
            image = read_image(path)
            height, width = image.shape[:2]
            source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            destination = np.float32([[65, 35], [width - 66, 0], [width - 1, height - 1], [0, height - 36]])
            changed = cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, destination),
                                          (width, height), borderValue=(175, 175, 175))
            with self.subTest(image=path.name):
                self.assert_findings(changed, path.name)

    def test_output_gear_phase_changes(self):
        image, _ = align_plate(read_image(DATA / "reference_good/good_ref_01.png"))
        yy, xx = np.indices(image.shape[:2])
        radius = np.hypot(xx - 344, yy - 548)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gear = ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 35) & (hsv[:, :, 1] > 35) & (radius > 90) & (radius < 225))
        for angle in (30, 75, 135):
            changed = image.copy()
            changed[gear] = image[250, 100]
            transform = cv2.getRotationMatrix2D((344, 548), angle, 1)
            size = (image.shape[1], image.shape[0])
            rotated = cv2.warpAffine(image, transform, size)
            mask = cv2.warpAffine(gear.astype(np.uint8), transform, size, flags=cv2.INTER_NEAREST) > 0
            changed[mask] = rotated[mask]
            # Retain the hardware and other gears in front of the brass surface.
            preserve = (radius < 90) | (hsv[:, :, 1] < 30)
            changed[preserve] = image[preserve]
            with self.subTest(angle=angle):
                self.assert_findings(scene(changed), "good_ref_01.png")

    def test_shadow_cannot_restore_a_missing_bolt_head(self):
        image, _ = align_plate(read_image(DATA / "reference_good/good_ref_01.png"))
        # Repaint the entire washer face. A smaller erase leaves genuine head
        # sides at the edge and therefore does not represent a missing head.
        cv2.circle(image, (61, 62), 40, (150, 150, 150), -1)
        cv2.circle(image, (61, 62), 6, (155, 135, 110), -1)
        yy, xx = np.indices(image.shape[:2])
        for sigma in (20, 40, 60, 100):
            gain = 1 - .35 * np.exp(-((xx - 61) ** 2 + (yy - 62) ** 2) / (2 * sigma ** 2))
            changed = np.clip(image.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)
            with self.subTest(shadow_sigma=sigma):
                self.assertIn("bolt_top_left", self.inspector.inspect(scene(changed))["faults"])

    def test_bad_views_and_blur_require_recapture(self):
        image = read_image(DATA / "reference_good/good_ref_01.png")
        severe = cv2.warpPerspective(image, cv2.getPerspectiveTransform(
            np.float32([[0, 0], [1599, 0], [1599, 1199], [0, 1199]]),
            np.float32([[400, 100], [1199, 100], [1599, 1199], [0, 1199]])),
            (1600, 1200), borderValue=(175, 175, 175))
        for name, changed in [
            ("blur", cv2.GaussianBlur(image, (0, 0), 4)),
            ("oblique_view", severe),
            ("cropped_plate", image[:, 400:]),
            ("insufficient_resolution", cv2.resize(image, (400, 300))),
            ("underexposed", (image.astype(float) * .1).astype(np.uint8)),
        ]:
            with self.subTest(condition=name):
                with self.assertRaises(InspectionError):
                    self.inspector.inspect(changed)

    def test_invalid_arrays_are_rejected(self):
        for image in [None, np.empty((0, 0, 3), np.uint8),
                      np.zeros((100, 100), np.uint8), np.zeros((100, 100, 3), np.float32)]:
            with self.subTest(shape=getattr(image, "shape", None)):
                with self.assertRaises(InspectionError) as caught:
                    self.inspector.inspect(image)
                self.assertEqual(caught.exception.code, "invalid_image")

    def test_unsupported_input_is_distinct_from_component_fault(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / "blurred.png"
            image = read_image(DATA / "reference_good/good_ref_01.png")
            cv2.imwrite(str(path), cv2.GaussianBlur(image, (0, 0), 4))
            process = subprocess.run([sys.executable, str(ROOT / "inspect_assembly.py"),
                                      "--image", str(path), "--output", str(directory / "output")],
                                     capture_output=True, text=True, timeout=30)
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
            with (directory / "output/summary.csv").open(newline="") as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result["inspection_status"], "incomplete")
            self.assertEqual(result["error_code"], "poor_image_quality")
            self.assertEqual(result["faults"], "")
            self.assertTrue((directory / "output" / result["annotation"]).is_file())
            self.assertFalse(list((directory / "output").glob("*.json")))

    def test_invalid_json_does_not_replace_existing_report(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            write_json(path, {"verdict": "OK"})
            with self.assertRaises(ValueError):
                write_json(path, {"invalid_score": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"verdict": "OK"})
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()

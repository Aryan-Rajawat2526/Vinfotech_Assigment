"""Dataset regressions and controlled faults; synthetic edits are not real labels."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from assembly.geometry import align_plate, read_image
from assembly.inspection import Inspector
from fixture_generation import prepare

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# Keep generated inputs outside the project and clean them up at process exit.
_fixture_storage = tempfile.TemporaryDirectory(prefix="assembly_regressions_")
FIXTURE_DATA = Path(_fixture_storage.name)
prepare(DATA, fixture_dir=FIXTURE_DATA)
ORIGINAL_NAMES = [f"test_{index:02d}.png" for index in range(1, 7)]
ORIGINAL_IMAGES = tuple(sorted((DATA / "reference_good").glob("*.png"))) + tuple(
    DATA / "test_images" / name for name in ORIGINAL_NAMES)
EXPECTED = {
    "test_01.png": {"output_retainer"},
    "test_04.png": {"idler_circlip"},
    "test_06.png": {"idler_gear", "idler_circlip"},
}


def scene(image):
    """Add a visible surrounding station to an edited canonical plate fixture."""
    return cv2.copyMakeBorder(image, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=(175, 175, 175))


def edit_circle(image, center, radius, background, shift=None):
    """A deliberately simple controlled removal/displacement, not a renderer."""
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    edited = image.copy()
    edited[mask > 0] = background
    if shift:
        transform = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        size = (image.shape[1], image.shape[0])
        moved = cv2.warpAffine(image, transform, size)
        moved_mask = cv2.warpAffine(mask, transform, size)
        edited[moved_mask > 0] = moved[moved_mask > 0]
    return scene(edited)


class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.inspector = Inspector(DATA / "reference_good")
        cls.reference, _ = align_plate(read_image(DATA / "reference_good/good_ref_01.png"))

    def test_original_supplied_images(self):
        paths = ORIGINAL_IMAGES
        self.assertEqual(len(paths), 9)
        for path in paths:
            with self.subTest(image=path.name):
                result = self.inspector.inspect(read_image(path))
                self.assertEqual(set(result["faults"]), EXPECTED.get(path.name, set()))
                self.assertEqual(len(result["components"]), 27)

    def test_pose_and_lighting_preserve_findings(self):
        # Rotate the entire scene, then change exposure. Some resulting plate
        # angles exceed +/-5 degrees, making this stronger than the stated setup.
        for path in ORIGINAL_IMAGES:
            image = read_image(path)
            for angle, gain, bias in [(-5, .85, 12), (5, 1.1, -10),
                                      (0, .75, 0), (0, 1.2, 0)]:
                with self.subTest(image=path.name, angle=angle, gain=gain, bias=bias):
                    transform = cv2.getRotationMatrix2D((800, 600), angle, 1)
                    transform[:, 2] += (14, -9)
                    edited = cv2.warpAffine(image, transform, (1600, 1200),
                                            borderValue=(175, 175, 175))
                    edited = np.clip(edited.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
                    result = self.inspector.inspect(edited)
                    self.assertEqual(set(result["faults"]), EXPECTED.get(path.name, set()))

    def test_controlled_component_removals(self):
        image = self.reference
        # Locations are independent fixture coordinates, not read from model specs.
        cases = [
            ("bolt_top_left", (61, 62), 43, image[200, 100]),
            ("output_retainer", (336, 550), 64, (110, 145, 160)),
            ("idler_circlip", (690, 549), 45, image[549, 690]),
            ("compound_circlip", (811, 343), 46, image[343, 811]),
            ("bearing_idler", (604, 414), 52, image[200, 100]),
            ("bearing_compound", (711, 190), 52, image[200, 100]),
            ("bearing_screw_idler_upper", (611, 408), 24, image[398, 590]),
            ("motor", (1049, 280), 104, image[200, 100]),
            ("motor_mount", (1125, 352), 45, image[200, 100]),
            ("motor_screw_upper", (925, 225), 15, image[225, 900]),
            ("motor_screw_lower", (1127, 351), 20, image[330, 1145]),
            ("pinion", (1049, 280), 86, (140, 140, 140)),
            ("connector", (1049, 156), 42, image[100, 100]),
        ]
        for key, center, radius, background in cases:
            with self.subTest(component=key):
                result = self.inspector.inspect(edit_circle(image, center, radius, background))
                self.assertIn(key, result["faults"])

    def test_controlled_displacements(self):
        image = self.reference
        for key, center, radius, background in [
            ("bolt_top_left", (61, 62), 43, image[200, 100]),
            ("idler_circlip", (690, 549), 45, image[549, 690]),
            ("idler_gear", (703, 547), 150, image[750, 900]),
            ("compound_gear", (822, 340), 180, image[150, 800]),
        ]:
            with self.subTest(component=key):
                edited = edit_circle(image, center, radius, background, (20, 0))
                result = self.inspector.inspect(edited)
                self.assertIn(key, result["faults"])

    def test_washers_and_heads_are_not_interchangeable(self):
        image = self.reference
        yy, xx = np.indices(image.shape[:2])
        saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        radius = np.hypot(xx - 336, yy - 550)
        output_washer_removed = image.copy()
        output_washer_removed[(radius > 34) & (radius < 66) & (saturation < 30)] = (110, 145, 160)
        corner_washer_removed = image.copy()
        radius = np.hypot(xx - 61, yy - 62)
        corner_washer_removed[(radius > 34) & (radius < 45)] = image[200, 100]
        head_removed = image.copy()
        cv2.circle(head_removed, (61, 62), 33, (150, 150, 150), -1)
        cv2.circle(head_removed, (61, 62), 6, tuple(map(int, image[200, 100])), -1)
        for edited, expected in [(output_washer_removed, "output_retainer"),
                                  (corner_washer_removed, "washer_top_left"),
                                  (head_removed, "bolt_top_left")]:
            with self.subTest(component=expected):
                self.assertEqual(self.inspector.inspect(scene(edited))["faults"], [expected])

    def test_missing_plate_rejected(self):
        with self.assertRaisesRegex(ValueError, "Base plate"):
            self.inspector.inspect(np.full((1200, 1600, 3), 170, np.uint8))

    def test_corrupt_image_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.png"
            path.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot decode"):
                read_image(path)


class CommandTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "inspect_assembly.py"), *map(str, args)],
                              capture_output=True, text=True, timeout=30, cwd=ROOT)

    def test_folder_outputs_and_fault_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "results"
            inputs = Path(temporary) / "original_inputs"
            inputs.mkdir()
            for name in ORIGINAL_NAMES:
                (inputs / name).write_bytes((DATA / "test_images" / name).read_bytes())
            process = self.run_cli("--folder", inputs, "--output", output)
            self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
            with (output / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(r["verdict"] == "OK" for r in rows), 3)
            self.assertEqual(sum(r["verdict"] == "NOT OK" for r in rows), 3)
            self.assertTrue(all(r["inspection_status"] == "complete" and not r["error"] for r in rows))
            self.assertFalse(list(output.rglob("*.json")))
            for result in rows:
                self.assertTrue((output / result["annotation"]).is_file())
                faults = result["faults"].split("; ") if result["faults"] else []
                self.assertEqual(len(faults), len(EXPECTED.get(result["image"], set())))

    def test_single_image_outside_project_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            process = subprocess.run([
                sys.executable, str(ROOT / "inspect_assembly.py"), "--image",
                str(DATA / "reference_good/good_ref_01.png"), "--output", temporary],
                capture_output=True, text=True, timeout=30, cwd=temporary)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertTrue((Path(temporary) / "summary.csv").is_file())
            self.assertFalse(list(Path(temporary).rglob("*.json")))

    def test_bad_input_does_not_prevent_remaining_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            inputs, output = directory / "inputs", directory / "output"
            inputs.mkdir()
            (inputs / "a_bad.png").write_text("not an image", encoding="utf-8")
            (inputs / "b_good.png").write_bytes((DATA / "reference_good/good_ref_01.png").read_bytes())
            process = self.run_cli("--folder", inputs, "--output", output)
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
            with (output / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertTrue(rows[0]["error"])
            self.assertEqual(rows[0]["inspection_status"], "incomplete")
            self.assertEqual(rows[1]["verdict"], "OK")
            self.assertFalse(list(output.rglob("*.json")))

    def test_missing_input_and_empty_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            process = self.run_cli("--image", Path(temporary) / "missing.png")
            self.assertEqual(process.returncode, 2)
            process = self.run_cli("--folder", temporary, "--output", ROOT / "outputs")
            self.assertEqual(process.returncode, 2)


if __name__ == "__main__":
    unittest.main()

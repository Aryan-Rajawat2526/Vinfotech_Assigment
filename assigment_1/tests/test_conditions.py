"""Additional deterministic conditions using temporary generated inputs.

These pixel transformations test software behaviour, not independent captures.
Seeds and expected faults are independent of inspector scores.
"""

import json
import unittest

import cv2
import numpy as np

from assembly.geometry import InspectionError, align_plate, read_image
from assembly.inspection import Inspector
from test_inspection import DATA, FIXTURE_DATA, ORIGINAL_NAMES, scene


def clipped(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def additional_cases():
    manifest = json.loads((FIXTURE_DATA / "test_images" / "test_manifest.json").read_text())
    names = ORIGINAL_NAMES + ["test_28.png", "test_29.png"]
    expected = {case["filename"]: case["required_faults"] for case in manifest["images"]}
    for index, name in enumerate(names):
        image = read_image(FIXTURE_DATA / "test_images" / name)
        height, width = image.shape[:2]
        yy, xx = np.mgrid[:height, :width]
        rng = np.random.default_rng(814079 + index)
        for sigma in (3, 6, 9):
            changed = clipped(image.astype(np.float32) + rng.normal(0, sigma, image.shape))
            yield name, f"noise_sigma_{sigma}", changed, expected[name]
        for slope, strength, softness in [(-.8, .25, 10), (.25, .35, 18), (1.1, .4, 30)]:
            coordinate = xx - 1220 + (yy - 330) * slope
            gain = 1 - strength * .5 * (1 + np.tanh(coordinate / softness))
            changed = clipped(image.astype(np.float32) * gain[:, :, None])
            yield name, f"shadow_slope_{slope}", changed, expected[name]
        changed = image.astype(np.float32) * rng.uniform(.85, 1.1)
        changed = clipped(changed + rng.normal(0, rng.uniform(3, 5), image.shape))
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-4, 4), 1)
        matrix[:, 2] += rng.uniform(-10, 10, 2)
        changed = cv2.warpAffine(changed, matrix, (width, height), borderValue=(175, 175, 175))
        yield name, "noise_exposure_rotation_shift", changed, expected[name]
        success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not success:
            raise RuntimeError("Cannot encode JPEG fixture")
        yield name, "jpeg_quality_80", cv2.imdecode(encoded, cv2.IMREAD_COLOR), expected[name]
        for scale in (.8, 1.25):
            changed = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            yield name, f"resolution_scale_{scale}", changed, expected[name]


def combined_cases():
    """A separate seed combining lighting, shadows, noise, pose and resolution."""
    manifest = json.loads((FIXTURE_DATA / "test_images" / "test_manifest.json").read_text())
    names = ORIGINAL_NAMES + ["test_28.png", "test_29.png"]
    expected = {case["filename"]: case["required_faults"] for case in manifest["images"]}
    rng = np.random.default_rng(927461)
    for name in names:
        source = read_image(FIXTURE_DATA / "test_images" / name)
        height, width = source.shape[:2]
        yy, xx = np.mgrid[:height, :width]
        for index in range(5):
            angle = rng.uniform(-np.pi, np.pi)
            x, y = rng.uniform(500, 1250), rng.uniform(300, 900)
            coordinate = (xx - x) * np.cos(angle) + (yy - y) * np.sin(angle)
            shadow = 1 - rng.uniform(.1, .3) * .5 * (1 + np.tanh(coordinate / rng.uniform(15, 50)))
            gain = rng.uniform(.85, 1.1) * rng.uniform(.95, 1.05, 3)
            image = source.astype(np.float32) * shadow[:, :, None] * gain
            image = clipped(image + rng.normal(0, rng.uniform(0, 6), source.shape))
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-4, 4), 1)
            matrix[:, 2] += rng.uniform(-10, 10, 2)
            image = cv2.warpAffine(image, matrix, (width, height), borderValue=(175, 175, 175))
            scale = rng.uniform(.9, 1.1)
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield name, f"combined_{index}", image, expected[name]


class AdditionalConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.inspector = Inspector(DATA / "reference_good")

    def test_additional_good_faulty_and_displaced_conditions(self):
        count = 0
        for name, condition, image, expected in additional_cases():
            with self.subTest(image=name, condition=condition):
                result = self.inspector.inspect(image)
                self.assertEqual(result["inspection_status"], "complete")
                self.assertEqual(set(result["faults"]), set(expected))
            count += 1
        self.assertEqual(count, 80)

    def test_further_combined_conditions(self):
        count = 0
        for name, condition, image, expected in combined_cases():
            with self.subTest(image=name, condition=condition):
                result = self.inspector.inspect(image)
                self.assertEqual(set(result["faults"]), set(expected))
                self.assertEqual(result["inspection_status"], "complete")
            count += 1
        self.assertEqual(count, 40)

    def test_generated_condition_expectations(self):
        manifest = json.loads((FIXTURE_DATA / "test_images" / "test_manifest.json").read_text())
        for case in manifest["images"]:
            with self.subTest(image=case["filename"]):
                try:
                    result = self.inspector.inspect(read_image(FIXTURE_DATA / "test_images" / case["filename"]))
                except InspectionError:
                    self.assertIn("recapture_required", case["allowed_dispositions"])
                    self.assertFalse(case["required_faults"])
                else:
                    disposition = "accepted" if result["verdict"] == "OK" else "fault_detected"
                    self.assertIn(disposition, case["allowed_dispositions"])
                    self.assertEqual(set(result["faults"]), set(case["required_faults"]))

    def test_severe_blur_with_noise_requires_recapture(self):
        for index, name in enumerate(ORIGINAL_NAMES):
            with self.subTest(image=name):
                image = cv2.GaussianBlur(read_image(FIXTURE_DATA / "test_images" / name), (0, 0), 4)
                rng = np.random.default_rng(290013 + index)
                changed = clipped(image.astype(np.float32) + rng.normal(0, 6, image.shape))
                with self.assertRaises(InspectionError) as caught:
                    self.inspector.inspect(changed)
                self.assertEqual(caught.exception.code, "poor_image_quality")

    def test_bright_rectangle_without_dark_socket_is_not_a_connector(self):
        image, _ = align_plate(read_image(DATA / "reference_good/good_ref_01.png"))
        # Keep the white housing, replace the dark socket with blue coating.
        # Bright housing alone must not satisfy connector verification.
        image[177:195, 1020:1080] = image[100, 100]
        result = self.inspector.inspect(scene(image))
        self.assertIn("connector", result["faults"])


if __name__ == "__main__":
    unittest.main()

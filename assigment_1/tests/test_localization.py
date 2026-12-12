"""Hub localization and colour correction, with good and defective controls.

Fixtures are controlled pixel edits of existing captures, not physical renders.
Expected defects and fixture coordinates are independent of detector scores.
"""

import unittest

import cv2
import numpy as np

from assembly.geometry import align_plate, read_image
from assembly.inspection import Inspector
from test_inspection import DATA, EXPECTED, ORIGINAL_NAMES, edit_circle, scene


class LocalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.inspector = Inspector(DATA / "reference_good")

    def test_displaced_pinions_are_rejected(self):
        for name in ["test_02.png", "test_03.png", "test_05.png"]:
            image, _ = align_plate(read_image(DATA / "test_images" / name))
            for shift in [(12, 0), (20, -4), (-20, 5)]:
                with self.subTest(image=name, shift=shift):
                    changed = edit_circle(image, (1049, 280), 100, (140, 140, 140), shift)
                    result = self.inspector.inspect(changed)
                    self.assertIn("pinion", result["faults"])
                    pinion = next(c for c in result["components"] if c["key"] == "pinion")
                    self.assertEqual(pinion["status"], "misplaced")

    def test_visible_shaft_without_pinion_is_rejected(self):
        for name in ["test_02.png", "test_03.png", "test_05.png"]:
            with self.subTest(image=name):
                image, _ = align_plate(read_image(DATA / "test_images" / name))
                yy, xx = np.indices(image.shape[:2])
                radius = np.hypot(xx - 1049, yy - 280)
                image[(radius < 100) & (radius > 21)] = (140, 140, 140)
                self.assertIn("pinion", self.inspector.inspect(scene(image))["faults"])

    def test_eccentric_gear_around_unmoved_shaft_is_rejected(self):
        for name in ["test_02.png", "test_03.png", "test_05.png"]:
            image, _ = align_plate(read_image(DATA / "test_images" / name))
            yy, xx = np.indices(image.shape[:2])
            radius = np.hypot(xx - 1049, yy - 280)
            mask = ((radius < 100) & (radius > 22)).astype(np.uint8)
            for dx, dy in [(18, 0), (0, 20)]:
                with self.subTest(image=name, shift=(dx, dy)):
                    # Move the gear annulus, preserving the original shaft.
                    changed = image.copy()
                    changed[mask > 0] = (140, 140, 140)
                    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                    size = (image.shape[1], image.shape[0])
                    moved = cv2.warpAffine(image, matrix, size)
                    moved_mask = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST) > 0
                    changed[moved_mask] = moved[moved_mask]
                    self.assertIn("pinion", self.inspector.inspect(scene(changed))["faults"])

    def test_extended_colour_casts_preserve_findings(self):
        for name in ORIGINAL_NAMES:
            image = read_image(DATA / "test_images" / name)
            for gains in [(.8, 1.05, 1.25), (1.2, .9, .85), (.95, 1.15, .85)]:
                with self.subTest(image=name, bgr_gains=gains):
                    changed = np.clip(image.astype(np.float32) * gains, 0, 255).astype(np.uint8)
                    result = self.inspector.inspect(changed)
                    self.assertEqual(set(result["faults"]), EXPECTED.get(name, set()))
                    self.assertEqual(result["inspection_status"], "complete")

    def test_noise_and_motion_preserve_good_and_faulty_findings(self):
        for index, name in enumerate(ORIGINAL_NAMES):
            image = read_image(DATA / "test_images" / name)
            rng = np.random.default_rng(37849 + index)
            variants = []
            for fraction in (.004, .006):
                changed = image.copy()
                random = rng.random(image.shape[:2])
                changed[random < fraction / 2] = 0
                changed[random > 1 - fraction / 2] = 255
                variants.append((f"impulse_{fraction}", changed))
            changed = np.clip(image.astype(float) + rng.normal(0, 7, image.shape), 0, 255).astype(np.uint8)
            variants.append(("gaussian_7", changed))
            for angle in (0, 45, 90):
                kernel = np.zeros((7, 7), np.float32)
                kernel[3, :] = 1
                matrix = cv2.getRotationMatrix2D((3, 3), angle, 1)
                kernel = cv2.warpAffine(kernel, matrix, (7, 7))
                variants.append((f"motion_{angle}", cv2.filter2D(image, -1, kernel / kernel.sum())))
            for condition, changed in variants:
                with self.subTest(image=name, condition=condition):
                    result = self.inspector.inspect(changed)
                    self.assertEqual(set(result["faults"]), EXPECTED.get(name, set()))
                    self.assertEqual(result["inspection_status"], "complete")


if __name__ == "__main__":
    unittest.main()

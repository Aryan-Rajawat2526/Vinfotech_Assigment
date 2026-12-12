"""Locate the plate independently of parts that might be missing."""

from pathlib import Path

import cv2
import numpy as np

PLATE_SIZE = (1288, 896)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class InspectionError(ValueError):
    """An input cannot be assessed reliably; this is not a component defect."""

    def __init__(self, message: str, code: str = "unsupported_view"):
        super().__init__(message)
        self.code = code


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def align_plate(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rectify four observed plate corners, including mild perspective distortion.

    This maps the plate plane; it does not reconstruct hidden or raised surfaces.
    Bounds reject cropped, low-detail and strongly foreshortened views.
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 10):
        raise InspectionError("Expected an 8-bit BGR image", "invalid_image")
    # The inspection station has a neutral surround. Its border lets us remove
    # a global colour cast before deciding which region is the blue coating.
    border = np.concatenate([image[:5].reshape(-1, 3), image[-5:].reshape(-1, 3),
                             image[:, :5].reshape(-1, 3), image[:, -5:].reshape(-1, 3)])
    neutral = np.median(border, axis=0).astype(np.float32)
    gain = float(np.mean(neutral)) / np.maximum(neutral, 1)
    balanced = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (85, 25, 25), (125, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Keep the established blue path fast. If it has no plate-sized region,
    # try the dominant saturated surface, rather than assuming a blue coating.
    # The same four-corner, size and perspective guards still apply below.
    minimum_area = image.shape[0] * image.shape[1] * 0.15
    if not contours or max(cv2.contourArea(c) for c in contours) < minimum_area:
        sample = hsv[::4, ::4]
        chromatic = (sample[:, :, 1] > 30) & (sample[:, :, 2] > 25)
        counts = np.bincount(sample[:, :, 0][chromatic], minlength=180)
        # Circular smoothing keeps red surfaces straddling hue 0/179 together.
        counts = sum(np.roll(counts, shift) for shift in range(-5, 6))
        hue = int(counts.argmax())
        delta = np.abs(hsv[:, :, 0].astype(np.int16) - hue)
        sample_delta = np.abs(sample[:, :, 0].astype(np.int16) - hue)
        same_hue = np.minimum(sample_delta, 180 - sample_delta) <= 10
        saturation = float(np.median(sample[:, :, 1][same_hue & chromatic])) if np.any(same_hue & chromatic) else 0
        # For example, a red cable crossing a red plate may share hue, but
        # should not pull a plate corner outward into the cable silhouette.
        saturation_delta = np.abs(hsv[:, :, 1].astype(np.float32) - saturation)
        mask = ((np.minimum(delta, 180 - delta) <= 10)
                & (saturation_delta <= max(35, saturation * 0.6))
                & (hsv[:, :, 1] > 25) & (hsv[:, :, 2] > 25)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise InspectionError("Base plate not found: no distinguishable rectangular coating")
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    polygon = cv2.approxPolyDP(hull, cv2.arcLength(hull, True) * 0.005, True)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        raise InspectionError("Base plate must have four visible, unambiguous corners")
    corners = polygon[:, 0].astype(np.float32)
    top = corners[np.argsort(corners[:, 1])[:2]]
    bottom = corners[np.argsort(corners[:, 1])[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    ordered = np.float32([tl, tr, br, bl])
    edges = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    area = cv2.contourArea(ordered)
    aspect = (edges[0] + edges[2]) / (edges[1] + edges[3])
    ratios = [max(edges[i], edges[i + 2]) / min(edges[i], edges[i + 2]) for i in (0, 1)]
    if edges.min() < 400 or area < image.shape[0] * image.shape[1] * 0.15:
        raise InspectionError("Base plate is too small for reliable small-part inspection", "insufficient_detail")
    if not 1.20 < aspect < 1.75 or max(ratios) > 1.25:
        raise InspectionError("Camera view is too oblique or plate proportions are unsupported")
    if (ordered.min(axis=0) <= 2).any() or (ordered.max(axis=0) >= (image.shape[1] - 3, image.shape[0] - 3)).any():
        raise InspectionError("Base plate touches the image border; recapture the entire plate")
    vectors = np.roll(ordered, -1, axis=0) - ordered
    cosines = np.sum(vectors * -np.roll(vectors, 1, axis=0), axis=1) / (edges * np.roll(edges, 1))
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    if angles.min() < 65 or angles.max() > 115:
        raise InspectionError("Camera perspective exceeds the supported near-overhead view")
    destination = np.float32([[0, 0], [PLATE_SIZE[0] - 1, 0],
                              [PLATE_SIZE[0] - 1, PLATE_SIZE[1] - 1], [0, PLATE_SIZE[1] - 1]])
    transform = cv2.getPerspectiveTransform(ordered, destination)
    # Retain the station-based white balance for inspection too. Returning the
    # raw colour-cast image would make the next blue-mask step fail before its
    # plate-based normalization could run.
    aligned = cv2.warpPerspective(balanced, transform, PLATE_SIZE, flags=cv2.INTER_LINEAR)
    return aligned, transform

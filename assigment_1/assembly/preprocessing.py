"""Reference-independent colour normalization, features and input-quality checks."""

import cv2
import numpy as np

from .geometry import InspectionError


def feature_maps(image: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # This open area on the registered plate contains no required hardware.
    # Estimate coating hue there, so brass gears cannot choose their own mask.
    coating = np.median(hsv[100:300, 100:250].reshape(-1, 3), axis=0)
    alternate_coating = not 95 <= coating[0] <= 115
    if alternate_coating:
        if coating[1] < 30 or 10 <= coating[0] <= 40 or 108 <= coating[0] <= 132:
            raise InspectionError("Plate coating cannot be separated reliably from metal/brass/retainers; "
                                  "use a contrasting coating and matching references", "unsupported_coating")
        delta = np.abs(hsv[:, :, 0].astype(np.float32) - coating[0])
        plate = (np.minimum(delta, 180 - delta) <= 10) & (hsv[:, :, 1] > 25)
    else:
        plate = (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 25)
    if np.count_nonzero(plate) < image.shape[0] * image.shape[1] * 0.25:
        raise InspectionError("Too little visible plate for stable colour normalization", "poor_illumination")
    level = np.median(image[plate], axis=0).astype(np.float32)
    if level.max() < 45 or (not alternate_coating and level.min() < 20):
        raise InspectionError("Image is too dark; recapture with adequate illumination", "poor_illumination")
    if level.max() > 240:
        raise InspectionError("Plate colour is near saturation; reduce exposure before inspection", "poor_illumination")
    # The same blue coating is a colour reference. Independent channel gains
    # compensate modest global white-balance changes as well as overall exposure.
    if alternate_coating:
        # A different paint colour is not a white-balance error. Preserve the
        # hardware's hue: correct exposure with one scalar, and map only the
        # separable coating to the canonical background used by measurements.
        value = max(float(np.median(hsv[:, :, 2][plate])), 1)
        normalized = np.clip(image.astype(np.float32) * (155 / value), 0, 255).astype(np.uint8)
        shade = hsv[:, :, 2][plate].astype(np.float32) / value
        normalized[plate] = np.clip(shade[:, None] * np.float32([155, 135, 110]), 0, 255).astype(np.uint8)
    else:
        gain = np.float32([155, 135, 110]) / np.maximum(level, 1)
        normalized = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    # Smooth small sensor/colour fluctuations before HSV masks and gradients.
    # Bilateral weights preserve real part boundaries. Apply identically to
    # reference and query images; acceptance/position tolerances are unchanged.
    median = cv2.medianBlur(normalized, 3)
    residual = np.abs(normalized.astype(np.int16) - median.astype(np.int16))
    # Avoid extra smoothing on already clean/soft images. The robust median
    # residual measures widespread small fluctuations, not isolated part edges.
    if float(np.median(residual)) > 1:
        normalized = median
    normalized = cv2.bilateralFilter(normalized, 7, 25, 2)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    hue, saturation, _ = cv2.split(hsv)
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    brass = (hue >= 12) & (hue <= 35) & (saturation > 35)
    brass_hue = int(np.bincount(hue[brass], minlength=180).argmax()) if np.any(brass) else 21
    # Compare the nut's hue with this image's brass surface, rather than a
    # fixed yellow cutoff that can merge the nut with lit gear highlights.
    yellow = (hue >= brass_hue + 3) & (hue <= brass_hue + 12) & (saturation > 45)
    local_gray = cv2.GaussianBlur(gray, (0, 0), 8)
    return {
        "gray": gray / 255.0,
        "edge": np.clip(cv2.magnitude(dx, dy) / np.maximum(local_gray * 0.5, 20), 0, 1),
        "metal": (saturation < 40).astype(np.float32),
        "brass": brass.astype(np.float32),
        "yellow": yellow.astype(np.float32),
        "clip": ((hue >= 108) & (hue <= 130) & (saturation > 35)).astype(np.float32),
    }


def check_quality(image: np.ndarray, min_sharpness: float = 2.0, min_contrast: float = 35.0) -> dict:
    # Noise also raises Laplacian variance. Suppress isolated fluctuations first
    # so moderate sensor noise cannot make a badly defocused image look sharp.
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5).astype(np.float32)
    gray *= 140 / max(float(np.median(gray)), 1)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    contrast = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    if sharpness < min_sharpness or contrast < min_contrast:
        raise InspectionError("Image is blurred or lacks contrast; recapture before inspecting parts", "poor_image_quality")
    return {"laplacian_variance": round(sharpness, 3), "contrast_range": round(contrast, 3)}

"""Reference-calibrated radial measurements with a bounded position search."""

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .components import Component, component_specs
from .config import Settings
from .geometry import IMAGE_EXTENSIONS, align_plate, read_image
from .local_checks import compound_hubs, connector, fastener, is_fastener, pinion_hubs
from .preprocessing import check_quality, feature_maps

SEARCH_RADIUS = 32
FEATURE_TOLERANCES = {"gray": 0.08, "edge": 0.075,
                      "metal": 0.16, "brass": 0.16, "yellow": 0.16,
                      "clip": 0.16}


def measurement_kernels(spec: Component) -> list[np.ndarray]:
    radius = max(outer for _, _, outer in spec.measurements)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(xx, yy)
    angle = np.degrees(np.arctan2(yy, xx)) % 360
    sectors = [[sector] for sector in spec.sectors] if spec.split_sectors else [spec.sectors]
    kernels = []
    for _, inner, outer in spec.measurements:
        for group in sectors:
            visible = np.zeros(distance.shape, dtype=bool)
            for start, end in group:
                visible |= (angle >= start) & (angle < end)
            mask = (distance >= inner) & (distance < outer) & visible
            kernel = mask.astype(np.float32)
            kernel /= kernel.sum()
            kernels.append(kernel)
    return kernels


def measurement_features(spec: Component) -> list[str]:
    count = len(spec.sectors) if spec.split_sectors else 1
    return [feature for feature, _, _ in spec.measurements for _ in range(count)]


def measurements(maps: dict[str, np.ndarray], spec: Component,
                 kernels: list[np.ndarray], search: int) -> np.ndarray:
    """Measure each annulus at all candidate centres using OpenCV correlation."""
    size = kernels[0].shape[0] + 2 * search
    responses = []
    for feature, kernel in zip(measurement_features(spec), kernels):
        region = cv2.getRectSubPix(maps[feature], (size, size), spec.center)
        responses.append(cv2.matchTemplate(region, kernel, cv2.TM_CCORR))
    return np.stack(responses, axis=-1)


@dataclass
class Calibration:
    spec: Component
    kernels: list[np.ndarray]
    references: np.ndarray
    tolerances: np.ndarray
    blob_shapes: np.ndarray
    hub_anchor: np.ndarray | None = None


def blob_feature(spec: Component) -> str:
    feature = spec.measurements[0][0]
    return feature if feature in {"brass", "yellow", "clip"} else (
        "metal" if spec.key.startswith("washer_") else "")


def component_result(spec: Component, status: str, offset: tuple, distance: float,
                     evidence: dict | None = None) -> dict:
    found = status in {"present", "misplaced"}
    return {
        "key": spec.key, "name": spec.name, "status": status,
        "expected": list(spec.center),
        "observed": [round(spec.center[0] + offset[0], 2), round(spec.center[1] + offset[1], 2)] if found else None,
        "radius": max(outer for _, _, outer in spec.measurements),
        "distance": round(float(distance), 4), "offset_px": round(float(np.hypot(*offset)), 2),
        "tolerance_px": spec.tolerance, "note": spec.note, "evidence": evidence or {},
        "visibility": "partial" if spec.partial_visibility else "full",
    }


def blobs(maps: dict[str, np.ndarray], spec: Component, search: int = SEARCH_RADIUS) -> list[tuple]:
    """Locate distinctive coloured parts; size filtering is learned from references."""
    radius = max(outer for _, _, outer in spec.measurements) + search
    feature = maps[blob_feature(spec)]
    region = cv2.getRectSubPix(feature, (2 * radius + 1, 2 * radius + 1), spec.center)
    contours, _ = cv2.findContours((region > 0.5).astype(np.uint8),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 20:
            continue
        (x, y), r = cv2.minEnclosingCircle(contour)
        dx, dy = x - radius, y - radius
        if np.hypot(dx, dy) <= search:
            candidates.append((dx, dy, r, area))
    return candidates


class Inspector:
    def __init__(self, reference_dir: Path, settings: Settings | None = None):
        self.settings = settings or Settings()
        search = self.settings.search_radius_px
        paths = sorted(p for p in reference_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise ValueError(f"No reference images in {reference_dir}")
        self.reference_paths = paths
        reference_maps = []
        for path in paths:
            try:
                aligned, _ = align_plate(read_image(path))
                check_quality(aligned, self.settings.min_sharpness, self.settings.min_contrast)
                reference_maps.append(feature_maps(aligned))
            except ValueError as error:
                raise ValueError(f"Invalid reference {path}: {error}") from error
        self.calibrations = []
        for spec in component_specs():
            tolerance = (self.settings.occluded_screw_tolerance_px if spec.key == "motor_screw_upper" else
                         self.settings.fastener_tolerance_px if spec.key.startswith(("bolt_", "bearing_screw_")) else
                         self.settings.position_tolerance_px)
            spec = replace(spec, tolerance=tolerance)
            if is_fastener(spec) or spec.key == "connector":
                self.calibrations.append(Calibration(spec, [], np.empty((0, 0)), np.empty(0), np.empty((0, 2))))
                continue
            kernels = measurement_kernels(spec)
            shapes = []
            vectors = []
            if blob_feature(spec):
                for maps in reference_maps:
                    candidates = blobs(maps, spec, search)
                    if not candidates:
                        raise ValueError(f"Cannot calibrate visible part: {spec.name}")
                    nearest = min(candidates, key=lambda b: np.hypot(b[0], b[1]))
                    shapes.append(nearest[2:])
                    response = measurements(maps, spec, kernels, search)
                    vectors.append(response[int(round(nearest[1])) + search,
                                            int(round(nearest[0])) + search])
            else:
                vectors = [measurements(maps, spec, kernels, 0)[0, 0] for maps in reference_maps]
            vectors = np.array(vectors)
            floor = np.array([FEATURE_TOLERANCES[feature] for feature in measurement_features(spec)])
            tolerances = np.maximum(floor, np.ptp(vectors, axis=0) * 1.5)
            hub_offsets = []
            if spec.key == "compound_gear":
                for maps in reference_maps:
                    hubs = compound_hubs(maps, spec, search)
                    if hubs:
                        hub_offsets.append(min(hubs, key=lambda h: np.hypot(*h.offset)).offset)
            anchor = np.mean(hub_offsets, axis=0) if hub_offsets else None
            self.calibrations.append(Calibration(spec, kernels, vectors, tolerances,
                                                 np.array(shapes), anchor))

    def inspect(self, image: np.ndarray, filename: str = "") -> dict:
        started = perf_counter()
        aligned, transform = align_plate(image)
        quality = check_quality(aligned, self.settings.min_sharpness, self.settings.min_contrast)
        maps = feature_maps(aligned)
        components = [{"key": "base_plate", "name": "Base plate", "status": "present",
                       "visibility": "full",
                       "expected": [644, 448], "observed": [644, 448],
                       "radius": 0, "distance": 0.0, "offset_px": 0.0,
                       "note": "Rectangular plate boundary located and geometry checked."}]
        for calibration in self.calibrations:
            spec = calibration.spec
            # A wider washer search recovers shifted rings near the previous
            # boundary. Acceptance remains governed by the same 8px tolerance.
            search = (self.settings.washer_search_radius_px if spec.key.startswith("washer_")
                      else self.settings.search_radius_px)
            if is_fastener(spec) or spec.key == "connector":
                detected = fastener(maps, spec, search) if is_fastener(spec) else connector(maps, spec, search)
                if detected is None:
                    components.append(component_result(spec, "missing_or_misplaced", (0, 0), 2.0,
                                      {"method": "local_geometry", "reason": "No matching visible shape at the expected location or in its search region"}))
                else:
                    status = "present" if np.hypot(*detected.offset) <= spec.tolerance else "misplaced"
                    components.append(component_result(spec, status, detected.offset, detected.distance, detected.evidence))
                continue
            observed = measurements(maps, spec, calibration.kernels, search)
            difference = (observed[:, :, None, :] - calibration.references) / calibration.tolerances
            if spec.key == "output_retainer":
                # Both nut and washer evidence must pass; averaging the two
                # could conceal a missing washer behind a clearly visible nut.
                per_reference = np.maximum(np.mean(difference[..., :3] ** 2, axis=-1),
                                           np.mean(difference[..., 3:] ** 2, axis=-1))
            else:
                per_reference = np.mean(difference ** 2, axis=-1)
            distance = np.sqrt(per_reference).min(axis=-1)
            yy, xx = np.mgrid[-search:search + 1, -search:search + 1]
            offsets = np.hypot(xx, yy)
            if spec.key == "compound_gear" and calibration.hub_anchor is not None:
                hubs = compound_hubs(maps, spec, search)
                candidates = []
                for hub in hubs:
                    # Plate-plane registration leaves a small shaft/gear-plane
                    # parallax. Appearance may match nearby, but position comes
                    # from the shaft relative to its calibrated reference centre.
                    local = np.hypot(xx - hub.offset[0], yy - hub.offset[1]) <= 8
                    error = float(distance[local].min())
                    offset = np.array(hub.offset) - calibration.hub_anchor
                    candidates.append((error + np.hypot(*offset) * 0.003, error, offset, hub))
                if candidates:
                    _, error, offset, hub = min(candidates, key=lambda c: c[0])
                    status = ("missing_or_misplaced" if error > 1.0 else
                              "present" if np.hypot(*offset) <= spec.tolerance else
                              "misplaced" if error <= 0.5 else "missing_or_misplaced")
                    expected = np.array(spec.center) + calibration.hub_anchor
                    evidence = {"method": "calibrated_hub_and_radial_appearance", **hub.evidence,
                                "expected_hub": np.round(expected, 2).tolist(),
                                "verification_radius_px": 8}
                    result = component_result(spec, status, offset, error, evidence)
                    result["expected"] = np.round(expected, 2).tolist()
                    if result["observed"] is not None:
                        result["observed"] = np.round(np.array(spec.center) + hub.offset, 2).tolist()
                    components.append(result)
                    continue
            if spec.key == "pinion":
                # Appearance averages are too ambiguous to localize a toothed
                # gear under noise/blur. Localize its hub geometrically first;
                # retain the radial measurements to verify that a gear exists.
                candidates = []
                for hub in pinion_hubs(maps, spec, search):
                    local = np.hypot(xx - hub.offset[0], yy - hub.offset[1]) <= 3
                    error = float(distance[local].min())
                    candidates.append((error + np.hypot(*hub.offset) * 0.003, error, hub))
                if not candidates:
                    components.append(component_result(spec, "missing_or_misplaced", (0, 0), 2.0,
                                      {"method": "hub_geometry_and_radial_appearance", "reason": "No visible circular hub localized"}))
                    continue
                _, error, hub = min(candidates, key=lambda candidate: candidate[0])
                status = ("missing_or_misplaced" if error > 1.0 else
                          "present" if np.hypot(*hub.offset) <= spec.tolerance else
                          "misplaced" if error <= 0.5 else "missing_or_misplaced")
                evidence = {"method": "hub_geometry_and_radial_appearance", **hub.evidence,
                            "verification_radius_px": 3}
                # Placement uses the observed hub, not the nearby appearance
                # sample. The 8px position tolerance therefore stays unchanged.
                components.append(component_result(spec, status, hub.offset, error, evidence))
                continue
            objective = distance + offsets * 0.003
            if blob_feature(spec):
                candidates = []
                for dx, dy, radius, area in blobs(maps, spec, search):
                    ratio = np.array([radius, area]) / calibration.blob_shapes
                    if np.any(np.all((ratio > (0.75, 0.55)) & (ratio < (1.25, 1.5)), axis=1)):
                        candidates.append((dx, dy))
                objective = np.full_like(distance, np.inf)
                for dx, dy in candidates:
                    x, y = int(round(dx)) + search, int(round(dy)) + search
                    objective[y, x] = distance[y, x] + np.hypot(dx, dy) * 0.003
                if not candidates:
                    distance[:] = np.maximum(distance, 2.0)
                    objective = distance + offsets * 0.003
            objective = np.where(offsets <= search, objective, np.inf)
            if not np.any(np.isfinite(objective)):
                # A blob on the search boundary can round outside the allowed
                # grid. Report uncertainty instead of selecting an infinite cost.
                distance = np.maximum(distance, 2.0)
                objective = np.where(offsets <= search, distance + offsets * 0.003, np.inf)
            y, x = np.unravel_index(np.argmin(objective), objective.shape)
            if not blob_feature(spec):
                # Radial evidence has a broad minimum, especially under changing
                # shadows. Require a material improvement before declaring a
                # displacement; small numerical minima are not position evidence.
                nearby = np.where(offsets <= spec.tolerance, objective, np.inf)
                ny, nx = np.unravel_index(np.argmin(nearby), nearby.shape)
                if distance[ny, nx] <= 1.0 and distance[ny, nx] - distance[y, x] < 0.15:
                    y, x = ny, nx
            if distance[y, x] > 1.0:
                status = "missing_or_misplaced"
            elif offsets[y, x] > spec.tolerance:
                # Weak evidence at an off-centre location is not enough to
                # distinguish a displaced part from an unrelated nearby edge.
                status = "misplaced" if distance[y, x] <= 0.5 else "missing_or_misplaced"
            else:
                status = "present"
            offset = (int(xx[y, x]), int(yy[y, x]))
            components.append(component_result(spec, status, offset, distance[y, x],
                              {"method": "reference_radial_geometry"}))
        faults = [c for c in components if c["status"] != "present"]
        return {"image": filename, "verdict": "NOT OK" if faults else "OK",
                "inspection_status": "complete", "scope": "visible_surfaces", "quality": quality,
                "coverage": {"checked_components": len(components),
                             "partially_observed": [c["key"] for c in components if c["visibility"] == "partial"]},
                "components": components, "faults": [c["key"] for c in faults],
                "seconds": round(perf_counter() - started, 4),
                "transform": transform.tolist(),
                "limitations": ["Only visible surfaces are checked; concealed hardware, "
                                "stack depth, torque and electrical contact cannot be verified."]}

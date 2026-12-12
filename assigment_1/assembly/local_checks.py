"""Local contrast and geometry checks, independent of reference-image templates."""

from dataclasses import dataclass

import cv2
import numpy as np

from .components import Component


@dataclass
class Detection:
    offset: tuple[float, float]
    distance: float
    evidence: dict


def is_fastener(spec: Component) -> bool:
    return spec.key.startswith(("bolt_", "bearing_screw_", "motor_screw_"))


def pinion_hubs(maps: dict[str, np.ndarray], spec: Component, search: int) -> list[Detection]:
    """Localize the bright circular shaft, independently of the gear's phase.

    A shaft alone is not proof that the pinion is present. The caller must also
    verify the surrounding gear appearance at this independently observed centre.
    """
    return circular_hubs(maps, spec, search, (8, 24), 20, 0.65)


def compound_hubs(maps: dict[str, np.ndarray], spec: Component, search: int) -> list[Detection]:
    """Observe the compound shaft centre separately from broad gear annuli."""
    return circular_hubs(maps, spec, search, (24, 36), 25, 0.75)


def circular_hubs(maps: dict[str, np.ndarray], spec: Component, search: int,
                  radii: tuple[int, int], background_sigma: int, minimum_fill: float) -> list[Detection]:
    radius = search + radii[1] + 6
    size = (2 * radius + 1,) * 2
    gray = cv2.getRectSubPix(maps["gray"], size, spec.center)
    metal = cv2.getRectSubPix(maps["metal"], size, spec.center) > 0.5
    relative = gray / np.maximum(cv2.GaussianBlur(gray, (0, 0), background_sigma), 0.03)
    contrast = 1.12 if spec.key == "pinion" else 1.10
    contours, _ = cv2.findContours(((relative > contrast) & metal).astype(np.uint8),
                                  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        (x, y), observed_radius = cv2.minEnclosingCircle(contour)
        if not radii[0] < observed_radius < radii[1]:
            continue
        fill = cv2.contourArea(contour) / (np.pi * observed_radius ** 2)
        offset = (x - radius, y - radius)
        if fill < minimum_fill or np.hypot(*offset) > search:
            continue
        candidates.append(Detection(offset, 1 - fill, {
            "hub_radius_px": round(observed_radius, 2), "hub_fill": round(fill, 3)}))
    return candidates


def hexagon_support(gradient_x: np.ndarray, gradient_y: np.ndarray,
                    anchor: tuple, radius: float) -> tuple | None:
    """Require long, straight hexagon sides; a circular washer is insufficient.

    Three supported sides allow illumination to hide the opposite bevels.
    Templates are analytic geometry, not crops of supplied reference images.
    """
    # Stable gradient directions distinguish straight head sides from tangents
    # to a circular washer, even when a local shadow darkens the empty centre.
    gradient_x = cv2.GaussianBlur(gradient_x, (3, 3), 0.8)
    gradient_y = cv2.GaussianBlur(gradient_y, (3, 3), 0.8)
    steps = np.arange(-8, 9, 2)
    cy, cx, rotation, scale = np.meshgrid(steps, steps, np.arange(0, 60, 5),
                                         [0.90, 1.0, 1.08], indexing="ij")
    centers = np.column_stack([cx.ravel() + anchor[0], cy.ravel() + anchor[1]])
    phases = np.deg2rad(rotation.ravel()[:, None] + np.arange(6) * 60)
    vertices = np.stack([np.cos(phases), np.sin(phases)], axis=-1) * (scale.ravel() * radius)[:, None, None]
    along = np.linspace(0.15, 0.85, 9)
    points = vertices[:, :, None, :] * (1 - along[None, None, :, None])
    points += np.roll(vertices, -1, axis=1)[:, :, None, :] * along[None, None, :, None]
    normals = np.stack([np.cos(phases + np.pi / 6), np.sin(phases + np.pi / 6)], axis=-1)
    points = points[:, :, :, None, :] + normals[:, :, None, None, :] * np.array([-1, 0, 1])[None, None, None, :, None]
    points += centers[:, None, None, None, :]
    gx = points[..., 0].reshape(len(centers), -1).astype(np.float32)
    gy = points[..., 1].reshape(len(centers), -1).astype(np.float32)
    sampled_x = cv2.remap(gradient_x, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 6, 9, 3)
    sampled_y = cv2.remap(gradient_y, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 6, 9, 3)
    strength = np.hypot(sampled_x, sampled_y)
    alignment = np.abs(sampled_x * normals[:, :, None, None, 0] +
                       sampled_y * normals[:, :, None, None, 1]) / np.maximum(strength, 1e-6)
    coverage = ((strength > 0.18) & (alignment > 0.995)).any(axis=-1).mean(axis=-1)
    supported = (coverage >= 0.7).sum(axis=-1)
    if not np.any(supported >= 3):
        return None
    score = np.sort(coverage, axis=-1)[:, -3:].mean(axis=-1)
    score = np.where(supported >= 3, score - np.linalg.norm(centers - anchor, axis=1) * 0.003, -1)
    best = int(score.argmax())
    return centers[best], int(supported[best]), float(np.sort(coverage[best])[-3:].mean())


def fastener(maps: dict[str, np.ndarray], spec: Component, search: int) -> Detection | None:
    """Find a compact dark head with a sharp boundary on a neutral metal surface.

    Dividing by a smooth local background suppresses broad illumination changes.
    A shadow alone must not satisfy the head-size and sharp-edge requirements.
    """
    outer = max(r for feature, _, r in spec.measurements if feature == "edge")
    expected_radius = outer * (0.94 if spec.key.startswith("bolt_") else
                               0.83 if spec.key.startswith("bearing_screw_") else 0.90)
    partial = spec.key == "motor_screw_upper"
    radius = search + outer + 8
    size = (2 * radius + 1,) * 2
    gray = cv2.getRectSubPix(maps["gray"], size, spec.center)
    metal = cv2.getRectSubPix(maps["metal"], size, spec.center) > 0.5
    background = cv2.GaussianBlur(gray, (0, 0), expected_radius)
    relative = gray / np.maximum(background, 0.03)
    gradient_x = cv2.Sobel(relative, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(relative, cv2.CV_32F, 0, 1)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    anchor = None
    if spec.key.startswith("bolt_"):
        # The neutral outer disc localizes the assembly independently of which
        # bevel on its head happens to be lit. Head evidence is still required.
        discs, _ = cv2.findContours(metal.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        anchors = []
        for disc in discs:
            (ax, ay), ar = cv2.minEnclosingCircle(disc)
            if 27 < ar < 48 and np.hypot(ax - radius, ay - radius) <= search:
                anchors.append((ax - radius, ay - radius))
        anchor = min(anchors, key=lambda point: np.hypot(*point), default=None)
    head_to_rim = None
    if anchor is not None:
        yy, xx = np.indices(gray.shape)
        radial = np.hypot(xx - radius - anchor[0], yy - radius - anchor[1])
        core = radial < expected_radius * 0.48
        rim = (radial > expected_radius * 1.06) & (radial < expected_radius * 1.22) & metal
        if metal[core].mean() < 0.65:
            return None
        if np.count_nonzero(rim) > 100:
            head_to_rim = float(np.median(gray[core])) / max(float(np.percentile(gray[rim], 75)), 0.03)
            if head_to_rim > 0.80:
                return None
    mask = ((relative < 0.90) & metal).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edges = ((gradient > 0.18) & metal).astype(np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edge_contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours) + list(edge_contours)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        (x, y), observed_radius = cv2.minEnclosingCircle(contour)
        offset = (x - radius, y - radius)
        if np.hypot(*offset) > search:
            continue
        ratio = observed_radius / expected_radius
        if not (0.25 if partial else 0.65) < ratio < 1.22:
            continue
        fill = area / max(np.pi * observed_radius ** 2, 1)
        if area < (25 if partial else 100) or fill < 0.32:
            continue
        points = contour[:, 0]
        sharpness = float(np.mean(gradient[points[:, 1], points[:, 0]]))
        if sharpness < 0.10:
            continue
        error = 0.4 * abs(1 - ratio) + 0.3 * (1 - fill) + 0.3 * (1 - min(sharpness / 0.4, 1))
        hull = cv2.convexHull(contour)
        vertices = len(cv2.approxPolyDP(hull, cv2.arcLength(hull, True) * 0.025, True))
        if spec.key.startswith("bolt_") and not 5 <= vertices <= 7:
            continue
        evidence = {"method": "local_head_geometry", "radius_px": round(observed_radius, 2),
                    "fill": round(fill, 3), "boundary_gradient": round(sharpness, 3),
                    "vertices": vertices, "partial_visibility": partial}
        if head_to_rim is not None:
            evidence["head_to_rim_ratio"] = round(head_to_rim, 3)
        if anchor is not None:
            separation = float(np.hypot(offset[0] - anchor[0], offset[1] - anchor[1]))
            evidence["head_to_disc_offset_px"] = round(separation, 2)
            if separation <= expected_radius * 0.45:
                offset = anchor
        candidates.append(Detection(offset, error, evidence))
    if not candidates and anchor is not None:
        supported = hexagon_support(gradient_x, gradient_y,
                                   (anchor[0] + radius, anchor[1] + radius), expected_radius)
        if supported is not None:
            _, sides, coverage = supported
            candidates.append(Detection(anchor, 0.2 + (1 - coverage) * 0.3,
                              {"method": "hexagon_edge_support", "supported_sides": sides,
                               "edge_coverage": round(coverage, 3), "partial_visibility": False,
                               "head_to_rim_ratio": round(head_to_rim, 3) if head_to_rim is not None else None}))
    nearby = [item for item in candidates if np.hypot(*item.offset) <= spec.tolerance]
    return min(nearby or candidates, key=lambda item: np.hypot(*item.offset) * 0.003 + item.distance,
               default=None)


def connector(maps: dict[str, np.ndarray], spec: Component, search: int) -> Detection | None:
    """Find a rectangular light housing relative to its neighbourhood and socket."""
    radius = search + 45
    size = (2 * radius + 1,) * 2
    gray = cv2.getRectSubPix(maps["gray"], size, spec.center)
    metal = cv2.getRectSubPix(maps["metal"], size, spec.center) > 0.5
    local = cv2.GaussianBlur(gray, (0, 0), 20)
    relative = gray / np.maximum(local, 0.03)
    contours = []
    # A shadow can join the housing to the grey mounting plate at one contrast
    # level. Search a small range, retaining the same shape and socket checks.
    for contrast in (1.12, 1.3, 1.5):
        mask = ((relative > contrast) & metal).astype(np.uint8)
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours.extend(found)
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (34 <= width <= 76 and 23 <= height <= 60 and 1.0 < width / height < 2.2):
            continue
        fill = cv2.contourArea(contour) / (width * height)
        if fill < 0.65:
            continue
        offset = (x + (width - 1) / 2 - radius, y + (height - 1) / 2 - radius)
        if np.hypot(*offset) > search or y + height + 14 >= gray.shape[0]:
            continue
        left, right = x + width // 4, x + 3 * width // 4
        socket = gray[y + height + 2:y + height + 14, left:right]
        housing = gray[y + height - 12:y + height - 3, left:right]
        socket_neutral = float(metal[y + height + 2:y + height + 14, left:right].mean())
        # Adjacent surfaces experience similar illumination. The surrounding
        # blue plate can be in a different shadow and is a poor socket reference.
        socket_ratio = float(np.median(socket)) / max(float(np.median(housing)), 0.03)
        if socket_ratio > 0.70 or socket_neutral < 0.65:
            continue
        error = (abs(width / 56 - 1) + abs(height / 40 - 1) + 1 - fill) / 3
        candidates.append(Detection(offset, error, {
            "method": "local_housing_and_socket", "width_px": width, "height_px": height,
            "fill": round(fill, 3), "socket_housing_ratio": round(socket_ratio, 3),
            "socket_neutral_fraction": round(socket_neutral, 3)}))
    return min(candidates, key=lambda item: np.hypot(*item.offset) * 0.003 + item.distance,
               default=None)

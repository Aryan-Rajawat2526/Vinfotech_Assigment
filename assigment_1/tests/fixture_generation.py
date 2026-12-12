"""Deterministic temporary inputs and scoring helpers for automated tests.

Pixel edits exercise software behaviour, not independently captured assemblies.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from assembly.geometry import PLATE_SIZE, align_plate, read_image
from assembly.reporting import atomic_write, write_json

SOURCE_NAMES = [f"test_{index:02d}.png" for index in range(1, 7)]
ORIGINAL_FAULTS = {"test_01.png": ["output_retainer"], "test_04.png": ["idler_circlip"],
                   "test_06.png": ["idler_gear", "idler_circlip"]}


def image_filename(index: int) -> str:
    return f"test_{index:02d}.png"


def original_path(pack: Path, source_name: str) -> Path:
    return pack / "test_images" / source_name


def scenarios() -> list[dict]:
    """Parameters and expected outcomes are independent of inspector predictions."""
    cases = [
        ("noise_light", "test_02.png", [{"type": "noise", "sigma": 2}], []),
        ("noise_moderate", "test_03.png", [{"type": "noise", "sigma": 6}], []),
        ("salt_pepper", "test_05.png", [{"type": "salt_pepper", "fraction": .002}], []),
        ("blur_mild", "test_02.png", [{"type": "blur", "sigma": .6}], []),
        ("blur_moderate", "test_03.png", [{"type": "blur", "sigma": 1.2}], []),
        ("blur_severe_recapture", "test_05.png", [{"type": "blur", "sigma": 4}], []),
        ("exposure_dark", "test_05.png", [{"type": "exposure", "gain": .75}], []),
        ("exposure_bright", "test_02.png", [{"type": "exposure", "gain": 1.2}], []),
        ("lighting_gradient", "test_03.png", [{"type": "gradient", "left": .7, "right": 1.15}], []),
        ("white_balance", "test_05.png", [{"type": "white_balance", "bgr_gains": [.9, 1.05, 1.1]}], []),
        ("shadow_connector", "test_02.png", [{"type": "shadow", "center": [1210, 340], "sigma": 90, "strength": .35}], []),
        ("shadow_diagonal", "test_03.png", [{"type": "shadow_band", "strength": .35, "softness": 8}], []),
        ("rotate_plus5_shift", "test_02.png", [{"type": "pose", "angle_ccw": 5, "shift": [12, -8]}], []),
        ("rotate_minus5_shift", "test_05.png", [{"type": "pose", "angle_ccw": -5, "shift": [-10, 12]}], []),
        ("perspective_mild", "test_02.png", [{"type": "perspective"}], []),
        ("gear_rotated_45", "test_05.png", [{"type": "edit", "name": "gear_rotate", "angle_ccw": 45}], []),
        ("gear_rotated_100_noise", "test_02.png", [{"type": "edit", "name": "gear_rotate", "angle_ccw": 100},
                                                   {"type": "exposure", "gain": .9}, {"type": "noise", "sigma": 1.5}], []),
        ("missing_corner_fastener", "test_05.png", [{"type": "edit", "name": "missing_corner"}], ["bolt_top_left", "washer_top_left"]),
        ("missing_output_nut", "test_02.png", [{"type": "edit", "name": "missing_retainer"}], ["output_retainer"]),
        ("missing_idler_circlip", "test_03.png", [{"type": "edit", "name": "missing_idler_clip"}], ["idler_circlip"]),
        ("missing_compound_circlip", "test_05.png", [{"type": "edit", "name": "missing_compound_clip"}], ["compound_circlip"]),
        ("missing_connector", "test_02.png", [{"type": "edit", "name": "missing_connector"}], ["connector"]),
        ("displaced_corner_fastener", "test_03.png", [{"type": "edit", "name": "move_corner", "shift": [24, 0]}], ["bolt_top_left", "washer_top_left"]),
        ("missing_idler_combined", "test_06.png", [{"type": "pose", "angle_ccw": 2, "shift": [8, 5]},
                                                 {"type": "exposure", "gain": .9}, {"type": "noise", "sigma": 2}], ["idler_gear", "idler_circlip"]),
        ("noise_stronger", "test_03.png", [{"type": "noise", "sigma": 9}], []),
        ("salt_pepper_dark", "test_05.png", [{"type": "salt_pepper", "fraction": .006},
                                             {"type": "exposure", "gain": .85}], []),
        ("motion_blur", "test_05.png", [{"type": "motion_blur", "size": 5, "angle_ccw": 30}], []),
        ("blur_strong", "test_02.png", [{"type": "blur", "sigma": 2}], []),
        ("blur_noise_recapture", "test_03.png", [{"type": "blur", "sigma": 4},
                                                 {"type": "noise", "sigma": 6}], []),
        ("exposure_darker", "test_02.png", [{"type": "exposure", "gain": .6}], []),
        ("exposure_brighter", "test_05.png", [{"type": "exposure", "gain": 1.4}], []),
        ("gradient_reversed", "test_03.png", [{"type": "gradient", "left": 1.2, "right": .65}], []),
        ("white_balance_cool", "test_02.png", [{"type": "white_balance", "bgr_gains": [1.15, 1, .85]}], []),
        ("shadow_opposite_diagonal", "test_05.png", [{"type": "shadow_band", "strength": .4, "softness": 18,
                                                     "slope": -.9, "center_fraction": [.7, .3], "half_width": 160}], []),
        ("rotate_plus8_shift", "test_02.png", [{"type": "pose", "angle_ccw": 8, "shift": [5, 0]}], []),
        ("rotate_minus8_shift", "test_05.png", [{"type": "pose", "angle_ccw": -8, "shift": [-5, 3]}], []),
        ("rotate_plus10_noise", "test_03.png", [{"type": "pose", "angle_ccw": 10, "shift": [0, 0]},
                                                {"type": "exposure", "gain": .9}, {"type": "noise", "sigma": 3}], []),
        ("missing_bottom_right_rotated", "test_02.png", [{"type": "edit", "name": "missing_corner", "center": [1228, 835]},
                                                        {"type": "pose", "angle_ccw": -6, "shift": [0, 0]}],
         ["bolt_bottom_right", "washer_bottom_right"]),
        ("displaced_top_right_dark", "test_05.png", [{"type": "edit", "name": "move_corner", "center": [1228, 61], "shift": [-26, 10]},
                                                     {"type": "exposure", "gain": .85}], ["bolt_top_right", "washer_top_right"]),
        ("displaced_bottom_left_noise", "test_03.png", [{"type": "edit", "name": "move_corner", "center": [61, 835], "shift": [22, -14]},
                                                        {"type": "noise", "sigma": 3}], ["bolt_bottom_left", "washer_bottom_left"]),
        ("missing_connector_shadow", "test_05.png", [{"type": "edit", "name": "missing_connector"},
                                                      {"type": "shadow", "center": [1210, 340], "sigma": 100, "strength": .3}], ["connector"]),
        ("missing_compound_clip_rotated", "test_02.png", [{"type": "edit", "name": "missing_compound_clip"},
                                                          {"type": "pose", "angle_ccw": 7, "shift": [0, 0]}], ["compound_circlip"]),
        ("missing_nut_and_idler_clip", "test_05.png", [{"type": "edit", "name": "missing_retainer"},
                                                       {"type": "edit", "name": "missing_idler_clip"}], ["output_retainer", "idler_circlip"]),
        ("missing_corner_and_connector", "test_03.png", [{"type": "edit", "name": "missing_corner"},
                                                         {"type": "edit", "name": "missing_connector"},
                                                         {"type": "exposure", "gain": .9}, {"type": "noise", "sigma": 3}],
         ["bolt_top_left", "washer_top_left", "connector"]),
        ("noise_shift_combined", "test_05.png", [{"type": "noise", "sigma": 4.5},
                                                  {"type": "pose", "angle_ccw": -3, "shift": [10, -6]}], []),
        ("noise_bright_combined", "test_02.png", [{"type": "noise", "sigma": 7.5},
                                                   {"type": "exposure", "gain": 1.1}], []),
        ("impulse_noise_medium", "test_03.png", [{"type": "salt_pepper", "fraction": .004}], []),
        ("motion_blur_diagonal", "test_02.png", [{"type": "motion_blur", "size": 7, "angle_ccw": -30}], []),
        ("motion_blur_vertical", "test_03.png", [{"type": "motion_blur", "size": 9, "angle_ccw": 90}], []),
        ("blur_lower_resolution", "test_05.png", [{"type": "blur", "sigma": .9},
                                                   {"type": "exposure", "gain": .8}, {"type": "resize", "scale": .8}], []),
        ("defocus_warm_recapture", "test_02.png", [{"type": "blur", "sigma": 5},
                                                    {"type": "white_balance", "bgr_gains": [.9, 1, 1.1]}], []),
        ("defocus_noise_pose_recapture", "test_05.png", [{"type": "blur", "sigma": 4},
                                                          {"type": "noise", "sigma": 3},
                                                          {"type": "pose", "angle_ccw": 2, "shift": [0, 0]}], []),
        ("exposure_half", "test_03.png", [{"type": "exposure", "gain": .5}], []),
        ("overexposure_recapture", "test_03.png", [{"type": "exposure", "gain": 2.5}], []),
        ("gradient_wider_range", "test_05.png", [{"type": "gradient", "left": .55, "right": 1.25}], []),
        ("white_balance_warmer", "test_03.png", [{"type": "white_balance", "bgr_gains": [.85, 1, 1.2]}], []),
        ("shadow_output_broad", "test_02.png", [{"type": "shadow", "center": [600, 700], "sigma": 160, "strength": .45}], []),
        ("shadow_vertical_narrow", "test_03.png", [{"type": "shadow_band", "center_fraction": [.3, .5],
                                                     "slope": 0, "half_width": 70, "softness": 14, "strength": .3}], []),
        ("shadow_motor_shallow", "test_05.png", [{"type": "shadow_band", "center_fraction": [.6, .3],
                                                   "slope": 4, "half_width": 250, "softness": 24, "strength": .35}], []),
        ("rotate_minus10", "test_05.png", [{"type": "pose", "angle_ccw": -10, "shift": [-3, -3]}], []),
        ("rotate_plus6_jpeg", "test_03.png", [{"type": "pose", "angle_ccw": 6, "shift": [0, 0]},
                                               {"type": "jpeg", "quality": 85}], []),
        ("rotate_minus7_noise", "test_02.png", [{"type": "pose", "angle_ccw": -7, "shift": [0, 0]},
                                                 {"type": "noise", "sigma": 4}], []),
        ("perspective_jpeg", "test_05.png", [{"type": "perspective"}, {"type": "jpeg", "quality": 80}], []),
        ("gear_face135_rotated", "test_03.png", [{"type": "edit", "name": "gear_rotate", "angle_ccw": 135},
                                                  {"type": "pose", "angle_ccw": 3, "shift": [0, 0]}], []),
        ("missing_bottom_left_fastener", "test_02.png", [{"type": "edit", "name": "missing_corner", "center": [61, 835]}],
         ["bolt_bottom_left", "washer_bottom_left"]),
        ("missing_top_left_soft_blur", "test_02.png", [{"type": "edit", "name": "missing_corner"},
                                                       {"type": "blur", "sigma": .5}], ["bolt_top_left", "washer_top_left"]),
        ("missing_top_right_gradient", "test_03.png", [{"type": "edit", "name": "missing_corner", "center": [1228, 61]},
                                                       {"type": "gradient", "left": .85, "right": 1.05}],
         ["bolt_top_right", "washer_top_right"]),
        ("displaced_bottom_right", "test_05.png", [{"type": "edit", "name": "move_corner", "center": [1228, 835], "shift": [-25, -18]}],
         ["bolt_bottom_right", "washer_bottom_right"]),
        ("displaced_top_left_rotated", "test_02.png", [{"type": "edit", "name": "move_corner", "shift": [18, 20]},
                                                       {"type": "pose", "angle_ccw": 4, "shift": [0, 0]}],
         ["bolt_top_left", "washer_top_left"]),
        ("missing_nut_dark", "test_03.png", [{"type": "edit", "name": "missing_retainer"},
                                             {"type": "exposure", "gain": .75}], ["output_retainer"]),
        ("missing_idler_clip_noise_rotation", "test_05.png", [{"type": "edit", "name": "missing_idler_clip"},
                                                              {"type": "noise", "sigma": 3},
                                                              {"type": "pose", "angle_ccw": -4, "shift": [0, 0]}], ["idler_circlip"]),
        ("missing_connector_and_compound_clip", "test_02.png", [{"type": "edit", "name": "missing_connector"},
                                                                 {"type": "edit", "name": "missing_compound_clip"},
                                                                 {"type": "exposure", "gain": 1.1}], ["connector", "compound_circlip"]),
        ("missing_idler_noisy_cool", "test_06.png", [{"type": "noise", "sigma": 5},
                                                     {"type": "pose", "angle_ccw": -3, "shift": [0, 0]},
                                                     {"type": "white_balance", "bgr_gains": [1.05, .95, 1]}], ["idler_gear", "idler_circlip"]),
        ("missing_opposite_corners_shadow", "test_05.png", [{"type": "edit", "name": "missing_corner"},
                                                             {"type": "edit", "name": "missing_corner", "center": [1228, 835]},
                                                             {"type": "shadow", "center": [700, 750], "sigma": 150, "strength": .2}],
         ["bolt_top_left", "washer_top_left", "bolt_bottom_right", "washer_bottom_right"]),
        ("noise_shadow_combined", "test_02.png", [{"type": "noise", "sigma": 6},
                                                   {"type": "shadow", "center": [800, 700], "sigma": 140, "strength": .3},
                                                   {"type": "exposure", "gain": .95}], []),
        ("impulse_jpeg", "test_05.png", [{"type": "salt_pepper", "fraction": .003}, {"type": "jpeg", "quality": 70}], []),
        ("motion_diagonal_dark", "test_03.png", [{"type": "motion_blur", "size": 7, "angle_ccw": 45},
                                                  {"type": "exposure", "gain": .7}], []),
        ("defocus_cool_recapture", "test_05.png", [{"type": "blur", "sigma": 4.5},
                                                    {"type": "white_balance", "bgr_gains": [1.1, 1, .9]}], []),
        ("shadow_blur_recapture", "test_02.png", [{"type": "shadow_band", "strength": .35, "slope": -.4,
                                                   "center_fraction": [.5, .5], "half_width": 220, "softness": 25},
                                                   {"type": "blur", "sigma": 5}], []),
        ("lighting_jpeg_gradient", "test_02.png", [{"type": "gradient", "left": 1.25, "right": .6},
                                                    {"type": "jpeg", "quality": 60}], []),
        ("shadow_double", "test_05.png", [{"type": "shadow", "center": [500, 400], "sigma": 120, "strength": .4},
                                           {"type": "shadow", "center": [1100, 850], "sigma": 100, "strength": .35}], []),
        ("crossing_shadow_bands", "test_03.png", [{"type": "shadow_band", "center_fraction": [.35, .45],
                                                    "slope": .7, "half_width": 80, "softness": 20, "strength": .25},
                                                   {"type": "shadow_band", "center_fraction": [.72, .55],
                                                    "slope": -.8, "half_width": 100, "softness": 18, "strength": .3}], []),
        ("cool_cast_dark", "test_05.png", [{"type": "white_balance", "bgr_gains": [1.1, .95, .9]},
                                            {"type": "exposure", "gain": .7}], []),
        ("high_resolution_noisy", "test_02.png", [{"type": "resize", "scale": 1.25}, {"type": "noise", "sigma": 3}], []),
        ("low_resolution_jpeg", "test_03.png", [{"type": "resize", "scale": .75}, {"type": "jpeg", "quality": 70}], []),
        ("rotate_minus9_bright", "test_05.png", [{"type": "pose", "angle_ccw": -9, "shift": [-5, -5]},
                                                  {"type": "exposure", "gain": 1.15}], []),
        ("rotate_plus9_perspective", "test_03.png", [{"type": "perspective"},
                                                      {"type": "pose", "angle_ccw": 9, "shift": [0, 0]}], []),
        ("gear_face75_noisy_cool", "test_02.png", [{"type": "edit", "name": "gear_rotate", "angle_ccw": 75},
                                                    {"type": "white_balance", "bgr_gains": [1.05, 1, .95]},
                                                    {"type": "noise", "sigma": 2}], []),
        ("missing_top_right_and_connector", "test_05.png", [{"type": "edit", "name": "missing_corner", "center": [1228, 61]},
                                                             {"type": "edit", "name": "missing_connector"},
                                                             {"type": "pose", "angle_ccw": -4, "shift": [0, 0]}],
         ["bolt_top_right", "washer_top_right", "connector"]),
        ("displaced_bottom_left_jpeg", "test_02.png", [{"type": "edit", "name": "move_corner", "center": [61, 835], "shift": [24, -22]},
                                                       {"type": "jpeg", "quality": 85}], ["bolt_bottom_left", "washer_bottom_left"]),
        ("missing_both_circlips_dark", "test_03.png", [{"type": "edit", "name": "missing_idler_clip"},
                                                      {"type": "edit", "name": "missing_compound_clip"},
                                                      {"type": "exposure", "gain": .8}], ["idler_circlip", "compound_circlip"]),
        ("missing_nut_connector_rotated", "test_05.png", [{"type": "edit", "name": "missing_retainer"},
                                                         {"type": "edit", "name": "missing_connector"},
                                                         {"type": "pose", "angle_ccw": 5, "shift": [0, 0]}], ["output_retainer", "connector"]),
        ("displaced_two_corners_noise", "test_03.png", [{"type": "edit", "name": "move_corner", "shift": [20, 18]},
                                                        {"type": "edit", "name": "move_corner", "center": [1228, 835], "shift": [-22, -18]},
                                                        {"type": "noise", "sigma": 2}],
         ["bolt_top_left", "washer_top_left", "bolt_bottom_right", "washer_bottom_right"]),
        ("missing_multiple_parts_shadow", "test_02.png", [{"type": "edit", "name": "missing_corner"},
                                                          {"type": "edit", "name": "missing_compound_clip"},
                                                          {"type": "edit", "name": "missing_connector"},
                                                          {"type": "shadow", "center": [500, 700], "sigma": 140, "strength": .2}],
         ["bolt_top_left", "washer_top_left", "compound_circlip", "connector"]),
    ]
    result = []
    for index, (name, source, operations, faults) in enumerate(cases, start=7):
        allowed = ["fault_detected" if faults else "accepted"]
        if name in {"blur_moderate", "blur_strong", "motion_blur", "motion_blur_diagonal",
                    "motion_blur_vertical", "blur_lower_resolution", "motion_diagonal_dark"}:
            allowed = ["accepted", "recapture_required"]
        elif name.endswith("_recapture"):
            allowed = ["recapture_required"]
        result.append({"filename": image_filename(index), "source": source,
                       "origin": "synthetic", "condition": name, "seed": 20261210 + index,
                       "operations": operations, "assembly_state": "NOT OK" if faults else "OK",
                       "allowed_dispositions": allowed, "required_faults": faults,
                       "expectation_basis": "Known source assembly plus recorded pixel transformations; not a physical rendering"})
    return result


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clipped(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def source_plate(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Registration uses the current plate detector. Pixel edits retain source
    # colours rather than adding white-balanced deltas to an unbalanced image.
    _, transform = align_plate(image)
    return cv2.warpPerspective(image, transform, PLATE_SIZE), transform


def edit_component(original: np.ndarray, operation: dict, donors: dict[str, np.ndarray]) -> np.ndarray:
    """Edit plate coordinates, then map only the changed pixels to the original.

    Local filling/patch substitution cannot recreate hidden 3-D surfaces. The
    manifest records these limitations instead of claiming photorealistic faults.
    """
    aligned, transform = source_plate(original)
    edited = aligned.copy()
    yy, xx = np.indices(aligned.shape[:2])
    name = operation["name"]
    plate = np.median(aligned[250:300, 100:150], axis=(0, 1)).astype(np.uint8)
    if name in {"missing_corner", "move_corner"}:
        cx, cy = operation.get("center", (61, 62))
        mask = np.hypot(xx - cx, yy - cy) < 51
        edited[mask] = plate
        if name == "move_corner":
            dx, dy = operation["shift"]
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            size = (aligned.shape[1], aligned.shape[0])
            moved = cv2.warpAffine(aligned, matrix, size)
            moved_mask = cv2.warpAffine(mask.astype(np.uint8), matrix, size, flags=cv2.INTER_NEAREST) > 0
            edited[moved_mask] = moved[moved_mask]
    elif name == "missing_retainer":
        # Reuse the visibly absent nut from the original test_01, rather than
        # inventing the appearance of the concealed hub. Washer status is unknown.
        mask = np.hypot(xx - 336, yy - 550) < 68
        edited[mask] = donors["test_01.png"][mask]
    elif name == "missing_idler_clip":
        mask = np.hypot(xx - 692, yy - 549) < 50
        edited[mask] = donors["test_04.png"][mask]
    elif name == "missing_compound_clip":
        radius = np.hypot(xx - 815, yy - 343)
        annulus = (radius > 48) & (radius < 60)
        color = np.median(aligned[annulus], axis=0).astype(np.uint8)
        edited[(radius > 28) & (radius < 47)] = color
    elif name == "missing_connector":
        edited[132:178, 1017:1082] = plate
    elif name == "gear_rotate":
        radius = np.hypot(xx - 344, yy - 548)
        matrix = cv2.getRotationMatrix2D((344, 548), operation["angle_ccw"], 1)
        size = (aligned.shape[1], aligned.shape[0])
        moved = cv2.warpAffine(aligned, matrix, size)
        # Rotate the entire face annulus, including holes and their inner walls.
        # Selecting only brass-coloured pixels leaves ghost edges at old holes.
        # The inner hub and outer teeth stay fixed: this is a 2-D face-pattern
        # fixture, not a re-rendered, mechanically coupled gear train.
        face = (radius > 78) & (radius < 190)
        edited[face] = moved[face]
    else:
        raise ValueError(f"Unknown component edit: {name}")
    difference = edited.astype(np.float32) - aligned.astype(np.float32)
    mapped = cv2.warpPerspective(difference, np.linalg.inv(transform),
                                (original.shape[1], original.shape[0]))
    return clipped(original.astype(np.float32) + mapped)


def make_variant(source: np.ndarray, case: dict, donors: dict) -> np.ndarray:
    rng = np.random.default_rng(case["seed"])
    image = source.copy()
    height, width = image.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    for operation in case["operations"]:
        kind = operation["type"]
        if kind == "edit":
            image = edit_component(image, operation, donors)
        elif kind == "noise":
            image = clipped(image.astype(np.float32) + rng.normal(0, operation["sigma"], image.shape))
        elif kind == "salt_pepper":
            random = rng.random((height, width))
            image[random < operation["fraction"] / 2] = 0
            image[random > 1 - operation["fraction"] / 2] = 255
        elif kind == "blur":
            image = cv2.GaussianBlur(image, (0, 0), operation["sigma"])
        elif kind == "motion_blur":
            size = operation["size"]
            kernel = np.zeros((size, size), np.float32)
            kernel[size // 2, :] = 1
            rotation = cv2.getRotationMatrix2D((size // 2, size // 2), operation["angle_ccw"], 1)
            kernel = cv2.warpAffine(kernel, rotation, (size, size))
            image = cv2.filter2D(image, -1, kernel / kernel.sum())
        elif kind == "exposure":
            image = clipped(image.astype(np.float32) * operation["gain"])
        elif kind == "white_balance":
            image = clipped(image.astype(np.float32) * operation["bgr_gains"])
        elif kind == "gradient":
            gain = operation["left"] + (operation["right"] - operation["left"]) * xx / (width - 1)
            image = clipped(image.astype(np.float32) * gain[:, :, None])
        elif kind == "shadow":
            x, y = operation["center"]
            gain = 1 - operation["strength"] * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * operation["sigma"] ** 2))
            image = clipped(image.astype(np.float32) * gain[:, :, None])
        elif kind == "shadow_band":
            cx, cy = operation.get("center_fraction", (.55, .5))
            coordinate = (xx - width * cx) + (yy - height * cy) * operation.get("slope", .6)
            half_width = operation.get("half_width", 180)
            inside = 0.5 * (np.tanh((coordinate + half_width) / operation["softness"])
                            - np.tanh((coordinate - half_width) / operation["softness"]))
            image = clipped(image.astype(np.float32) * (1 - operation["strength"] * inside[:, :, None]))
        elif kind == "pose":
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), operation["angle_ccw"], 1)
            matrix[:, 2] += operation["shift"]
            image = cv2.warpAffine(image, matrix, (width, height), borderValue=(175, 175, 175))
        elif kind == "perspective":
            src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            dst = np.float32([[50, 25], [width - 40, 10], [width - 15, height - 10], [15, height - 30]])
            image = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, dst),
                                        (width, height), borderValue=(175, 175, 175))
        elif kind == "jpeg":
            success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, operation["quality"]])
            if not success:
                raise OSError("Cannot encode JPEG compression fixture")
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        elif kind == "resize":
            scale = operation["scale"]
            image = cv2.resize(image, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            height, width = image.shape[:2]
            yy, xx = np.mgrid[:height, :width]
        else:
            raise ValueError(f"Unknown transformation: {kind}")
    return image


def prepare(pack: Path, replace_generated: bool = False, *, fixture_dir: Path | None = None) -> dict:
    """Build fixtures separately when requested, preserving the source dataset."""
    if fixture_dir is not None:
        source_root, fixture_root = pack.resolve(), fixture_dir.resolve()
        if fixture_root.is_relative_to(source_root) or source_root.is_relative_to(fixture_root):
            raise ValueError("Fixture storage must be separate from the input dataset")
    images = (fixture_dir if fixture_dir is not None else pack) / "test_images"
    manifest_path = images / "test_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"images": []}
    previous = {case["filename"]: case for case in previous["images"]}
    for name in SOURCE_NAMES:
        path = original_path(pack, name)
        if not path.is_file():
            raise ValueError(f"Missing original test image: {path}")
        recorded = previous.get(path.name)
        if recorded and recorded["sha256"] != digest(path.read_bytes()):
            raise ValueError(f"Original differs from recorded hash; refusing to overwrite: {path.name}")
    sources = {name: read_image(original_path(pack, name)) for name in SOURCE_NAMES}
    donors = {name: source_plate(sources[name])[0] for name in ("test_01.png", "test_04.png")}
    # The test-only pack includes exact original copies for inventory/scoring.
    # No primary input is renamed, rewritten or supplemented with generated files.
    if fixture_dir is not None:
        for name in SOURCE_NAMES:
            path = images / name
            data = original_path(pack, name).read_bytes()
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Original fixture differs from source; refusing to overwrite: {path}")
            if not path.exists():
                atomic_write(path, data)
    entries = []
    for index, name in enumerate(SOURCE_NAMES, start=1):
        faults = ORIGINAL_FAULTS.get(name, [])
        entries.append({"filename": image_filename(index), "source": name, "origin": "original",
                        "condition": "original", "operations": [], "assembly_state": "NOT OK" if faults else "OK",
                        "allowed_dispositions": ["fault_detected" if faults else "accepted"],
                        "required_faults": faults, "expectation_basis": "Manual visual review; provider test images are unlabelled"})
    for case in scenarios():
        image = make_variant(sources[case["source"]], case, donors)
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise OSError(f"Cannot encode {case['filename']}")
        path = images / case["filename"]
        data = encoded.tobytes()
        if path.exists() and path.read_bytes() != data:
            recorded = previous.get(case["filename"], {})
            if (not replace_generated or recorded.get("origin") != "synthetic"
                    or recorded.get("sha256") != digest(path.read_bytes())):
                raise ValueError(f"Refusing to overwrite a different or untracked image: {path}")
            atomic_write(path, data)
        if not path.exists():
            atomic_write(path, data)
        entries.append(case)
    if {p.name for p in images.glob("*.png")} != {case["filename"] for case in entries}:
        raise ValueError("Unexpected additional images in test_images; nothing will be deleted")
    for case in entries:
        case["source_sha256"] = digest(original_path(pack, case["source"]).read_bytes())
        case["sha256"] = digest((images / case["filename"]).read_bytes())
        case["decoded_bgr_sha256"] = digest(read_image(images / case["filename"]).tobytes())
    total = len(entries)
    if len({case["decoded_bgr_sha256"] for case in entries}) != total:
        raise ValueError(f"Expected {total} distinct image contents")
    manifest = {"schema_version": 1, "original_count": len(SOURCE_NAMES),
                "synthetic_count": total - len(SOURCE_NAMES), "total": total,
                "source_directory": "test_images", "image_directory": "test_images",
                "opencv": cv2.__version__, "numpy": np.__version__,
                "generator_sha256": digest(Path(__file__).read_bytes()),
                "notes": ["Expectations are defined independently; generation/evaluation never modifies detector rules.",
                          "Local painting and patch copying are approximate, not new physical captures.",
                          "Gear rotations change the face annulus (78-190px radius); the hub and outer teeth remain fixed.",
                          "Moderate/strong blur and motion blur permit correct inspection or explicit recapture, never invented part faults.",
                          "Severe blur requires incomplete inspection, even though its source assembly is good."],
                "images": entries}
    write_json(manifest_path, manifest)
    return manifest


def evaluate(manifest: dict, summary: dict) -> dict:
    total = len(manifest["images"])
    actual = {row["image"]: row for row in summary["results"]}
    if (len(summary["results"]) != total or len(actual) != total
            or set(actual) != {case["filename"] for case in manifest["images"]}):
        raise ValueError(f"Inspector summary must contain exactly the {total} manifest images")
    rows = []
    for case in manifest["images"]:
        result = actual[case["filename"]]
        if result.get("decoded_bgr_sha256") != case["decoded_bgr_sha256"]:
            raise ValueError(f"Result refers to a different image: {case['filename']}")
        disposition = ("recapture_required" if result.get("error") or result.get("inspection_status") == "incomplete"
                       else "accepted" if result["verdict"] == "OK" else "fault_detected")
        found, required = set(result["faults"]), set(case["required_faults"])
        missing, extra = sorted(required - found), sorted(found - required)
        passed = disposition in case["allowed_dispositions"] and not missing and not extra
        rows.append({"image": case["filename"], "origin": case["origin"], "condition": case["condition"],
                     "assembly_state": case["assembly_state"], "allowed_dispositions": case["allowed_dispositions"],
                     "actual_disposition": disposition, "actual_verdict": result["verdict"],
                     "actual_faults": sorted(found), "missed_faults": missing, "extra_faults": extra,
                     "error_code": result.get("error_code", ""), "error": result.get("error", ""),
                     "matches_expectation": passed})
    return {"total": len(rows), "matched": sum(row["matches_expectation"] for row in rows),
            "mismatched": sum(not row["matches_expectation"] for row in rows), "results": rows,
            "note": "Synthetic expectation agreement, not independent real-world accuracy"}

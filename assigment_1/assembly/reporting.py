"""Annotations and machine-readable reports from the same inspection records."""

import csv
import io
import json
import os
from pathlib import Path
import tempfile
import textwrap

import cv2
import numpy as np

from .geometry import PLATE_SIZE

GREEN, RED = (55, 180, 50), (45, 45, 225)


def atomic_write(path: Path, data: bytes) -> None:
    """Replace one output atomically; leave no partially written artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    atomic_write(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def annotate(image: np.ndarray, result: dict) -> np.ndarray:
    """Draw in source coordinates and keep descriptions in a separate legend."""
    height = max(image.shape[0], 1160)
    width = image.shape[1]
    canvas = np.full((height, width + 640, 3), 248, np.uint8)
    canvas[:image.shape[0], :width] = image
    color = GREEN if result["verdict"] == "OK" else RED
    title = "RECAPTURE REQUIRED" if result.get("error") else result["verdict"]
    cv2.putText(canvas, title, (width + 20, 45), 0, 0.85, color, 2)
    cv2.putText(canvas, result["image"][-64:], (width + 20, 78), 0, 0.48, (35, 35, 35), 1)
    cv2.putText(canvas, f"CPU inspection: {result['seconds']:.3f}s", (width + 20, 107),
                0, 0.55, (35, 35, 35), 1)
    cv2.putText(canvas, "Green: correctly placed   Red: fault", (width + 20, 137),
                0, 0.50, (35, 35, 35), 1)
    if result.get("error"):
        message = "No component verdicts were made. " + result["error"]
        for index, line in enumerate(textwrap.wrap(message, width=65)):
            cv2.putText(canvas, line, (width + 20, 190 + index * 28),
                        0, 0.48, RED, 1)
        return canvas
    inverse = np.linalg.inv(np.array(result["transform"]))

    def source(points):
        return np.rint(cv2.perspectiveTransform(np.float32([points]), inverse)[0]).astype(np.int32)

    for index, component in enumerate(result["components"], start=1):
        color = GREEN if component["status"] == "present" else RED
        x, y = component["expected"]
        radius = component["radius"]
        if component["key"] == "base_plate":
            points = source([[0, 0], [PLATE_SIZE[0] - 1, 0],
                             [PLATE_SIZE[0] - 1, PLATE_SIZE[1] - 1], [0, PLATE_SIZE[1] - 1]])
            label = tuple(points[0] + (8, 22))
        else:
            angle = np.linspace(0, 2 * np.pi, 64)
            points = source(np.column_stack([x + radius * np.cos(angle), y + radius * np.sin(angle)]))
            label = tuple(source([[x + radius * 0.65, y - radius * 0.65]])[0])
        cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(index), label, 0, 0.65, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(canvas, str(index), label, 0, 0.65, color, 2, cv2.LINE_AA)
        if component["status"] != "present":
            origin = source([[x, y]])[0]
            cv2.drawMarker(canvas, tuple(origin), RED, cv2.MARKER_TILTED_CROSS, 18, 2)
            if component["observed"]:
                observed = source([component["observed"]])[0]
                cv2.arrowedLine(canvas, tuple(origin), tuple(observed), RED, 2)
                ox, oy = component["observed"]
                found_outline = source(np.column_stack([ox + radius * np.cos(angle),
                                                        oy + radius * np.sin(angle)]))
                cv2.polylines(canvas, [found_outline], True, RED, 2, cv2.LINE_AA)
        name = f"{index:02d}. {component['name']}"
        cv2.putText(canvas, name, (width + 20, 175 + (index - 1) * 33),
                    0, 0.48, color, 1, cv2.LINE_AA)
        if component["status"] != "present":
            detail = (f"MISPLACED: found {component['offset_px']:.1f}px from expected position"
                      if component["status"] == "misplaced" else "Missing or misplaced: cannot locate confidently")
            cv2.putText(canvas, detail, (width + 32, 188 + (index - 1) * 33),
                        0, 0.36, RED, 1, cv2.LINE_AA)
    for i, text in enumerate(["Visible evidence only; partly hidden checks have limits.",
                              "For misplaced parts, arrows point to the found position.",
                              "See summary.csv for verdicts and component faults."]):
        cv2.putText(canvas, text, (width + 20, height - 85 + i * 25),
                    0, 0.47, (65, 65, 65), 1)
    return canvas


def save_annotation(path: Path, image: np.ndarray, result: dict) -> None:
    success, encoded = cv2.imencode(".png", annotate(image, result))
    if not success:
        raise OSError(f"Cannot write annotated image: {path}")
    atomic_write(path, encoded.tobytes())


def save_summary(output: Path, results: list[dict], references: list[Path],
                 configuration: dict | None = None) -> None:
    """Save the required CSV table; metadata arguments retain caller compatibility."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["image", "verdict", "inspection_status", "faults", "seconds", "annotation", "error_code", "error"])
    for result in results:
        names = [c["name"] + ": " + c["status"] for c in result["components"] if c["status"] != "present"]
        writer.writerow([result["image"], result["verdict"], result["inspection_status"], "; ".join(names),
                         result["seconds"], result.get("annotation", ""), result.get("error_code", ""), result.get("error", "")])
    atomic_write(output / "summary.csv", stream.getvalue().encode("utf-8"))

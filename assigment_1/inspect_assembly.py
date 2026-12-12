#!/usr/bin/env python3
"""Inspect one assembly image or a folder. See --help and README.md."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2

from assembly.geometry import IMAGE_EXTENSIONS, read_image
from assembly.config import DEFAULT_REFERENCES, ROOT, load_settings
from assembly.inspection import Inspector
from assembly.reporting import save_annotation, save_summary

OUTPUT_DIR = ROOT / "outputs/test"


def natural_order(path: Path) -> tuple:
    return tuple(int(part) if part.isdigit() else part.casefold()
                 for part in re.split(r"(\d+)", str(path)))


def inspect_paths(paths: list[Path], base: Path, output: Path, inspector: Inspector) -> list[dict]:
    """Inspect validated input paths, save annotations/CSV, and return records in memory.

    The validation utility consumes these same records without intermediate JSON
    files or a second implementation of the inspection pipeline.
    """
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for path in paths:
        relative = path.relative_to(base)
        started = perf_counter()
        image = None
        try:
            image = read_image(path)
            result = inspector.inspect(image, str(relative))
        except (ValueError, cv2.error) as error:
            result = {"image": str(relative), "verdict": "NOT OK", "components": [],
                      "inspection_status": "incomplete", "error_code": getattr(error, "code", "inspection_error"),
                      "faults": [], "error": str(error),
                      "seconds": round(perf_counter() - started, 4)}
        result["configuration"] = inspector.settings.to_dict()
        if image is not None:
            result["decoded_bgr_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            annotation = relative.parent / f"{relative.name}.annotated.png"
            save_annotation(output / annotation, image, result)
            result["annotation"] = str(annotation)
        results.append(result)
    save_summary(output, results, inspector.reference_paths, configuration=inspector.settings.to_dict())
    return results


def print_results(results: list[dict], reference_count: int, calibration_seconds: float, output: Path) -> None:
    print(f"Reference calibration: {calibration_seconds:.3f}s ({reference_count} images)")
    print(f"{'Image':48} {'Verdict':8} {'CPU sec':>8}")
    print("-" * 68)
    for result in results:
        print(f"{result['image']:48} {result['verdict']:8} {result['seconds']:8.3f}")
        for component in result["components"]:
            if component["status"] != "present":
                print(f"  {component['name']}: {component['status']}")
        if result.get("error"):
            print(f"  Inspection error: {result['error']}")
    print(f"Reports: {output.resolve()}")
    print("Scope: visible evidence only; see README visibility notes.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="one input image")
    source.add_argument("--folder", type=Path, help="folder of input images")
    parser.add_argument("--references", type=Path,
                        help="folder containing only correct assemblies")
    parser.add_argument("--output", type=Path,
                        help="report directory; relative paths start inside assigment_1")
    parser.add_argument("--env-file", type=Path, help="optional settings file (default: assigment_1/.env)")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.env_file)
        args.references = args.references if args.references is not None else settings.reference_dir
        destination = args.output if args.output is not None else settings.output_dir
        output = destination if destination.is_absolute() else ROOT / destination
        cv2.setNumThreads(settings.opencv_threads)
        if not args.references.is_dir():
            raise ValueError(f"Reference directory does not exist: {args.references}")
        if args.image:
            if not args.image.is_file():
                raise ValueError(f"Image does not exist: {args.image}")
            paths, base = [args.image], args.image.parent
        else:
            if not args.folder.is_dir():
                raise ValueError(f"Input folder does not exist: {args.folder}")
            iterator = args.folder.iterdir()
            paths = sorted((p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                           key=natural_order)
            base = args.folder
            if not paths:
                raise ValueError(f"No supported images in {args.folder}")
            if output.resolve().is_relative_to(base.resolve()):
                raise ValueError("Output must be outside the input folder to avoid re-inspecting annotations")
        if output.resolve().is_relative_to(args.references.resolve()):
            raise ValueError("Output must be outside the reference directory")
        settings = replace(settings, reference_dir=args.references.resolve(), output_dir=output.resolve())
        started = perf_counter()
        inspector = Inspector(args.references, settings=settings)
        calibration_seconds = perf_counter() - started
        results = inspect_paths(paths, base, output, inspector)
        print_results(results, len(inspector.reference_paths), calibration_seconds, output)
        if any(r.get("error") for r in results):
            return 2
        return int(any(r["verdict"] != "OK" for r in results))
    except (ValueError, OSError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

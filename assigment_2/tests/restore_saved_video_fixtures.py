"""Rebuild real short/prefix regression reports without processing the full clip.

Runs the unchanged application on the existing short recording and a verified
lossless first-80-second cut. Expected labels are never read to choose results.
Existing fixtures and final submission outputs are never overwritten.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/videos/screencast-from-2026-12-10-20-26-27.mp4"
SHORT = ROOT / "data/videos/screencast-from-2026-12-10-20-26-27_short.mp4"
ALGORITHMS = ("analyze_traffic.py", "tracking.py", "traffic.py",
              "measurements.py", "settings.py", "video.py")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_prefix(prefix):
    """Compare every decoded prefix frame and timestamp with the original."""
    options = [cv2.CAP_PROP_N_THREADS, 1]
    source = cv2.VideoCapture(str(FULL), cv2.CAP_FFMPEG, options)
    cut = cv2.VideoCapture(str(prefix), cv2.CAP_FFMPEG, options)
    frames = 0
    try:
        if not source.isOpened() or not cut.isOpened():
            raise ValueError("Cannot decode the prefix and its source")
        while True:
            ok, frame = cut.read()
            if not ok:
                break
            original_ok, original = source.read()
            if not original_ok or not np.array_equal(frame, original):
                raise ValueError(f"Prefix differs from source at frame {frames}")
            if abs(source.get(cv2.CAP_PROP_POS_MSEC) - cut.get(cv2.CAP_PROP_POS_MSEC)) > .001:
                raise ValueError(f"Prefix timestamp differs at frame {frames}")
            frames += 1
        expected = round(source.get(cv2.CAP_PROP_FPS) * 80)
        if frames != expected:
            raise ValueError(f"Expected {expected} prefix frames, found {frames}")
        return frames
    finally:
        source.release()
        cut.release()


def restore(destination):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("ffmpeg is required to create the lossless 80-second prefix")
    for path in (FULL, SHORT, ROOT / "intersection.json"):
        if not path.is_file():
            raise ValueError(f"Missing source asset: {path}")
    final = ROOT / "outputs/daylight_submission"
    protected = {name: digest(final / name) for name in ("annotated.mp4", "results.json")}
    code_hashes = {name: digest(ROOT / name) for name in ALGORITHMS}
    destination.mkdir(parents=True, exist_ok=False)
    inputs = destination / "inputs"
    inputs.mkdir()
    prefix = inputs / "daylight_prefix_80s.mp4"
    with (destination / "prefix_creation.log").open("w") as log:
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-n", "-threads", "1",
                        "-i", str(FULL), "-t", "80", "-map", "0:v:0", "-an",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0",
                        "-pix_fmt", "yuv420p", "-threads", "2", str(prefix)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    frames = verify_prefix(prefix)
    print(f"Verified all {frames} prefix frames against the full source", flush=True)
    run_parent = ROOT / "outputs"
    run_parent.mkdir(exist_ok=True)
    runs = Path(tempfile.mkdtemp(prefix="saved_video_regressions_", dir=run_parent))
    reports = {}
    for name, video in (("after_short", SHORT), ("after_prefix", prefix)):
        output = runs / name
        command = [sys.executable, "-B", str(ROOT / "analyze_traffic.py"),
                   "--video", str(video), "--config", str(ROOT / "intersection.json"),
                   "--output", str(output)]
        print(f"Processing {name}; log: {destination / (name + '.log')}", flush=True)
        with (destination / f"{name}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT.parent, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        target = destination / name
        target.mkdir()
        shutil.copyfile(output / "results.json", target / "results.json")
        report = json.loads((target / "results.json").read_text())
        reports[name] = dict(command=command, video_sha256=digest(video),
                             results_sha256=digest(target / "results.json"),
                             configuration=report["configuration"],
                             annotated_run_directory=str(output))
    if protected != {name: digest(final / name) for name in protected}:
        raise ValueError("Final submission outputs changed during fixture generation")
    if code_hashes != {name: digest(ROOT / name) for name in ALGORITHMS}:
        raise ValueError("Application code changed during fixture generation")
    manifest = dict(algorithm_sha256=code_hashes, full_source_sha256=digest(FULL),
                    prefix_verified_frames=frames, final_outputs_sha256=protected,
                    reports=reports,
                    scope="Real short/prefix application runs; unchanged development labels; not independent accuracy ground truth.")
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Restored test reports in {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/fixtures/saved_video",
                        help="new fixture directory; relative paths start inside assigment_2")
    args = parser.parse_args()
    restore(args.output if args.output.is_absolute() else ROOT / args.output)

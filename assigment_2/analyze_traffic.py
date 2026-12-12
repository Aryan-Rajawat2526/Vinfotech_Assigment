#!/usr/bin/env python3
"""Analyse one recorded intersection window using pretrained YOLO11n and ByteTrack."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np

from traffic import ARMS, Analytics, load_config
from video import PictureChanges, Video, VideoEncoder, annotate, frame_events
from tracking import VehicleTracker
from settings import environment_path, read_environment


def suppress_duplicate_boxes(rows):
    """Remove near-identical boxes without deleting vehicles behind larger ones."""
    rows = np.asarray(rows, dtype=np.float32)
    if not len(rows):
        return rows.reshape(0, 6)
    areas = np.prod(np.maximum(rows[:, 2:4] - rows[:, :2], 0), axis=1)
    keep = []
    for i in np.argsort(-areas):
        duplicate = False
        for j in keep:
            lo, hi = np.maximum(rows[i, :2], rows[j, :2]), np.minimum(rows[i, 2:4], rows[j, 2:4])
            intersection = float(np.prod(np.maximum(hi - lo, 0)))
            iou = intersection / max(float(areas[i] + areas[j] - intersection), 1)
            # Containment alone is NOT a duplicate: a car can be visible within
            # a truck's image rectangle. Towing parts need temporal evidence.
            small, large = (i, j) if areas[i] < areas[j] else (j, i)
            small_anchor = ((rows[small,0]+rows[small,2])/2, rows[small,3])
            large_anchor = ((rows[large,0]+rows[large,2])/2, rows[large,3])
            height = rows[large,3]-rows[large,1]
            same_anchor = (rows[i,5] == rows[j,5]
                           and np.linalg.norm(np.subtract(small_anchor,large_anchor)) < .25*height)
            # Cross-class containment is ambiguous. Cab/body reunion requires
            # the tracker's historical vehicle image, not a one-frame guess.
            nested_part = (areas[small] < .6*areas[large]
                           and intersection > .9*areas[small] and same_anchor)
            if iou > .65 or nested_part:
                duplicate = True
                break
        if not duplicate:
            keep.append(int(i))
    return rows[keep]


def input_qualification(config, duration):
    view_end = config["recording"].get("fixed_view_until_seconds")
    duration = min(duration, view_end) if view_end is not None else duration
    boundaries = config["recording"]["verified_cycle_boundaries_seconds"]
    if any(not math.isfinite(t) or t < 0 or t > duration for t in boundaries):
        raise ValueError("Verified cycle boundaries must lie within the recording")
    if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Verified signal cycle boundaries must increase")
    cycles = len(boundaries) - 1 if len(boundaries) >= 2 else None
    return {"duration_10_to_15_minutes": 600 <= duration <= 900,
            "reviewed_fixed_view_duration_seconds": round(duration, 3),
            "daylight_confirmed": config["recording"]["daylight"],
            "verified_full_signal_cycles": cycles,
            "meets_recording_requirements": (600 <= duration <= 900
                and config["recording"]["daylight"] is True and cycles is not None and cycles >= 3),
            "verification_basis": "daylight and cycle boundaries require human review; not inferred by the detector"}


def print_summary(report, output):
    print("\nCompleted traversals by entry arm")
    for arm, count in report["entry_counts"].items():
        print(f"  {arm:6}: {count}")
    print("\nTurning matrix: rows = entry, columns = exit")
    print(f"{'':9}" + "".join(f"{arm:>9}" for arm in ARMS))
    for arm, row in zip(ARMS, report["turning_matrix"]):
        print(f"{arm:9}" + "".join(f"{value:9d}" for value in row))
    measured = report.get('queue_wait_measurements')
    print("\nQueue/wait measurements (independent of tracking)" if measured else "")
    print("\nArm       Max queue*   Average wait   Maximum wait   Wait samples")
    for arm, values in (measured['arms'] if measured else report["arms"]).items():
        average = values["average_wait_seconds"]
        maximum = values["maximum_wait_seconds"]
        average = "unavailable" if average is None else f"{average:.2f}s"
        maximum = "unavailable" if maximum is None else f"{maximum:.2f}s"
        print(f"{arm:9} {values['maximum_queue_length']:10d} {average:>14} {maximum:>14} {values['wait_sample_count']:14d}")
    print("* Visible queues of vehicles subsequently observed entering the junction; incomplete/off-camera queues make these lower bounds.")
    if measured:
        print("UNKNOWN gaps are excluded. Valid waits with unresolved traversal remain in JSON, outside these averages.")
        print("Legacy arms/track measurements remain in JSON for compatibility; queue_wait_measurements is the new measurement report.")
    metadata = report["video"]
    print(f"\nDecoded {metadata['decoded_frames']} frames; {metadata['duration_seconds']:.3f}s; "
          f"nominal {metadata['nominal_fps']:.3f} FPS; analysed at {report['analysis_fps']:g} FPS; "
          f"output at {report['output_fps']:g} FPS.")
    print(f"Completed: {report['counted_vehicles']}; excluded/incomplete tracks: "
          f"{sum(report['excluded_tracks_by_reason'].values())}.")
    print(f"Processing wall time (CPU): {report['processing_seconds']:.3f}s; "
          f"detector inferences: {report['inference_frames']}.")
    print(f"Compressed/repeated sampled pictures skipped: {report.get('near_duplicate_output_frames', 0)}.")
    if not report["recording_qualification"]["meets_recording_requirements"]:
        print("DEVELOPMENT INPUT: daylight, 10–15 minutes and three verified full cycles are required for submission.")
    for issue in report["measurement_limitations"]:
        print(f"  Limitation: {issue}")
    print(f"Outputs: {output.resolve()}")


def validate_recording_source(config, video_path):
    expected = config["recording"].get("source_file")
    if expected and video_path.name != expected:
        raise ValueError(f"Configuration is for '{expected}', not '{video_path.name}'. "
                         "Select this recording's configuration with --config.")


def run(video_path, config_path, output):
    config = load_config(config_path, environment=read_environment(), video_path=video_path)
    if not video_path.is_file():
        raise ValueError(f"Video does not exist: {video_path}")
    validate_recording_source(config, video_path)
    annotation_path, results_path = output / "annotated.mp4", output / "results.json"
    if video_path.resolve() in (annotation_path.resolve(), results_path.resolve()):
        raise ValueError("Output must not overwrite the input video")
    if config_path.resolve() in (annotation_path.resolve(), results_path.resolve()):
        raise ValueError("Output must not overwrite the configuration")
    import torch
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes

    torch.set_num_threads(config["torch_threads"])
    cv2.setNumThreads(1)
    source = Video(video_path)
    writer = None
    lock = None
    started = perf_counter()
    try:
        fps = min(config["analysis_fps"], source.fps)
        output_fps = min(config.get('output_fps', source.fps), source.fps)
        model_path = ROOT / config["model"]
        model = YOLO(str(model_path))
        # Ultralytics' lazy CPU setup resets PyTorch's thread count. Enforce the
        # requested limit after setup, before actual per-frame inference.
        model.add_callback('on_predict_start', lambda predictor: torch.set_num_threads(config['torch_threads'])
                           if torch.get_num_threads() != config['torch_threads'] else None)
        analytics = Analytics(config, source.width, source.height)
        tracker = VehicleTracker(config["tracker"], fps, config["max_track_gap_seconds"], analytics)
        output.mkdir(parents=True, exist_ok=True)
        # The OS releases this directory lock even if the process is interrupted.
        lock = os.open(output, os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another run is using this output directory; select a different --output") from None
        # OpenCV's MPEG-4 encoder requires even frame dimensions.
        output_width = min(source.width, config.get("output_width", source.width))
        height = round(source.height * output_width / source.width) + 105
        size = (output_width + output_width % 2, height + height % 2)
        video_temporary = output / "annotated.partial.mp4"
        writer = cv2.VideoWriter(str(video_temporary), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, size)
        if not writer.isOpened():
            raise OSError(f"Cannot create annotated video: {annotation_path}")
        writer = VideoEncoder(writer)
        inference_frames = held_frames = output_frames = unusable_frames = 0
        reused_detections = 0
        near_duplicate_frames = 0
        picture_changes = PictureChanges(min(2.0, config['max_track_gap_seconds'] * .8))
        detection_frame = None
        last_observations = []
        observed_at = None
        observation_frame_times = []
        stage_seconds = dict(detection=0.0, tracking_analytics=0.0, annotation_encoding=0.0)
        view_end = config["recording"].get("fixed_view_until_seconds")
        print(f"Analytics window: {'full recording' if view_end is None else f'first {view_end:g} seconds'}", flush=True)
        for timestamp, frame, analyse, fresh, render in frame_events(source.decoded_frames(), fps, output_fps):
            usable = view_end is None or timestamp < view_end
            if fresh and usable and not picture_changes.update(frame, timestamp):
                # Transcoding can produce many copies with slightly different
                # pixels. They must not repeatedly reset motion history.
                fresh = False
                near_duplicate_frames += 1
            if fresh and usable:
                tick = perf_counter()
                if detection_frame is not None and np.array_equal(frame, detection_frame):
                    reused_detections += 1
                else:
                    prediction = model.predict(frame, imgsz=config["image_size"], conf=config["confidence"],
                                               iou=config["iou"], classes=config["vehicle_classes"],
                                               agnostic_nms=True, device="cpu", verbose=False)[0]
                    rows = suppress_duplicate_boxes(prediction.boxes.data.cpu().numpy())
                    selected = [analytics.on_road(((row[0] + row[2]) / 2, row[3])) for row in rows]
                    boxes = Boxes(rows[np.asarray(selected, dtype=bool)], frame.shape[:2]).numpy()
                    detection_frame = frame
                    inference_frames += 1
                stage_seconds["detection"] += perf_counter() - tick
            elif usable and analyse:
                # Do not turn a repeated source image into false evidence of a stopped car.
                held_frames += 1
            tick = perf_counter()
            if usable and fresh:
                observations = tracker.update(boxes, frame, timestamp, model.names)
                analytics.update(timestamp, observations)
                observation_frame_times.append(round(timestamp, 3))
                last_observations = observations
            elif usable:
                if analyse:
                    analytics.update(timestamp, [])
                observations = last_observations
            else:
                observations = []
                unusable_frames += int(render)
            if usable and fresh:
                observed_at = timestamp
            stage_seconds["tracking_analytics"] += perf_counter() - tick
            tick = perf_counter()
            if not render:
                continue
            # Always render the current source picture. Holding an entire old
            # annotated frame made playback choppy even when the source moved.
            marked = annotate(frame, timestamp, observations, analytics, fresh, usable,
                              width=output_width, observed_at=observed_at)
            writer.write(marked)
            stage_seconds["annotation_encoding"] += perf_counter() - tick
            output_frames += 1
            if output_frames % max(1, round(output_fps * 10)) == 0:
                action = "Analysed" if usable else "Copied (analytics suspended)"
                print(f"{action} {timestamp:.1f}s; completed traversals: {sum(analytics.entry_counts.values())}", flush=True)
        analytics.finish()
        writer.release()
        writer = None
        metadata = source.metadata()
        if metadata["decoded_frames"] == 0 or not video_temporary.is_file() or video_temporary.stat().st_size == 0:
            raise ValueError("No usable video output was produced")
        report = analytics.results()
        limitations = ["Run the separate manual-label validator for scoped accuracy; this JSON is not ground truth.",
                       "Queue counts require observed junction entry and cannot include vehicles outside the view.",
                       "Bottom-centre box positions and manually configured stop lines approximate vehicle crossings."]
        for arm in ARMS:
            if config["arms"][arm]["stop_line"] is None:
                limitations.append(f"{arm} stop line is not confirmed; {arm} waiting times are unavailable.")
        if unusable_frames:
            limitations.append(f"Fixed camera view ends at {view_end}s; later browser/scale changes are not analysed.")
        report.update({"video": metadata, "analysis_fps": fps, "output_fps": output_fps, "inference_frames": inference_frames,
                       "observation_frame_times": observation_frame_times,
                       "held_output_frames": held_frames, "output_frames": output_frames,
                       "reused_identical_frame_detections": reused_detections,
                       "near_duplicate_output_frames": near_duplicate_frames,
                       "unusable_view_frames": unusable_frames,
                       "usable_fixed_view_seconds": min(metadata["duration_seconds"], view_end) if view_end is not None else metadata["duration_seconds"],
                       "annotated_duration_seconds": round(output_frames / output_fps, 3),
                       "processing_seconds": round(perf_counter() - started, 3),
                       "stage_seconds": {key: round(value, 3) for key, value in stage_seconds.items()},
                       "effective_torch_threads": torch.get_num_threads(),
                       "recovered_id_fragments": tracker.recovered_fragments,
                       "grouped_vehicle_parts": tracker.grouped_parts,
                       "recording_qualification": input_qualification(config, metadata["duration_seconds"]),
                       "measurement_limitations": limitations, "configuration": config,
                       "queue_policy": "Visible stopped vehicles subsequently observed crossing into the junction; exit loss does not erase their queue or known wait",
                       "incomplete_wait_policy": "Already queued at first observation, lost crossings and missing stop lines are not assigned zero waits"})
        temporary = results_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        video_temporary.replace(annotation_path)
        temporary.replace(results_path)
        print_summary(report, output)
        return report
    finally:
        source.close()
        try:
            if writer is not None:
                writer.release()
        finally:
            if lock is not None:
                os.close(lock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        environment = read_environment()
        video = args.video or environment_path(environment, 'TRAFFIC_VIDEO')
        config = args.config or environment_path(environment, 'TRAFFIC_CONFIG', ROOT / 'intersection.json')
        output = args.output or environment_path(environment, 'TRAFFIC_OUTPUT', ROOT / 'outputs/night')
        if video is None:
            parser.error('provide --video or set TRAFFIC_VIDEO in .env')
        run(video, config, output)
        return 0
    except (OSError, ValueError, KeyError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

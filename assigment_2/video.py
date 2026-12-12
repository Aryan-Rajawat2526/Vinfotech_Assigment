"""Sequential, timestamp-based video sampling and OpenCV annotations."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np

from traffic import ARMS

COLORS = {"North": (255, 190, 60), "South": (70, 220, 70),
          "East": (80, 160, 255), "West": (230, 100, 230)}


class VideoEncoder:
    """One ordered encoder worker with at most two outstanding frame buffers."""

    def __init__(self, writer):
        self.writer = writer
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.closed = False

    def write(self, frame):
        if self.closed:
            raise ValueError('Video encoder is closed')
        if len(self.pending) >= 2:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self.writer.write, frame))

    def release(self):
        if self.closed:
            return
        self.closed = True
        try:
            for future in self.pending:
                future.result()
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.writer.release()


class PictureChanges:
    """Ignore codec noise between repeated pictures; bound still-scene refreshes."""

    def __init__(self, max_interval_seconds=2.0):
        self.reference = None
        self.last_time = None
        self.max_interval = max_interval_seconds

    def update(self, frame, timestamp):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumbnail = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        thumbnail = cv2.GaussianBlur(thumbnail, (3, 3), 0)
        # Compare with the last accepted picture so small changes accumulate.
        # Three grey levels reject compression noise; 0.05% requires ~29 pixels.
        changed = (self.reference is None
                   or timestamp - self.last_time + 1e-9 >= self.max_interval
                   or np.mean(cv2.absdiff(thumbnail, self.reference) > 3) >= .0005)
        if changed:
            self.reference, self.last_time = thumbnail, timestamp
        return changed


def sample_frames(frames, fps):
    """Resample timestamped frames using the most recent source frame, without speeding up gaps."""
    for timestamp, frame, analyse, fresh, render in frame_events(frames, fps, fps):
        yield timestamp, frame, fresh


def frame_events(frames, analysis_fps, output_fps):
    """Independent analysis/render clocks sharing one sequential decoder.

    A source frame is fresh relative to the last analysis, not the last render.
    No interpolated pictures or detections are invented between observations.
    """
    if any(not math.isfinite(fps) or fps <= 0 for fps in (analysis_fps, output_fps)):
        raise ValueError("Analysis FPS must be positive")
    iterator = iter(frames)
    try:
        previous_time, previous_frame = next(iterator)
    except StopIteration:
        raise ValueError("Video contains no decodable frames") from None
    if not math.isfinite(previous_time):
        raise ValueError("Video timestamps must be finite")
    origin = previous_time
    previous_time = 0.0
    analysis_tick = render_tick = 0
    source_index = 0
    last_sampled_index = -1
    intervals = deque(maxlen=100)
    for source_time, frame in iterator:
        source_time -= origin
        if not math.isfinite(source_time) or source_time <= previous_time:
            raise ValueError("Video presentation timestamps do not increase; timing cannot be trusted")
        intervals.append(source_time - previous_time)
        while min(analysis_tick / analysis_fps, render_tick / output_fps) < source_time - 1e-9:
            timestamp = min(analysis_tick / analysis_fps, render_tick / output_fps)
            analyse = abs(timestamp-analysis_tick / analysis_fps) < 1e-9
            render = abs(timestamp-render_tick / output_fps) < 1e-9
            yield timestamp, previous_frame, analyse, analyse and source_index != last_sampled_index, render
            if analyse:
                last_sampled_index = source_index
                analysis_tick += 1
            if render:
                render_tick += 1
        previous_time, previous_frame = source_time, frame
        source_index += 1
    end = previous_time + (float(np.median(intervals)) if intervals else 1 / output_fps)
    while min(analysis_tick / analysis_fps, render_tick / output_fps) < end - 1e-9:
        timestamp = min(analysis_tick / analysis_fps, render_tick / output_fps)
        analyse = abs(timestamp-analysis_tick / analysis_fps) < 1e-9
        render = abs(timestamp-render_tick / output_fps) < 1e-9
        yield timestamp, previous_frame, analyse, analyse and source_index != last_sampled_index, render
        if analyse:
            last_sampled_index = source_index
            analysis_tick += 1
        if render:
            render_tick += 1


class Video:
    def __init__(self, path):
        self.path = path
        self.capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if self.width <= 0 or self.height <= 0 or not math.isfinite(self.fps) or self.fps <= 0:
            self.close()
            raise ValueError("Video dimensions or nominal frame rate are invalid")
        self.reported_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frames_read = 0
        self.first_timestamp = None
        self.last_timestamp = None
        self.max_gap = 0.0
        self.large_gaps = 0
        self.intervals = deque(maxlen=100)

    def decoded_frames(self):
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            if frame.shape[:2] != (self.height, self.width):
                raise ValueError("Video resolution changes; this zone configuration cannot be applied")
            timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if self.first_timestamp is None:
                self.first_timestamp = timestamp
            if self.last_timestamp is not None:
                delta = timestamp - self.last_timestamp
                self.intervals.append(delta)
                self.max_gap = max(self.max_gap, delta)
                self.large_gaps += int(delta > .25)
            self.last_timestamp = timestamp
            self.frames_read += 1
            yield timestamp, frame

    def metadata(self):
        duration = 0.0
        if self.last_timestamp is not None:
            interval = float(np.median(self.intervals)) if self.intervals else 1 / self.fps
            duration = self.last_timestamp - self.first_timestamp + interval
        return {"path": str(self.path.resolve()), "width": self.width, "height": self.height,
                "nominal_fps": self.fps, "reported_frames": self.reported_frames,
                "decoded_frames": self.frames_read, "duration_seconds": round(duration, 3),
                "duration_basis": "last decoded timestamp plus median final frame interval",
                "maximum_source_gap_seconds": round(self.max_gap, 3),
                "source_gaps_over_250ms": self.large_gaps}

    def close(self):
        self.capture.release()


def annotate(frame, timestamp, observations, analytics, fresh, usable=True, width=None, observed_at=None):
    scale = min(1., width/frame.shape[1]) if width else 1.
    canvas = (cv2.resize(frame, (round(frame.shape[1]*scale), round(frame.shape[0]*scale)),
                         interpolation=cv2.INTER_LINEAR) if scale != 1 else frame.copy())
    for arm in (ARMS if usable else ()):
        color = COLORS[arm]
        polygon = np.rint(analytics.zones[arm]*scale).astype(np.int32)
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        queue = np.rint(analytics.queues[arm]*scale).astype(np.int32)
        cv2.polylines(canvas, [queue], True, color, 1, cv2.LINE_AA)
        label = tuple(np.mean(polygon, axis=0).astype(int))
        cv2.putText(canvas, arm, label, 0, .75, color, 2, cv2.LINE_AA)
        if analytics.lines[arm] is not None:
            a, b = np.rint(analytics.lines[arm]*scale).astype(int)
            cv2.line(canvas, tuple(a), tuple(b), color, 3, cv2.LINE_AA)
    for observation in observations:
        x1, y1, x2, y2 = (round(float(x)*scale) for x in observation.box)
        track = analytics.tracks.get(observation.track_id)
        color = (80, 240, 80) if track and track.completed_at is not None else (0, 220, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        # Vehicle subtypes are not required and the pretrained model can confuse
        # cars, trucks and buses in this view. Do not display an unverified type.
        text = f"ID {observation.track_id}"
        cv2.putText(canvas, text, (max(0, x1), max(18, y1 - 7)), 0, .55, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(round(v*scale) for v in observation.point), 3, color, -1)
    # A separate strip keeps required counters readable without covering traffic.
    strip = np.full((105, canvas.shape[1], 3), 25, dtype=np.uint8)
    counts = "  ".join(f"{arm}: {analytics.entry_counts[arm]}" for arm in ARMS)
    cv2.putText(strip, f"{timestamp:.1f}s | Total completed FROM each entry arm | {counts}",
                (15, 25), 0, .55, (240, 240, 240), 1, cv2.LINE_AA)
    status = "North: upper-left road | South: lower-right | East: right | West: left"
    if not usable:
        status = "Outside the reviewed fixed-camera view; analytics suspended and counts frozen"
    cv2.putText(strip, status, (15, 53), 0, .5, (210, 210, 210), 1, cv2.LINE_AA)
    evidence = f"Boxes measured at {observed_at:.2f}s" if observed_at is not None else "No vehicle observation yet"
    cv2.putText(strip, f"{evidence} | Thin zones: queues | Thick lines: stop lines",
                (15, 82), 0, .5, (150, 210, 255), 1, cv2.LINE_AA)
    result = np.vstack([canvas, strip])
    return cv2.copyMakeBorder(result, 0, result.shape[0] % 2, 0, result.shape[1] % 2,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))

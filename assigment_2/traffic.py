"""Trajectory-based counts and visible queue/wait measurements. No model training."""

from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import cv2
import numpy as np

from settings import apply_runtime_settings

ARMS = ("North", "South", "East", "West")


def load_config(path: Path, environment=None, video_path: Path | None = None) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    # Geometry is shared. Human-reviewed cycle times belong to one recording;
    # an unfamiliar filename keeps the unverified recording defaults.
    recordings = config.pop("recordings", {})
    if not isinstance(recordings, dict) or any(not isinstance(item, dict) for item in recordings.values()):
        raise ValueError("recordings must map video filenames to recording metadata")
    if video_path is not None and video_path.name in recordings:
        config["recording"] = {**config["recording"], **recordings[video_path.name],
                               "source_file": video_path.name}
    if environment is not None:
        apply_runtime_settings(config, environment)
    if set(config["arms"]) != set(ARMS):
        raise ValueError("Configuration must define North, South, East and West")
    polygons = [config["intersection"]]
    if len(config["intersection"]) < 3:
        raise ValueError("Intersection needs at least three points")
    for arm in ARMS:
        item = config["arms"][arm]
        if len(item["zone"]) < 3 or len(item["queue_zone"]) < 3:
            raise ValueError(f"{arm}: each zone needs at least three points")
        polygons += [item["zone"], item["queue_zone"]]
        line = item["stop_line"]
        gate = item["gate"]
        if np.asarray(gate).shape != (2, 2) or np.linalg.norm(np.diff(gate, axis=0)) < 1e-6:
            raise ValueError(f"{arm}: gate needs two distinct points")
        polygons.append(gate)
        if line is not None:
            if np.asarray(line).shape != (2, 2):
                raise ValueError(f"{arm}: stop_line needs two points, or null if not observable")
            if np.linalg.norm(np.diff(np.asarray(line), axis=0)) < 1e-6:
                raise ValueError(f"{arm}: stop line has zero length")
            polygons.append(line)
    for points in polygons:
        array = np.asarray(points, dtype=float)
        if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
            raise ValueError("Zone coordinates must be finite [x, y] pairs")
        if np.any(array < 0) or np.any(array > 1):
            raise ValueError("Zone coordinates must be normalized to [0, 1]")
        if len(array) > 2 and abs(cv2.contourArea(array.astype(np.float32))) < 1e-6:
            raise ValueError("A zone has zero area")
    for key in ("analysis_fps", "motion_window_seconds", "stop_confirm_seconds", "max_track_gap_seconds",
                "stationary_height_per_second", "exit_confirm_seconds", "minimum_travel_heights"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not 0 < config["confidence"] <= config["tracker"]["track_low_thresh"] <= config["tracker"]["track_high_thresh"] <= 1:
        raise ValueError("Detector confidence must preserve ByteTrack's low-confidence recovery range")
    if not 0 < config["iou"] <= 1 or config["torch_threads"] < 1 or config["image_size"] < 32:
        raise ValueError("Invalid detector IoU, thread count or image size")
    if config.get('output_width', 1280) < 2:
        raise ValueError('output_width must be at least 2')
    if not math.isfinite(config.get('output_fps', 30)) or config.get('output_fps', 30) <= 0:
        raise ValueError('output_fps must be positive')
    tracker = config['tracker']
    if (not 0 < tracker['new_track_thresh'] <= 1 or not 0 < tracker['match_thresh'] <= 1
            or not math.isfinite(tracker['track_buffer_seconds']) or tracker['track_buffer_seconds'] <= 0):
        raise ValueError('Invalid tracker threshold or buffer duration')
    view_end = config["recording"].get("fixed_view_until_seconds")
    if view_end is not None and (not math.isfinite(view_end) or view_end <= 0):
        raise ValueError("fixed_view_until_seconds must be positive, or null for the full fixed view")
    return config


def contains(polygon: np.ndarray, point: tuple) -> bool:
    return cv2.pointPolygonTest(polygon, tuple(map(float, point)), False) >= 0


def inward_crossing(previous, current, line, inside, endpoint_margin=0.0) -> float | None:
    """Return the fraction of a directed segment crossing the finite stop line."""
    a, b = np.asarray(line, dtype=float)
    direction = b - a

    def side(point):
        delta = np.asarray(point) - a
        return float(direction[0] * delta[1] - direction[1] * delta[0])

    orientation = 1 if side(inside) > 0 else -1
    before, after = orientation * side(previous), orientation * side(current)
    if before >= -1e-7 or after < -1e-7:
        return None
    fraction = before / (before - after)
    crossing = np.asarray(previous) + fraction * (np.asarray(current) - previous)
    along = float(np.dot(crossing - a, direction) / np.dot(direction, direction))
    margin = endpoint_margin / np.linalg.norm(direction)
    return float(fraction) if -margin - 1e-6 <= along <= 1 + margin + 1e-6 else None


def inward_distance(point, line, inside):
    """Signed perpendicular distance: positive on the junction side of a gate."""
    a, b = np.asarray(line, float)
    v = b - a
    def cross(p):
        d = np.asarray(p) - a
        return float(v[0] * d[1] - v[1] * d[0])
    return cross(point) * (1 if cross(inside) > 0 else -1) / np.linalg.norm(v)


@dataclass
class Observation:
    track_id: int
    box: tuple[float, float, float, float]
    label: str = "vehicle"

    @property
    def point(self):
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)

    @property
    def height(self):
        return max(self.box[3] - self.box[1], 1.0)


@dataclass
class Track:
    track_id: int
    first_seen: float
    last_seen: float
    point: tuple
    first_point: tuple
    travel_heights: float = 0.0
    origin: str | None = None
    center_seen: bool = False
    history: deque = field(default_factory=deque)
    approach_motion_seen: bool = False
    quiet_since: float | None = None
    first_stop: float | None = None
    left_censored: bool = False
    crossed_at: float | None = None
    wait_seconds: float | None = None
    queue_start: float | None = None
    queue_intervals: list = field(default_factory=list)
    exit_candidate: str | None = None
    exit_since: float = 0.0
    exit_arm: str | None = None
    completed_at: float | None = None
    invalid_reason: str | None = None
    entered_at: float | None = None
    entry_candidate: tuple | None = None
    entry_depth: float = 0.0
    entry_shape: tuple | None = None
    exit_point: tuple | None = None
    recovered_gaps: int = 0
    crossing_uncertain: bool = False
    crossing_interval: tuple | None = None
    crossing_candidate: tuple | None = None
    observations: list = field(default_factory=list)
    crossing_deferred: bool = False
    queue_anchor: tuple | None = None
    queue_box: tuple | None = None
    moving_since: float | None = None

    def close_queue(self, timestamp):
        if self.queue_start is not None:
            if timestamp > self.queue_start:
                # Confirmation backdates a stop to the motion window. Merge an
                # overlap with the previous stop so one ID cannot queue twice.
                if self.queue_intervals and self.queue_start <= self.queue_intervals[-1][1]:
                    self.queue_intervals[-1][1] = max(self.queue_intervals[-1][1], timestamp)
                else:
                    self.queue_intervals.append([self.queue_start, timestamp])
            self.queue_start = None


class Analytics:
    def __init__(self, config: dict, width: int, height: int):
        self.config = config
        self.image_size = (width, height)
        scale = np.array([width, height], dtype=np.float32)
        self.center = np.asarray(config["intersection"], np.float32) * scale
        self.inside = np.mean(self.center, axis=0)
        self.zones, self.queues, self.lines, self.gates, self.approaches = {}, {}, {}, {}, {}
        for arm, item in config["arms"].items():
            self.zones[arm] = np.asarray(item["zone"], np.float32) * scale
            self.queues[arm] = np.asarray(item["queue_zone"], np.float32) * scale
            self.lines[arm] = (None if item["stop_line"] is None else
                               np.asarray(item["stop_line"], np.float32) * scale)
            self.gates[arm] = np.asarray(item["gate"], np.float32) * scale
            forward = self.inside - np.mean(self.queues[arm], axis=0)
            self.approaches[arm] = forward / max(float(np.linalg.norm(forward)), 1e-6)
        self.tracks: dict[int, Track] = {}
        self.entry_counts = dict.fromkeys(ARMS, 0)
        self.turning_counts = {arm: dict.fromkeys(ARMS, 0) for arm in ARMS}
        self.timestamp = -1.0
        # Measurement-only state must never replace fields consumed by tracking.
        from measurements import QueueWaitMeasurements
        self.measurements = QueueWaitMeasurements(self)

    def arm_at(self, point):
        if contains(self.center, point):
            return None
        matches = [arm for arm in ARMS if contains(self.zones[arm], point)]
        return matches[0] if len(matches) == 1 else None

    def on_road(self, point):
        return contains(self.center, point) or self.arm_at(point) is not None

    def merge_duplicate(self, primary, duplicate):
        """Remove a confirmed second box for a towing unit from all statistics."""
        track = self.tracks.get(duplicate)
        if track is None or track.invalid_reason == "duplicate_vehicle_part":
            return
        if track.completed_at is not None:
            self.entry_counts[track.origin] -= 1
            self.turning_counts[track.origin][track.exit_arm] -= 1
        track.completed_at = None
        track.close_queue(track.last_seen)
        track.invalid_reason = "duplicate_vehicle_part"

    def _stop(self, track: Track, observation: Observation, timestamp):
        if track.origin is None:
            return
        # Queue presence and completion of a stop-line wait are independent.
        # A car may stop again beyond the bar, while still on its approach.
        in_junction = (contains(self.center, observation.point)
                       and inward_distance(observation.point, self.gates[track.origin], self.inside)
                       > .25 * observation.height)
        if (in_junction
                or not contains(self.queues[track.origin], observation.point)):
            track.close_queue(timestamp)
            track.quiet_since = None
            track.moving_since = None
            track.queue_anchor = track.queue_box = None
            track.history.clear()
            return
        track.history.append((timestamp, observation.point, observation.height))
        window = self.config["motion_window_seconds"]
        while len(track.history) > 2 and track.history[1][0] <= timestamp - window:
            track.history.popleft()
        elapsed = timestamp - track.history[0][0]
        if elapsed < window * .8:
            return
        smooth = min(3, max(1, len(track.history) // 3))
        start = np.median([row[1] for row in list(track.history)[:smooth]], axis=0)
        end = np.median([row[1] for row in list(track.history)[-smooth:]], axis=0)
        distance = float(np.linalg.norm(end - start))
        height = float(np.median([row[2] for row in track.history]))
        edge_band = .2 * height
        old = track.queue_box
        reference_clipped = (old is not None and
            (old[0] <= edge_band or old[2] >= self.image_size[0] - edge_band
             or old[1] <= edge_band or old[3] >= self.image_size[1] - edge_band))
        stationary = distance / (elapsed * height) <= self.config["stationary_height_per_second"]
        advance = 0.
        if track.queue_anchor is not None:
            gate = self.gates[track.origin]
            across_gate = (inward_distance(end, gate, self.inside)
                           - inward_distance(track.queue_anchor, gate, self.inside))
            along_road = float(np.dot(end - track.queue_anchor, self.approaches[track.origin]))
            advance = min(across_gate, along_road)
        # A brief low-motion sample must not erase already corroborated forward
        # movement. Requiring both directions rejects box-only lateral/depth jitter.
        if track.queue_start is not None and track.moving_since is not None and advance >= .25 * height:
            stationary = False
        if not stationary:
            track.quiet_since = None
            if track.queue_start is not None and track.queue_anchor is not None:
                old = track.queue_box
                ratios = [(observation.box[2] - observation.box[0]) / max(old[2] - old[0], 1),
                          observation.height / max(old[3] - old[1], 1)]
                # A clipped extent grows as the vehicle enters the image; it
                # cannot serve as a full-size shape reference for that axis.
                if reference_clipped:
                    # Revealing a diagonal vehicle changes both extents. In
                    # this case rely on sustained, corroborated position change.
                    ratios = [1., 1.]
                # The tracker already treats a 20% box contraction as partial
                # evidence. Such a box, or an observation after a gap, cannot
                # by itself prove departure of a previously stopped vehicle.
                reliable = (min(ratios) >= .8 and max(ratios) <= 1 / .8
                            and timestamp - track.last_seen <= window + 1e-9)
                if not reliable:
                    track.moving_since = None
                    return
                if track.moving_since is None:
                    track.moving_since = timestamp
                # Reuse the arrival jitter band, rather than raising the speed
                # threshold: departure needs sustained net inbound progress.
                if (timestamp - track.moving_since + 1e-9 >= window
                        and advance >= .25 * height):
                    track.close_queue(track.moving_since)
                    track.moving_since = None
            return
        if track.queue_start is not None and track.moving_since is not None and reference_clipped:
            # At an image edge a quiet centroid window may only reflect changing
            # visibility. Require the normal stop confirmation before discarding
            # its pending movement bracket.
            if track.quiet_since is None:
                track.quiet_since = timestamp
            if timestamp - track.quiet_since < self.config["stop_confirm_seconds"]:
                return
        track.moving_since = None
        track.queue_anchor = tuple(end)
        track.queue_box = observation.box
        if track.quiet_since is None:
            track.quiet_since = track.history[0][0]
        if timestamp - track.quiet_since >= self.config["stop_confirm_seconds"]:
            if track.first_stop is None and track.crossed_at is None:
                track.first_stop = track.quiet_since
                track.left_censored = not track.approach_motion_seen
            if track.queue_start is None:
                track.queue_start = track.quiet_since

    def update(self, timestamp: float, observations: list[Observation]):
        if not math.isfinite(timestamp) or timestamp <= self.timestamp:
            raise ValueError("Observation timestamps must increase")
        self.timestamp = timestamp
        seen = set()
        for observation in observations:
            if observation.track_id in seen:
                raise ValueError("Duplicate track ID within a frame")
            seen.add(observation.track_id)
            point = observation.point
            if not self.on_road(point):
                continue
            track = self.tracks.get(observation.track_id)
            if track is None:
                track = Track(observation.track_id, timestamp, timestamp, point, first_point=point)
                self.tracks[observation.track_id] = track
            track.observations.append([round(timestamp, 3),
                                       [round(float(v), 2) for v in observation.box], observation.label])
            if track.completed_at is not None or track.invalid_reason:
                track.last_seen, track.point = timestamp, point
                continue
            gap = timestamp - track.last_seen
            if gap > self.config["max_track_gap_seconds"] + 1e-9:
                track.close_queue(track.last_seen)
                track.invalid_reason = "tracking_gap"
                track.last_seen, track.point = timestamp, point
                continue
            if gap > .5:
                track.recovered_gaps += 1
            arm = self.arm_at(point)
            track.travel_heights = max(track.travel_heights,
                                       math.dist(track.first_point, point) / observation.height)
            if track.origin is None and not track.center_seen and arm is not None:
                track.origin = arm
            if track.origin is not None and track.first_stop is None:
                gate = self.gates[track.origin]
                approach = (inward_distance(point, gate, self.inside) -
                            inward_distance(track.first_point, gate, self.inside))
                # Arrival needs net inbound movement, not box jitter in a queue.
                if approach >= .25 * observation.height:
                    track.approach_motion_seen = True
            self._stop(track, observation, timestamp)
            # A directed gate crossing establishes entry, not the first polygon
            # touched by a late detection near another arm.
            if track.entered_at is None:
                candidate = track.entry_candidate
                if (candidate and inward_distance(point, self.gates[candidate[0]], self.inside)
                        < -.25 * max(candidate[2][1], observation.height)):
                    track.entry_candidate = None
                    track.exit_candidate = None
                if track.entry_candidate is None:
                    for entry in ARMS:
                        fraction = inward_crossing(track.point, point, self.gates[entry], self.inside)
                        if fraction is not None:
                            track.entry_candidate = (entry, track.last_seen + fraction * gap,
                                (observation.box[2] - observation.box[0], observation.height))
                            break
                candidate = track.entry_candidate
                if candidate:
                    entry, crossed, shape = candidate
                    # A partial/contracted box must not shrink the uncertainty
                    # band and turn unchanged road contact into apparent entry.
                    height = max(shape[1], observation.height)
                    depth = inward_distance(point, self.gates[entry], self.inside) / height
                    # Reuse the exit contact-uncertainty band, not a fixed time
                    # delay. A shallow corner path may instead be corroborated
                    # by a clear outward crossing of a different finite gate.
                    # Keep a shallow outward crossing while waiting for its
                    # confirmation too; a long turning box can cross the exit
                    # before its entry reaches the uncertainty margin.
                    for arm, gate in self.gates.items():
                        if inward_crossing(point, track.point, gate, self.inside) is not None:
                            track.exit_candidate, track.exit_since = arm, timestamp
                            track.exit_point = point
                    exit_arm = track.exit_candidate
                    corner_exit = (exit_arm is not None and exit_arm != entry
                                   and inward_distance(point, self.gates[exit_arm], self.inside) < -.25 * height)
                    if depth >= .25 or corner_exit:
                        if track.origin != entry:
                            track.origin = entry
                            track.first_stop = track.queue_start = None
                            track.queue_intervals.clear()
                            track.wait_seconds = track.crossed_at = None
                            track.crossing_candidate = None
                            track.left_censored = False
                            track.queue_anchor = track.queue_box = track.moving_since = None
                        track.entered_at, track.entry_shape = crossed, shape
                        track.entry_candidate = None
            line = self.lines.get(track.origin)
            if line is not None and track.crossed_at is None:
                # A finite painted bar and a box's bottom-centre need not have
                # identical lane coverage. Permit only the existing 0.2-height
                # contact uncertainty band, on the same inbound queue approach.
                on_approach = (self.arm_at(track.point) == track.origin
                               and contains(self.queues[track.origin], track.point))
                margin = .2 * observation.height if on_approach else 0.0
                fraction = inward_crossing(track.point, point, line, self.inside, margin)
                if fraction is not None:
                    track.crossing_candidate = (track.last_seen + fraction * gap, track.last_seen, timestamp)
                depth = inward_distance(point, line, self.inside) / observation.height
                if depth < 0:
                    track.crossing_candidate = None
                candidate = track.crossing_candidate
                # Track occlusion tolerance must not extend a stale, jittered
                # stop-line candidate while the vehicle remains queued.
                if (candidate and timestamp - candidate[0] > self.config['stop_confirm_seconds']
                        and depth >= .2):
                    # A vehicle can stop astride the measurement line. An old
                    # jitter crossing is not its departure time. Report the new
                    # observed departure bracket instead of losing the wait or
                    # accepting a many-seconds-old crossing as precise evidence.
                    track.crossing_candidate = candidate = (timestamp, track.last_seen, timestamp)
                    track.crossing_deferred = True
                # Confirm 0.2 heights inside the line, retaining the original
                # interpolated crossing time. An old jitter event is not evidence
                # of a crossing that actually occurs much later.
                if candidate and depth >= .2 and timestamp - candidate[0] <= self.config['stop_confirm_seconds']:
                    track.crossed_at = candidate[0]
                    track.crossing_interval = candidate[1:]
                    track.close_queue(track.crossed_at)
                    if track.first_stop is None:
                        track.wait_seconds = 0.0 if track.approach_motion_seen else None
                    elif not track.left_censored:
                        track.crossing_uncertain = candidate[2] - candidate[1] > 1.0 + 1e-9
                        if not track.crossing_uncertain:
                            track.wait_seconds = max(0.0, track.crossed_at - track.first_stop)
            if contains(self.center, point):
                track.center_seen = True
            if track.entered_at is not None:
                track.entry_depth = max(track.entry_depth,
                    inward_distance(point, self.gates[track.origin], self.inside) / observation.height)
                for exit_arm in ARMS:
                    fraction = inward_crossing(point, track.point, self.gates[exit_arm], self.inside)
                    if fraction is not None:
                        track.exit_candidate, track.exit_since = exit_arm, timestamp
                        track.exit_point = point
                exit_arm = track.exit_candidate
                if exit_arm is not None:
                    depth = inward_distance(point, self.gates[exit_arm], self.inside) / observation.height
                    credible_return = True
                    if exit_arm == track.origin and track.entry_shape is not None:
                        width,height = track.entry_shape
                        area_ratio = (observation.box[2]-observation.box[0])*observation.height / max(width*height,1)
                        credible_return = (.5 <= observation.height/height <= 2 and .4 <= area_ratio <= 2.5)
                    if depth > 0:
                        track.exit_candidate = None
                    elif (depth < -.25 and (depth <= -.75 or timestamp - track.exit_since + 1e-9 >= self.config["exit_confirm_seconds"])
                          and (exit_arm != track.origin or track.entry_depth >= .75 and credible_return)):
                        track.exit_arm, track.completed_at = exit_arm, timestamp
                        track.close_queue(timestamp)
                        self.entry_counts[track.origin] += 1
                        self.turning_counts[track.origin][exit_arm] += 1
            track.last_seen, track.point = timestamp, point
        for track in self.tracks.values():
            if track.completed_at is None and timestamp - track.last_seen > self.config["max_track_gap_seconds"] + 1e-9:
                track.close_queue(track.last_seen)
                # Expiration does not label every parked or off-camera object a
                # tracking failure. A reappearing ID after this limit is rejected.
        self.measurements.update(timestamp, observations)

    def finish(self):
        for track in self.tracks.values():
            track.close_queue(track.last_seen)
        self.measurements.finish()

    @staticmethod
    def maximum_queue(tracks):
        events = []
        for track in tracks:
            for start, end in track.queue_intervals:
                events += [(start, 1), (end, -1)]
        current = maximum = 0
        for _, change in sorted(events):
            current += change
            maximum = max(maximum, current)
        return maximum

    def results(self):
        arms = {}
        records = []
        for arm in ARMS:
            eligible = [t for t in self.tracks.values() if t.origin == arm
                        and t.entered_at is not None
                        and (t.completed_at is not None or t.entry_depth >= .5)
                        and t.invalid_reason != "duplicate_vehicle_part"]
            uncertain = [t for t in self.tracks.values() if t.origin == arm and t not in eligible
                         and t.first_stop is not None and t.invalid_reason != "duplicate_vehicle_part"]
            queued = [t for t in eligible if t.first_stop is not None]
            sample = [t.wait_seconds for t in queued if t.wait_seconds is not None
                      and not t.crossing_uncertain and not t.left_censored]
            arms[arm] = {
                "maximum_queue_length": self.maximum_queue(eligible),
                "queue_is_lower_bound": bool(uncertain) or not self.config["arms"][arm]["queue_view_complete"],
                "unresolved_queued_tracks": len(uncertain),
                "average_wait_seconds": round(sum(sample) / len(sample), 3) if sample else None,
                "maximum_wait_seconds": round(max(sample), 3) if sample else None,
                "average_wait_scope": "queued_vehicles_with_observed_junction_entry_and_full_waits",
                "wait_sample_count": len(sample),
                "incomplete_wait_count": len(queued) - len(sample),
                "stop_line_observable": self.lines[arm] is not None,
            }
        reasons = Counter()
        for track in self.tracks.values():
            complete = track.completed_at is not None
            reason = None if complete else (track.invalid_reason or
                     ("entry_not_observed" if track.origin is None else
                      "exit_not_observed" if track.center_seen else "no_observed_traversal"))
            if reason:
                reasons[reason] += 1
            wait_reason = None
            if track.wait_seconds is None and (complete or track.first_stop is not None):
                wait_reason = ("stop_line_not_observable" if self.lines.get(track.origin) is None else
                               "crossing_during_source_gap" if track.crossing_uncertain else
                               "already_queued_when_first_observed" if track.left_censored else
                               "arrival_or_stop_history_not_observed" if track.first_stop is None and track.crossed_at is not None else
                               "stop_line_crossing_not_observed")
            records.append({
                "track_id": track.track_id, "entry_arm": track.origin, "exit_arm": track.exit_arm,
                "intersection_observed": track.center_seen, "completed_at_seconds": track.completed_at,
                "entered_at_seconds": track.entered_at, "recovered_gaps": track.recovered_gaps,
                "crossing_interval_seconds": track.crossing_interval,
                "crossing_interpolated_over_gap": track.crossing_uncertain,
                "stop_line_crossing_basis": ("departure_from_boundary_band" if track.crossing_deferred
                                              else "interpolated_line_crossing" if track.crossed_at is not None else None),
                "counted": complete, "first_seen_seconds": round(track.first_seen, 3),
                "last_seen_seconds": round(track.last_seen, 3), "exclusion_reason": reason,
                "first_stop_seconds": track.first_stop, "stop_line_crossing_seconds": track.crossed_at,
                "wait_seconds": None if track.wait_seconds is None else round(track.wait_seconds, 3),
                "incomplete_wait_reason": wait_reason,
                "queue_intervals_seconds": [[round(a, 3), round(b, 3)] for a, b in track.queue_intervals],
                "observations": track.observations,
            })
        return {"arm_order": list(ARMS), "entry_counts": dict(self.entry_counts),
                "turning_matrix": [[self.turning_counts[a][b] for b in ARMS] for a in ARMS],
                "arms": arms, "counted_vehicles": sum(self.entry_counts.values()),
                "excluded_tracks_by_reason": dict(reasons), "tracks": records,
                "queue_wait_measurements": self.measurements.results()}

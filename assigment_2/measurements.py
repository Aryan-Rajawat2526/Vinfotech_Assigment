"""Queue measurements only. Never write to tracker/journey state.

Intervals describe supported, near-stationary presence, not identity lifetime.
Positions between consecutive observations are bounded interpolations; gaps
longer than the motion window are explicitly unknown.
"""

from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QueueMeasurement:
    arm: str
    state: str = "APPROACHING"
    samples: deque = field(default_factory=deque)
    last_seen: float | None = None
    last_box: tuple | None = None
    first_point: tuple | None = None
    arrival_seen: bool = False
    member: bool = False
    start: float | None = None
    intervals: list = field(default_factory=list)
    unknown_intervals: list = field(default_factory=list)
    unknown_since: float | None = None
    anchor: tuple | None = None
    moving_since: float | None = None
    reasons: set = field(default_factory=set)
    before_window: float | None = None
    stop_at: float | None = None
    stop_interval: tuple | None = None
    left_censored: bool = False
    crossing_candidate: tuple | None = None
    crossed_at: float | None = None
    crossing_interval: tuple | None = None
    crossing_basis: str | None = None
    wait_reasons: set = field(default_factory=set)
    stop_box: tuple | None = None

    def close(self, timestamp):
        if self.start is not None and timestamp > self.start:
            if self.intervals and self.start <= self.intervals[-1][1]:
                self.intervals[-1][1] = max(timestamp, self.intervals[-1][1])
            else:
                self.intervals.append([self.start, timestamp])
        self.start = None


class QueueWaitMeasurements:
    def __init__(self, analytics):
        self.analytics = analytics
        self.tracks = {}
        self.window = analytics.config["motion_window_seconds"]

    def _unknown(self, m, reason):
        m.close(m.last_seen)
        if m.unknown_since is None:
            m.unknown_since = m.last_seen
        m.state = "UNKNOWN"
        m.samples.clear()
        m.before_window = None
        m.moving_since = None
        m.reasons.add(reason)
        if m.stop_at is None and reason == 'observation_gap':
            # A stop may have begun while invisible. A later observation of
            # approach motion can establish a new, observed arrival again.
            m.arrival_seen = False
            m.first_point = None

    def update(self, timestamp, observations):
        seen = set()
        for observation in observations:
            journey = self.analytics.tracks.get(observation.track_id)
            if journey is None or journey.origin is None:
                continue
            seen.add(observation.track_id)
            m = self.tracks.get(observation.track_id)
            if m is None or m.arm != journey.origin:
                m = QueueMeasurement(journey.origin)
                self.tracks[observation.track_id] = m
            if journey.invalid_reason:
                if m.last_seen is not None:
                    m.close(m.last_seen)
                m.state = "DEPARTED"
                m.reasons.add(journey.invalid_reason)
                continue
            if journey.completed_at is not None and timestamp > journey.completed_at + 1e-9:
                # Post-completion detections cannot retroactively invalidate
                # an already measured approach (perspective changes on exit).
                m.state = 'DEPARTED'
                m.member = False
                continue
            self._observe(m, observation, timestamp, journey)
        for key, m in self.tracks.items():
            if (key not in seen and m.last_seen is not None
                    and timestamp - m.last_seen > self.window + 1e-9
                    and m.state != "DEPARTED"):
                self._unknown(m, "observation_gap")

    def _observe(self, m, observation, timestamp, journey):
        a = self.analytics
        point = np.asarray(observation.point, float)
        height = observation.height
        gap = None if m.last_seen is None else timestamp - m.last_seen
        if gap is not None and gap > self.window + 1e-9:
            self._unknown(m, "observation_gap")
            if m.stop_at is not None and m.crossed_at is None:
                from traffic import contains, inward_distance
                line = a.lines[m.arm]
                old = m.last_box
                previous = ((old[0]+old[2])/2,old[3])
                bracketed = (line is not None and contains(a.queues[m.arm],point)
                    and inward_distance(previous,line,a.inside) < 0
                    and inward_distance(point,line,a.inside) < 0)
                if not bracketed:
                    m.wait_reasons.add('waiting_gap_not_bracketed_on_approach')
                # Elapsed first-stop to crossing is not accumulated stopped
                # time. A recovered upstream identity preserves those endpoints;
                # its unobserved queue presence still remains UNKNOWN.
        if m.unknown_since is not None:
            m.unknown_intervals.append([m.unknown_since, timestamp])
            m.unknown_since = None
        if m.stop_box is not None and m.crossed_at is None and journey.entered_at is None:
            # Consecutive boxes can change gradually while a tiny proposal
            # becomes a different full vehicle. Check the original stop's
            # geometry too; flag uncertainty, never remap or merge identities.
            old = m.stop_box
            ratios = ((observation.box[2]-observation.box[0])/max(old[2]-old[0],1),
                      height/max(old[3]-old[1],1))
            if min(ratios) < .35 or max(ratios) > 3:
                m.reasons.add('identity_extent_discontinuity')
        # A changed partial extent cannot establish either a stop or motion.
        if m.last_box is not None:
            old = m.last_box
            ratios = ((observation.box[2] - observation.box[0]) / max(old[2] - old[0], 1),
                      height / max(old[3] - old[1], 1))
            if min(ratios) < .8 or max(ratios) > 1 / .8:
                if (journey.entered_at is None
                        and (min(ratios) < .35 or max(ratios) > 3)):
                    m.reasons.add("identity_extent_discontinuity")
                self._unknown(m, "box_extent_change")
                m.last_seen, m.last_box = timestamp, observation.box
                return
        if m.first_point is None:
            m.first_point = tuple(point)
        if not m.arrival_seen:
            advance = float(np.dot(point - m.first_point, a.approaches[m.arm]))
            m.arrival_seen = advance >= .25 * height
        self._crossing(m, point, height, timestamp)
        distance = cv2.pointPolygonTest(a.queues[m.arm], tuple(point), True)
        # Only an established member receives the existing contact-uncertainty
        # margin. A nearby parked/new object cannot bootstrap itself with it.
        in_zone = distance >= 0 or m.member and distance >= -.2 * height
        from traffic import contains, inward_distance
        in_junction = (contains(a.center, point)
                       and inward_distance(point, a.gates[m.arm], a.inside) > .25 * height)
        if not in_zone or in_junction or journey.completed_at is not None:
            if m.member and m.stop_at is not None and m.crossed_at is None:
                m.wait_reasons.add('left_queue_without_observed_crossing')
            m.close(timestamp)
            m.state = ("DEPARTED" if m.member or m.state == "DEPARTED"
                       or journey.entered_at is not None else "APPROACHING")
            m.member = False
            m.samples.clear()
            m.anchor = m.moving_since = None
        else:
            m.member = True
            m.samples.append((timestamp, tuple(point), height))
            while len(m.samples) > 3 and m.samples[1][0] <= timestamp - self.window:
                m.before_window = m.samples.popleft()[0]
            elapsed = timestamp - m.samples[0][0]
            if len(m.samples) >= 3 and elapsed >= self.window - 1e-9:
                smooth = min(3, max(1, len(m.samples) // 3))
                rows = list(m.samples)
                first = np.median([r[1] for r in rows[:smooth]], axis=0)
                last = np.median([r[1] for r in rows[-smooth:]], axis=0)
                scale = float(np.median([r[2] for r in rows]))
                # Sparse samples must not dilute motion simply because the
                # minimum three observations span more than one window.
                speed = float(np.linalg.norm(last - first)) / (min(elapsed,self.window) * scale)
                stationary = speed <= a.config["stationary_height_per_second"]
                if stationary:
                    m.moving_since = None
                    m.anchor = tuple(last)
                    if m.start is None:
                        # Start is supported by the whole smoothed quiet window,
                        # not noisy derivatives between consecutive boxes.
                        onset = rows[0][0]
                        support = [r for r in rows if r[0] >= onset]
                        if timestamp-onset >= self.window-1e-9 and len(support) >= 3:
                            m.start = onset
                            if m.stop_at is None and m.crossed_at is None:
                                index = next(i for i,r in enumerate(rows) if r[0] == onset)
                                before = rows[index-1][0] if index else m.before_window
                                m.stop_at = onset
                                m.stop_box = observation.box
                                m.stop_interval = (onset if before is None else before, timestamp)
                                m.left_censored = not m.arrival_seen
                    m.state = "STOPPED" if m.start is not None else "STOP_CANDIDATE"
                else:
                    if m.moving_since is None:
                        m.moving_since = m.samples[0][0]
                    advance = (0 if m.anchor is None else
                               float(np.dot(last - m.anchor, a.approaches[m.arm])))
                    if m.start is None or (timestamp - m.moving_since >= self.window
                                           and advance >= .25 * scale):
                        m.close(m.moving_since)
                        m.state = "CREEPING" if m.anchor is not None else "MOVING"
            elif m.start is None:
                m.state = "STOP_CANDIDATE"
        m.last_seen, m.last_box = timestamp, observation.box

    def _crossing(self, m, point, height, timestamp):
        """Independent stop-line event; never changes Track.crossed_at."""
        if m.crossed_at is not None or m.last_box is None:
            return
        a = self.analytics
        line = a.lines[m.arm]
        if line is None:
            return
        from traffic import contains, inward_crossing, inward_distance
        old = m.last_box
        previous = ((old[0]+old[2])/2, old[3])
        same_approach = (a.arm_at(previous) == m.arm and contains(a.queues[m.arm], previous))
        fraction = inward_crossing(previous, point, line, a.inside,
                                   .2*height if same_approach else 0.)
        if fraction is not None:
            basis = ("interpolated_line_crossing" if inward_crossing(previous,point,line,a.inside) is not None
                     else "bounded_endpoint_crossing")
            m.crossing_candidate = (m.last_seen+fraction*(timestamp-m.last_seen), m.last_seen, timestamp, basis)
        depth = inward_distance(point,line,a.inside)/height
        if depth < 0:
            m.crossing_candidate = None
        candidate = m.crossing_candidate
        if candidate is None or depth < .2:
            return
        crossing, before, after, basis = candidate
        if timestamp-crossing > a.config['stop_confirm_seconds']:
            # A delayed departure is not precise evidence for an old contact.
            after, crossing, basis = timestamp, timestamp, "uncertain_boundary_band_departure"
        m.crossed_at = crossing
        m.crossing_interval = (before,after)
        m.crossing_basis = basis
        if after-before > self.window+1e-9:
            m.wait_reasons.add('crossing_observation_gap')

    def _wait(self, m):
        """A measured duration and its traversal eligibility are separate facts."""
        reasons = set(m.wait_reasons)
        if m.stop_at is None:
            reasons.add('stop_not_observed')
        elif m.left_censored:
            reasons.add('already_queued_when_first_observed')
        if self.analytics.lines[m.arm] is None:
            reasons.add('stop_line_not_observable')
        elif m.crossed_at is None:
            reasons.add('crossing_not_observed')
        if 'identity_extent_discontinuity' in m.reasons:
            reasons.add('identity_extent_discontinuity')
        value = None
        bounds = None
        if m.stop_at is not None and m.crossed_at is not None:
            value = max(0.,m.crossed_at-m.stop_at)
            bounds = [max(0.,m.crossing_interval[0]-m.stop_interval[1]),
                      max(0.,m.crossing_interval[1]-m.stop_interval[0])]
        if reasons:
            status = ('left_censored' if m.left_censored else 'incomplete' if value is None else 'uncertain')
        else:
            status = 'valid'
        return dict(status=status, first_stop_seconds=m.stop_at,
                    stop_start_interval_seconds=m.stop_interval,
                    stop_line_crossing_seconds=m.crossed_at,
                    crossing_interval_seconds=m.crossing_interval,
                    crossing_basis=m.crossing_basis,
                    estimated_wait_seconds=None if value is None else round(value,3),
                    wait_interval_seconds=bounds,
                    wait_seconds=round(value,3) if status=='valid' else None,
                    exclusion_reasons=sorted(reasons))

    def finish(self):
        for m in self.tracks.values():
            if m.last_seen is not None:
                m.close(m.last_seen)
            if m.unknown_since is not None:
                m.unknown_intervals.append([m.unknown_since, self.analytics.timestamp])
                m.unknown_since = None

    def results(self):
        from traffic import ARMS, Analytics
        rows, arms = [], {}
        for key, m in self.tracks.items():
            journey = self.analytics.tracks[key]
            eligible = (journey.entered_at is not None
                        and (journey.completed_at is not None or journey.entry_depth >= .5)
                        and not journey.invalid_reason)
            intervals = list(m.intervals)
            if m.start is not None and m.last_seen > m.start:
                intervals.append([m.start, m.last_seen])
            rows.append(dict(track_id=key, arm=m.arm, state=m.state,
                eligibility=("unresolved_history" if 'identity_extent_discontinuity' in m.reasons else
                             "confirmed_through" if eligible else "excluded" if journey.invalid_reason else "unresolved"),
                queue_member=m.member, currently_stopped=m.state == "STOPPED",
                queue_intervals_seconds=intervals,
                unknown_intervals_seconds=list(m.unknown_intervals),
                uncertainty_reasons=sorted(m.reasons), wait=self._wait(m)))
        for arm in ARMS:
            selected = [r for r in rows if r["arm"] == arm and r['eligibility'] != 'excluded']
            eligible = [r for r in selected if r["eligibility"] == "confirmed_through"]
            # Use the existing, correct endpoint ordering/overlap algorithm.
            from types import SimpleNamespace
            def maximum(items):
                return Analytics.maximum_queue([SimpleNamespace(queue_intervals=r["queue_intervals_seconds"]) for r in items])
            arms[arm] = dict(maximum_queue_length=maximum(eligible),
                unresolved_queued_tracks=sum(bool(r["queue_intervals_seconds"]) for r in selected if r not in eligible),
                visible_candidate_maximum=maximum(selected),
                queue_is_lower_bound=True)
            sample=[r['wait']['wait_seconds']for r in eligible if r['wait']['status']=='valid']
            arms[arm].update(average_wait_seconds=round(sum(sample)/len(sample),3)if sample else None,
                maximum_wait_seconds=round(max(sample),3)if sample else None,
                wait_sample_count=len(sample),
                valid_waits_pending_eligibility=sum(r['wait']['status']=='valid'for r in selected if r not in eligible),
                wait_status_counts=dict(Counter(r['wait']['status']for r in selected if r['wait']['first_stop_seconds']is not None)),
                wait_exclusion_reasons=dict(Counter(reason for r in selected for reason in r['wait']['exclusion_reasons']
                                                   if r['wait']['first_stop_seconds']is not None)))
        return dict(version=1, arms=arms, tracks=rows,
            queue_rule="Near-stationary over one motion window with at least three observations; membership alone is not stopped presence.",
            gap_policy="Intervals interpolate observations no more than one motion window apart; longer gaps are UNKNOWN, not queued evidence. Elapsed waits can retain observed endpoints when the same canonical ID returns upstream; crossings across gaps remain uncertain.")

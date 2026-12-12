"""ByteTrack proposals with video-time prediction and motion/colour association."""

from collections import Counter, deque
from types import SimpleNamespace

import cv2
import lap
import numpy as np

from traffic import Observation, inward_distance


def appearance(frame, box):
    x1, y1, x2, y2 = map(int, box)
    dx, dy = (x2 - x1) // 5, (y2 - y1) // 5
    crop = frame[max(0, y1 + dy):max(0, y2 - dy), max(0, x1 + dx):max(0, x2 - dx)]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 8], [0, 180, 0, 256, 0, 256]).reshape(-1, 1)
    return cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)


class VehicleTracker:
    def __init__(self, options, fps, max_gap, analytics=None):
        from ultralytics.trackers.byte_tracker import BYTETracker
        options = dict(options)
        self.buffer_seconds = options.pop("track_buffer_seconds")
        options["track_buffer"] = max(1, round(self.buffer_seconds * fps))
        self.tracker = BYTETracker(SimpleNamespace(**options))
        self.native_last_seen = {}
        self.max_gap = max_gap
        self.analytics = analytics
        self.aliases, self.identities = {}, {}
        self.last_time = None
        self.frame_interval = 1 / fps
        self.next_id = 1
        self.recovered_fragments = 0
        self.groups, self.connections = {}, {}
        self.split_candidates = {}
        self.grouped_parts = 0

    def _root(self, key):
        while key in self.groups:
            key = self.groups[key]
        return key

    def _overlaps_waiting_owner(self, box, owners, timestamp):
        """Spatial conflict can reject a weak link; it cannot prove recovery."""
        if self.analytics is None:
            return False
        current = np.asarray(box)
        for owner in set(owners):
            waiting = self.analytics.tracks.get(self._root(owner))
            if not (waiting and timestamp - self.identities[owner]['time'] <= self.buffer_seconds
                    and waiting.first_stop is not None and waiting.entered_at is None
                    and not waiting.invalid_reason):
                continue
            old = np.asarray(self.identities[owner]['box'])
            overlap = np.maximum(np.minimum(old[2:], current[2:]) -
                                 np.maximum(old[:2], current[:2]), 0).prod()
            smaller = min(np.prod(old[2:] - old[:2]), np.prod(current[2:] - current[:2]))
            if overlap > .8 * max(smaller, 1):
                return True
        return False

    def _has_approach(self, key):
        track = self.analytics.tracks.get(self._root(key)) if self.analytics else None
        return bool(track and not track.invalid_reason and
                    track.origin is not None)

    def _without_merged_boxes(self, boxes, timestamp):
        """Do not learn identity from a new box spanning two known vehicles.

        An unchanged large box can legitimately overlap a nearby car in the
        image. Reject only an expansion covering two separate recent owners.
        Their last clean states remain available for short-occlusion recovery.
        """
        recent = [(key, state) for key, state in self.identities.items()
                  if timestamp - state['time'] <= .5 and self._has_approach(key)
                  and self.analytics.tracks[self._root(key)].completed_at is None]
        keep = []
        for j, box in enumerate(boxes.xyxy):
            area = max(float(np.prod(box[2:] - box[:2])), 1.)
            owners, continuing = [], False
            for key, state in recent:
                old = np.asarray(state['box'])
                old_area = max(float(np.prod(old[2:] - old[:2])), 1.)
                overlap = float(np.maximum(np.minimum(old[2:], box[2:]) -
                                           np.maximum(old[:2], box[:2]), 0).prod())
                continuing |= overlap / max(area + old_area - overlap, 1.) > .75
                if overlap / old_area > .8:
                    owners.append((self._root(key), old, old_area))
            separate = False
            for i, (owner, old, old_area) in enumerate(owners):
                for other, previous, previous_area in owners[i + 1:]:
                    overlap = float(np.maximum(np.minimum(old[2:], previous[2:]) -
                                               np.maximum(old[:2], previous[:2]), 0).prod())
                    # Overlapping duplicate histories do not prove two cars.
                    if owner != other and overlap / max(old_area + previous_area - overlap, 1.) < .3:
                        separate = True
            if continuing or not separate:
                keep.append(j)
        return boxes[np.asarray(keep, dtype=int)]

    def _recovery_progress_matches(self, journey, state, box, age, same_id):
        """An occluded traversal cannot restart on a queued following vehicle.

        Use the same road-contact point as Analytics. Half a box height leaves
        room for boundary jitter; an observed outward return permits U-turns.
        Continuous native associations keep the existing motion checks.
        """
        if (not journey or journey.entered_at is None or journey.completed_at is not None
                or same_id and age <= .5):
            return True
        gate = self.analytics.gates[journey.origin]
        point = ((box[0] + box[2]) / 2, box[3])
        height = max(box[3] - box[1], state['height'])
        if inward_distance(point, gate, self.analytics.inside) >= -.5 * height:
            return True
        velocity = state['velocity']
        outward = (inward_distance(state['point'] + velocity, gate, self.analytics.inside)
                   < inward_distance(state['point'], gate, self.analytics.inside))
        returning = (journey.entry_depth >= .75 and
                     (journey.exit_candidate == journey.origin or outward and
                      np.dot(np.asarray(point) - state['point'], velocity) > 0))
        return bool(returning)

    def _expire_native(self, timestamp):
        # Native ByteTrack counts updates, which may be sparse after picture
        # filtering. Enforce its configured lifetime in elapsed video seconds.
        expired = {key for key, seen in self.native_last_seen.items()
                   if timestamp - seen > self.buffer_seconds + 1e-9}
        if not expired:
            return
        for field in ('tracked_stracks', 'lost_stracks'):
            retained = []
            for track in getattr(self.tracker, field):
                if track.track_id in expired:
                    track.mark_removed()
                    self.tracker.removed_stracks.append(track)
                else:
                    retained.append(track)
            setattr(self.tracker, field, retained)
        self.native_last_seen = {key: seen for key, seen in self.native_last_seen.items()
                                 if key not in expired}

    def _stopped_parts(self, boxes, frame, timestamp):
        """Reunite cab/body proposals only inside a previously observed unit.

        Require a confirmed stopped truck, matching spatial appearance and
        aligned lower edges. Never extend a box using an imagined missing part.
        """
        rows = np.array(boxes.data,copy=True)
        removed = set()
        for key,state in self.identities.items():
            t = self.analytics.tracks.get(self._root(key)) if self.analytics else None
            template = state.get('template')
            if (not t or t.invalid_reason or t.completed_at is not None
                    or t.first_stop is None or t.crossed_at is not None or template is None
                    or timestamp-state['time'] > self.max_gap):
                continue
            origin,image = template
            a,b,c,d = origin
            height,width = d-b,c-a
            if not any(k in ('truck','bus') for k,s in state.get('labels',[])):
                continue
            candidates=[]
            for j,row in enumerate(rows):
                aligned_base = abs(row[3]-d) <= .15*height
                along_body = (row[5] in (5,7) and
                              abs((row[0]+row[2])/2-(a+c)/2) < .4*width)
                if j in removed or not (aligned_base or along_body):
                    continue
                area = max(1,(row[2]-row[0])*(row[3]-row[1]))
                overlap = max(0,min(c,row[2])-max(a,row[0]))*max(0,min(d,row[3])-max(b,row[1]))
                if overlap < .8*area:
                    continue
                separate = False
                for other, state_other in self.identities.items():
                    if (self._root(other) == self._root(key) or not self._has_approach(other)
                            or timestamp - state_other.get('time', -1e9) > self.max_gap):
                        continue
                    old = np.asarray(state_other['box'])
                    intersection = np.maximum(np.minimum(old[2:], row[2:4]) -
                                              np.maximum(old[:2], row[:2]), 0).prod()
                    union = np.prod(old[2:] - old[:2]) + area - intersection
                    if intersection / max(union, 1) >= .5:
                        separate = True
                        break
                if separate:
                    continue
                region = (row[:4]-np.array([a,b,a,b]))*(image.shape[1]/width)
                reference,current = appearance(image,region),appearance(frame,row[:4])
                if reference is not None and current is not None and cv2.compareHist(reference,current,cv2.HISTCMP_BHATTACHARYYA)<.4:
                    candidates.append(j)
            if len(candidates)<2:
                continue
            unit=rows[candidates,:4]
            union=np.r_[unit[:,:2].min(axis=0),unit[:,2:].max(axis=0)]
            if np.prod(union[2:]-union[:2]) < .7*width*height:
                continue
            primary=max(candidates,key=lambda j:(rows[j,2]-rows[j,0])*(rows[j,3]-rows[j,1]))
            rows[primary,:4]=union
            rows[primary,4]=max(rows[j,4] for j in candidates)
            removed.update(j for j in candidates if j!=primary)
        return type(boxes)(rows[[j for j in range(len(rows)) if j not in removed]],frame.shape[:2])

    def _group_towing_units(self, observations, timestamp):
        # A large trailer and a cab can be disjoint detections. Require sustained
        # aligned motion, near-touching boxes and unequal sizes before grouping.
        for i, first in enumerate(observations):
            for second in observations[i + 1:]:
                a, b = first.track_id, second.track_id
                if self._root(a) == self._root(b):
                    continue
                sa, sb = self.identities[a], self.identities[b]
                pair = tuple(sorted((a, b)))
                # Preserve separate approach records, including before motion
                # confirmation. A shared arm does not prove a shared vehicle.
                separate_approaches = self._has_approach(a) and self._has_approach(b)
                if separate_approaches:
                    origins = [self.analytics.tracks[self._root(k)].origin for k in (a, b)]
                    if origins[0] != origins[1]:
                        continue
                for parent, child, label in [(sa, sb, second.label), (sb, sa, first.label)]:
                    previous_box = parent.get('previous_box')
                    large_vehicle = parent.get('label') in ('truck', 'bus') or any(
                        kind in ('truck', 'bus') and score >= .3 for kind, score in parent.get('labels', []))
                    if previous_box is None or not large_vehicle:
                        continue
                    if timestamp - child['first_time'] > self.max_gap:
                        continue
                    previous_box = np.asarray(previous_box)
                    width, height = previous_box[2:] - previous_box[:2]
                    child_box = np.asarray(child['box'])
                    intersection = np.maximum(np.minimum(previous_box[2:], child_box[2:]) -
                                              np.maximum(previous_box[:2], child_box[:2]), 0).prod()
                    born_inside = False
                    if timestamp - child['first_time'] <= .5 and child.get('first_box') is not None:
                        birth = np.asarray(child['first_box'])
                        birth_area = max(np.prod(birth[2:] - birth[:2]), 1)
                        overlap = np.maximum(np.minimum(previous_box[2:], birth[2:]) -
                                             np.maximum(previous_box[:2], birth[:2]), 0).prod()
                        born_inside = (overlap > .8 * birth_area and
                                       np.prod(previous_box[2:] - previous_box[:2]) > 1.8 * birth_area)
                    parent_box = np.asarray(parent.get('box', previous_box))
                    parent_area = np.prod(parent_box[2:] - parent_box[:2])
                    previous_area = width * height
                    shrank = parent_area < .8 * previous_area
                    if (born_inside or not separate_approaches and
                            (width > 2.5 * height or shrank) and
                            intersection > .6 * np.prod(child_box[2:] - child_box[:2])):
                        # A newly exposed cab was inside the preceding full truck
                        # box. Keep this evidence when the articulated unit turns.
                        self.split_candidates[pair] = timestamp
                observed_split = timestamp - self.split_candidates.get(pair, -1e9) <= self.max_gap
                if separate_approaches and not observed_split:
                    continue
                if not observed_split and 'bus' in (first.label, second.label):
                    continue
                va, vb = sa["velocity"], sb["velocity"]
                na, nb = np.linalg.norm(va), np.linalg.norm(vb)
                h = min(first.height, second.height)
                if min(na, nb) < .2 * h or not (1 / 3 if observed_split else .65) < na / nb < (3 if observed_split else 1.55):
                    continue
                if np.dot(va, vb) / (na * nb) < (.5 if observed_split else .97):
                    continue
                axis = (va / na + vb / nb) / 2
                delta = sa["point"] - sb["point"]
                if not observed_split and abs(delta[0] * axis[1] - delta[1] * axis[0]) > .3 * h:
                    continue
                aa, bb = np.asarray(first.box), np.asarray(second.box)
                area_a, area_b = np.prod(aa[2:] - aa[:2]), np.prod(bb[2:] - bb[:2])
                flat_trailer = max((aa[2] - aa[0]) / first.height,
                                   (bb[2] - bb[0]) / second.height) > 2.5
                if not observed_split and (not flat_trailer or "truck" not in (first.label, second.label)):
                    continue
                if max(area_a, area_b) / max(min(area_a, area_b), 1) < (1.25 if flat_trailer else 1.8):
                    continue
                separation = np.maximum(np.maximum(aa[:2] - bb[2:], bb[:2] - aa[2:]), 0)
                if np.linalg.norm(separation) > (.5 if observed_split else .1) * h:
                    continue
                start, last = self.connections.get(pair, (timestamp, timestamp))
                if timestamp - last > self.max_gap:
                    start = timestamp
                self.connections[pair] = (start, timestamp)
                if timestamp - start < (0 if observed_split else 2):
                    continue
                roots = [self._root(a), self._root(b)]
                def priority(key):
                    t = self.analytics.tracks.get(key) if self.analytics else None
                    return (t is None or t.entered_at is None, t.first_seen if t else timestamp)
                primary, duplicate = sorted(roots, key=priority)
                self.groups[duplicate] = primary
                self.grouped_parts += 1
                if self.analytics:
                    self.analytics.merge_duplicate(primary, duplicate)
        # A grouping is evidence about nearby, co-moving detections, not a
        # permanent permission to union unrelated future boxes under one ID.
        members = {}
        for o in observations:
            members.setdefault(self._root(o.track_id), []).append(o)
        for root, parts in members.items():
            anchor = next((o for o in parts if o.track_id == root),
                          max(parts, key=lambda o: np.prod(np.asarray(o.box)[2:]-o.box[:2])))
            for o in parts:
                if o is anchor:
                    continue
                aa, bb = np.asarray(anchor.box), np.asarray(o.box)
                separation = np.maximum(np.maximum(aa[:2]-bb[2:], bb[:2]-aa[2:]), 0)
                h = min(anchor.height, o.height)
                # An articulated cab turns before its trailer. Instantaneous
                # velocity disagreement alone must not split a touching unit.
                if np.linalg.norm(separation) > .5 * h:
                    old_key = o.track_id
                    # Retire the invalid duplicate record; a separated detection
                    # needs a new record rather than resurrecting its old count.
                    fresh_key = self.next_id
                    self.next_id += 1
                    self.identities[fresh_key] = self.identities[old_key]
                    self.groups.pop(old_key, None)
                    self.aliases = {raw: fresh_key if identity == old_key else identity
                                    for raw, identity in self.aliases.items()}
                    o.track_id = fresh_key
        grouped = {}
        for o in observations:
            key = self._root(o.track_id)
            if key not in grouped:
                grouped[key] = Observation(key, o.box, o.label)
            else:
                p = grouped[key]
                p.box = (min(p.box[0], o.box[0]), min(p.box[1], o.box[1]),
                         max(p.box[2], o.box[2]), max(p.box[3], o.box[3]))
        return list(grouped.values())

    def update(self, boxes, frame, timestamp, names):
        from ultralytics.trackers.byte_tracker import STrack
        self._expire_native(timestamp)
        boxes = self._stopped_parts(boxes,frame,timestamp)
        boxes = self._without_merged_boxes(boxes, timestamp)
        dt = self.frame_interval if self.last_time is None else timestamp - self.last_time
        # ByteTrack velocities use frame units; dt must use those same units.
        for kalman in (self.tracker.kalman_filter, STrack.shared_kalman):
            for i in range(4):
                kalman._motion_mat[i, i + 4] = dt / self.frame_interval
        self.last_time = timestamp
        self.tracker.update(boxes, frame)
        rows = [track.result for track in self.tracker.tracked_stracks
                if getattr(track, 'is_activated', True)]
        for row in rows:
            self.native_last_seen[int(row[4])] = timestamp
        features = []
        for row in rows:
            box = tuple(map(float, boxes.xyxy[int(row[7])]))
            point = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            features.append((box, point, max(box[3] - box[1], 1), appearance(frame, box)))
        active = [(key, state) for key, state in self.identities.items()
                  if 0 < timestamp - state['time'] <= self.max_gap]
        cost = np.full((len(active), len(rows)), 1000., dtype=float)
        weak_native = np.zeros(cost.shape, dtype=bool)
        aliases = {}
        for i, (key, state) in enumerate(active):
            age = timestamp - state['time']
            for j, (box, point, height, hist) in enumerate(features):
                if not .35 <= height / state['height'] <= 3:
                    continue
                scale = max(height, state['height'])
                step, velocity = point - state['point'], state['velocity']
                same_id = self.aliases.get(int(rows[j][4])) == key
                # A grouped cab still needs its own motion state. Its analytics
                # record is deliberately excluded; use the towing unit's record
                # for phase checks so grouping does not immediately break its ID.
                journey = self.analytics.tracks.get(self._root(key)) if self.analytics else None
                if journey and journey.invalid_reason:
                    continue
                if not self._recovery_progress_matches(journey, state, box, age, same_id):
                    continue
                backwards_approach=False
                if journey and journey.entered_at is None and journey.origin is not None:
                    gate = self.analytics.gates[journey.origin]
                    before = inward_distance(state['point'], gate, self.analytics.inside)
                    after = inward_distance(point, gate, self.analytics.inside)
                    backwards_approach=after-before < -.3*scale
                if journey and journey.completed_at is not None:
                    # Finished journeys cannot donate their ID to a new vehicle
                    # approaching from the exit arm (even with similar colours).
                    gate = self.analytics.gates[journey.exit_arm]
                    after = inward_distance(point, gate, self.analytics.inside)
                    before = inward_distance(state['point'], gate, self.analytics.inside)
                    furthest = min(before, state.get('exit_depth', before))
                    old_box = np.asarray(state['box'])
                    area_ratio = np.prod(np.asarray(box)[2:] - np.asarray(box)[:2]) / max(
                        np.prod(old_box[2:] - old_box[:2]), 1)
                    # Compare against the furthest outward position, not only
                    # the previous frame. Otherwise many small inward steps can
                    # transfer a finished ID to an approaching/parked vehicle.
                    if (not same_id or after > furthest + .1 * min(height, state['height'])
                            or not .65 <= height / state['height'] <= 1.5
                            or not .5 <= area_ratio <= 2):
                        continue
                predicted = state['point'] + velocity * age
                # At a turn, straight-line prediction overshoots. Retain a
                # bounded last-position alternative rather than breaking the ID.
                prediction_error = np.linalg.norm(point - predicted) / scale
                distance = min(prediction_error, 1.3 * np.linalg.norm(step) / scale)
                old = np.asarray(state['box'])
                current = np.asarray(box)
                intersection = np.maximum(np.minimum(old[2:], current[2:]) -
                                          np.maximum(old[:2], current[:2]), 0).prod()
                union = np.prod(old[2:] - old[:2]) + np.prod(current[2:] - current[:2]) - intersection
                iou = intersection / max(union, 1)
                containment = intersection / max(min(np.prod(old[2:] - old[:2]),
                                                     np.prod(current[2:] - current[:2])), 1)
                if np.linalg.norm(step)/scale > .5+6*age and iou<.1 and containment<.5:
                    continue
                gallery = state.get('gallery', [state['hist']])
                colour = min((cv2.compareHist(hist, previous, cv2.HISTCMP_BHATTACHARYYA)
                              for previous in gallery if previous is not None), default=.5) if hist is not None else .5
                if (journey and journey.completed_at is not None and colour > .3
                        and timestamp - journey.completed_at <= self.analytics.config['exit_confirm_seconds'] + 1e-9
                        and self._overlaps_waiting_owner(box, self.identities, timestamp)):
                    continue
                spatial_partial=False
                stopped=journey and journey.first_stop is not None and journey.crossed_at is None
                template=state.get('template')
                area_ratio=np.prod(current[2:]-current[:2])/max(np.prod(old[2:]-old[:2]),1)
                if stopped and containment>.9 and abs(box[3]-state['box'][3])<.2*scale:
                    reference=None
                    if area_ratio<.6 and template is not None:
                        origin,image=template
                        region=(current-np.tile(origin[:2],2))*(image.shape[1]/(origin[2]-origin[0]))
                        reference=appearance(image,region)
                        query=hist
                    elif area_ratio>1.7:
                        reference=appearance(frame,old)
                        query=state['hist']
                    if reference is not None and query is not None:
                        similarity=cv2.compareHist(query,reference,cv2.HISTCMP_BHATTACHARYYA)
                        spatial_partial=similarity<.3
                        if spatial_partial:colour=min(colour,similarity)
                if backwards_approach and not spatial_partial:
                    continue
                speed, moved = np.linalg.norm(velocity), np.linalg.norm(step)
                if age > 3 and not (journey and journey.first_stop is not None
                                    and journey.entered_at is None and colour < .4
                                    and (iou > .6 or containment > .8 and distance < .5)):
                    continue
                # Turns and occlusion can move a box centre against its recent
                # velocity. Supported matches receive a bounded penalty; weak
                # reverse recoveries are still rejected below.
                reverse = (speed > .25 * scale and moved > .3 * scale
                           and np.dot(step, velocity) < -.4 * speed * moved and not spatial_partial)
                if speed < .2 * scale and moved > .7 * scale and colour > .45:
                    continue
                queued = journey and journey.first_stop is not None and journey.crossed_at is None
                # A new native ID after a short occlusion can have a different
                # view of the same moving vehicle. Require prediction, overlap,
                # compatible shape and forward motion before admitting it. The
                # full bounded colour distance still contributes to the cost;
                # one-to-one assignment and the ambiguity margin remain below.
                recovering_turn = (journey and journey.entered_at is not None
                                   and journey.completed_at is None and .5 < age <= 1.5
                                   and speed > .25 * scale and prediction_error < 1.5
                                   and iou > .1 and np.dot(step, velocity) > 0
                                   and .65 <= height / state['height'] <= 1.5
                                   and .5 <= area_ratio <= 2)
                turning_view = ((same_id and distance < 1.5 or recovering_turn)
                                and colour < .9 and not queued)
                # A hidden moving vehicle can reappear after its straight-line
                # prediction has become uncertain. Scale only a substantial gap;
                # ordinary frame-to-frame assignments keep their original gate.
                uncertainty = 1 + age if age > .5 and journey else 1
                distance /= uncertainty
                if age > 1.5 and iou < .3 and colour > .45:
                    continue
                inbound = False
                if journey and journey.origin is not None and journey.entered_at is None:
                    gate = self.analytics.gates[journey.origin]
                    old_point = ((state['box'][0] + state['box'][2]) / 2, state['box'][3])
                    new_point = ((box[0] + box[2]) / 2, box[3])
                    inbound = (inward_distance(new_point, gate, self.analytics.inside) >
                               inward_distance(old_point, gate, self.analytics.inside))
                credible_reverse = (colour < .45 and (iou > .3 or distance < 1.5)
                                    or age <= 1.5 and inbound and distance < 1.5 and colour < .65)
                if reverse and not credible_reverse:
                    continue
                if (distance > 2.5 * (1 + age) or colour > .65 and iou < .5 and not turning_view
                        or distance > 2.5 and colour > .45):
                    continue
                # Native IDs can jump to an overlapping passing vehicle. For a
                # queued owner, withhold that preference when both overlap and
                # appearance are weak; other candidates must compete on evidence.
                strong_native = same_id and iou > .5 and colour < .3
                weak_native[i, j] = bool(queued and iou < .3 and colour > .45)
                native_bonus = same_id and not weak_native[i, j]
                cost[i, j] = distance + colour + .3 * (1 - iou) + .3 * reverse - (.75 if native_bonus else 0)
                if strong_native:
                    aliases[j] = i
        # Reserve plausible continuing ByteTrack IDs BEFORE fragment recovery.
        # Global rematching on every frame used to swap nearby queued vehicles.
        assignments, reserved = {}, set()
        for j, i in sorted(aliases.items(), key=lambda item: cost[item[1], item[0]]):
            if i not in reserved:
                assignments[j] = active[i][0]
                reserved.add(i)
        remaining_i = [i for i in range(len(active)) if i not in reserved]
        remaining_j = [j for j in range(len(rows)) if j not in assignments]
        if remaining_i and remaining_j:
            _, matches, _ = lap.lapjv(cost[np.ix_(remaining_i, remaining_j)],
                                     extend_cost=True, cost_limit=2.5)
            for i, j in enumerate(matches):
                if j >= 0:
                    row, col = remaining_i[i], remaining_j[j]
                    key = active[row][0]
                    if self.aliases.get(int(rows[col][4])) != key or weak_native[row, col]:
                        # Recovery must beat both another possible owner and
                        # another detection for that owner. Equal-looking
                        # neighbours remain separate rather than sharing history.
                        alternatives = [cost[k, col] for k in remaining_i if k != row]
                        alternatives += [cost[row, k] for k in remaining_j if k != col]
                        if alternatives and min(alternatives) - cost[row, col] < .2:
                            continue
                    assignments[col] = key
        observations = []
        for j, row in enumerate(rows):
            box, point, height, hist = features[j]
            raw_id = int(row[4])
            identity = assignments.get(j)
            if identity is None:
                former = self.aliases.get(raw_id)
                former_track = self.analytics.tracks.get(self._root(former)) if self.analytics else None
                if (former_track and former_track.completed_at is not None
                        and timestamp - former_track.completed_at <= self.analytics.config['exit_confirm_seconds'] + 1e-9
                        and self._overlaps_waiting_owner(box, assignments.values(), timestamp)):
                    # An exiting native track can expand onto a queued car that
                    # already has a supported owner in this frame. The composite
                    # is ambiguous, not the birth of a second queued vehicle.
                    continue
                identity = self.next_id
                self.next_id += 1
            elif self.aliases.get(raw_id) != identity:
                self.recovered_fragments += 1
            self.aliases[raw_id] = identity
            previous = self.identities.get(identity)
            journey = self.analytics.tracks.get(self._root(identity)) if self.analytics else None
            exit_depth = None
            if journey and journey.completed_at is not None:
                depth = inward_distance(point, self.analytics.gates[journey.exit_arm], self.analytics.inside)
                exit_depth = min(depth, previous.get('exit_depth', depth) if previous else depth)
            samples = deque(previous['samples'] if previous else [], maxlen=6)
            samples.append((timestamp, point))
            velocity = np.zeros(2)
            if len(samples) > 1 and samples[-1][0] - samples[0][0] > .1:
                velocity = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])
            gallery = deque(previous.get('gallery', []) if previous else [], maxlen=8)
            if (hist is not None and not (journey and journey.completed_at is not None)
                    and (not previous or timestamp - previous.get('gallery_time', -1e9) >= .5)):
                gallery.append(hist)
                gallery_time = timestamp
            else:
                gallery_time = previous.get('gallery_time', timestamp) if previous else timestamp
            labels = deque(previous.get('labels', []) if previous else [], maxlen=30)
            labels.append((names[int(row[6])], float(row[5])))
            votes = Counter()
            for label, confidence in labels:
                votes[label] += confidence
            label, score = votes.most_common(1)[0]
            # An uncertain vehicle type is shown honestly, rather than flickering
            # between car/truck/bus on individual low-confidence detections.
            winning_observations = sum(kind == label for kind, _ in labels)
            if (len(labels) < 3 or score / sum(votes.values()) < .7
                    or score / winning_observations < .5):
                label = 'vehicle'
            # A small, bounded thumbnail suffices for spatial partial-box checks.
            x1,y1,x2,y2 = np.rint(box).astype(int)
            x1,y1 = max(0,x1),max(0,y1)
            x2,y2 = min(frame.shape[1],x2),min(frame.shape[0],y2)
            crop = frame[y1:y2,x1:x2]
            template = None
            if crop.size:
                ratio = min(1.,160/max(crop.shape[:2]))
                template = ((x1,y1,x2,y2),cv2.resize(crop,(max(1,round(crop.shape[1]*ratio)),
                                                          max(1,round(crop.shape[0]*ratio)))))
            if (previous and journey and journey.first_stop is not None and journey.crossed_at is None
                    and previous.get('template') is not None):
                old_origin,old_image = previous['template']
                a,b,c,d=old_origin
                old_area=max(1,(c-a)*(d-b))
                overlap=max(0,min(c,x2)-max(a,x1))*max(0,min(d,y2)-max(b,y1))
                if (x2-x1)*(y2-y1) < .8*old_area and overlap > .8*max(1,(x2-x1)*(y2-y1)):
                    template=previous['template']
            self.identities[identity] = dict(time=timestamp, point=point, height=height,
                                             velocity=velocity, hist=hist, samples=samples,
                                             gallery=gallery, gallery_time=gallery_time, labels=labels,
                                             box=box, previous_box=previous['box'] if previous else None,
                                             first_time=previous['first_time'] if previous else timestamp,
                                             first_box=previous.get('first_box', previous['box']) if previous else box,
                                             label=label, template=template)
            if exit_depth is not None:
                self.identities[identity]['exit_depth'] = exit_depth
            observations.append(Observation(identity, box, label))
        result = self._group_towing_units(observations, timestamp)
        # Expired states cannot legally recover. Keeping them in every later
        # association scan used to increase work throughout a long recording.
        retained = {key for key, state in self.identities.items()
                    if timestamp-state['time'] <= self.max_gap}
        retained.update({self._root(key) for key in retained})
        self.identities = {key:state for key,state in self.identities.items() if key in retained}
        self.aliases = {raw:key for raw,key in self.aliases.items() if key in retained}
        self.groups = {key:parent for key,parent in self.groups.items() if key in retained}
        self.connections = {pair:value for pair,value in self.connections.items()
                            if timestamp-value[1] <= self.max_gap}
        self.split_candidates = {pair:t for pair,t in self.split_candidates.items()
                                 if timestamp-t <= self.max_gap}
        return result

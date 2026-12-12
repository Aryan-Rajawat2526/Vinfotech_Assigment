"""Validate saved short-MP4 observations against reviewed development labels.

No detector is rerun. Spatial identity matching precedes direction checks.
Sparse, model-assisted development labels are not an independent benchmark.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import lap
import numpy as np

from traffic import ARMS, inward_distance


def box_assignments(expected, predicted):
    overlap = np.zeros((len(expected), len(predicted)))
    for i, a in enumerate(np.asarray(expected)):
        for j, b in enumerate(np.asarray(predicted)):
            intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
            union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
            overlap[i, j] = intersection / max(union, 1)
    if not overlap.size:
        return [-1] * len(expected)
    _, assignments, _ = lap.lapjv(1 - overlap, extend_cost=True, cost_limit=.500001)
    return [int(j) if j >= 0 and overlap[i, j] >= .5 else -1 for i, j in enumerate(assignments)]


def box_matches(expected, predicted):
    pairs = [(i, j) for i, j in enumerate(box_assignments(expected, predicted)) if j >= 0]
    return {i for i, _ in pairs}, {j for _, j in pairs}


def observation_index(tracks):
    frames = defaultdict(list)
    for j, track in enumerate(tracks):
        for timestamp, box, *_ in track['observations']:
            frames[round(timestamp, 3)].append((j, box))
    return frames


def identity_audit(labels, tracks):
    frames = observation_index(tracks)
    expected = defaultdict(list)
    for i, label in enumerate(labels):
        seen = set()
        for anchor in label['anchors']:
            timestamp = round(anchor['seconds'], 3)
            if timestamp in seen:
                raise ValueError('A physical vehicle must have one box per anchor timestamp')
            seen.add(timestamp)
            expected[timestamp].append((i, anchor['box']))
    hits = [Counter() for _ in labels]
    events = [[] for _ in labels]
    owners = defaultdict(set)
    for timestamp, anchors in sorted(expected.items()):
        observed = frames[timestamp]
        assignments = box_assignments([box for _, box in anchors], [box for _, box in observed])
        for (i, _), j in zip(anchors, assignments):
            identity = None
            if j >= 0:
                key = observed[j][0]
                hits[i][key] += 1
                identity = tracks[key]['track_id']
                owners[identity].add(labels[i]['vehicle_id'])
            events[i].append(dict(seconds=timestamp, track_id=identity))
    # One physical vehicle per reported track. Do not filter by direction first:
    # otherwise a wrong-arm track could receive another vehicle's credit.
    costs = np.full((len(labels), len(tracks)), 1000., dtype=float)
    for i, counts in enumerate(hits):
        for j, count in counts.items():
            if count >= 2 and count / len(labels[i]['anchors']) >= .5:
                costs[i, j] = 1 - count / len(labels[i]['anchors'])
    assignments = [-1] * len(labels)
    if costs.size:
        _, assignment, _ = lap.lapjv(costs, extend_cost=True, cost_limit=.500001)
        assignments = list(map(int, assignment))
    rows = []
    for label, counts, observations, assigned in zip(labels, hits, events, assignments):
        ids = [o['track_id'] for o in observations if o['track_id'] is not None]
        rows.append(dict(vehicle_id=label['vehicle_id'], description=label['description'],
                         anchors=len(observations), matched_anchors=len(ids),
                         predicted_ids=sorted(set(ids)),
                         observed_id_changes=sum(a != b for a, b in zip(ids, ids[1:])),
                         assigned_track_id=tracks[assigned]['track_id'] if assigned >= 0 else None,
                         observations=observations))
    return dict(assignments=assignments, vehicles=rows,
                shared_ids=[dict(track_id=key, physical_vehicles=sorted(value))
                            for key, value in owners.items() if len(value) > 1])


def movement_matches(labels, tracks):
    """Physical identity matches only; callers separately check entry/exit arms."""
    return identity_audit(labels, tracks)['assignments']


def queue_eligible(track, report):
    if track['entered_at_seconds'] is None or track['exclusion_reason'] == 'duplicate_vehicle_part':
        return False
    if track['counted']:
        return True
    size = np.array([report['video']['width'], report['video']['height']])
    config = report['configuration']
    inside = np.mean(np.asarray(config['intersection']) * size, axis=0)
    gate = np.asarray(config['arms'][track['entry_arm']]['gate']) * size
    return any(inward_distance(((b[0]+b[2])/2, b[3]), gate, inside) >= .5 * max(b[3]-b[1], 1)
               for sec, b, *_ in track['observations'] if sec >= track['entered_at_seconds'])


def review_checks_passed(result):
    """Gate reviewed regressions; this does not certify whole-video accuracy."""
    return (bool(result['turning']['movements'])
            and bool(result['identity']['vehicles'])
            and all(row['passed'] for row in result['turning']['movements'])
            and (not result.get('complete_movement_inventory', True)
                 or not result['turning']['unmatched_predictions'])
            and not result['identity']['shared_ids']
            and all(row['matched_anchors'] == row['anchors'] and row['observed_id_changes'] == 0
                    for row in result['identity']['vehicles'])
            and all(row['lower_bound_satisfied'] for row in result['queue_checks'])
            and all(row['passed'] for row in result['wait_checks'] + result['boundary_checks']))


def validate(results_path, labels_path=None):
    labels = json.loads((labels_path or Path(__file__).with_name('short_mp4_review.json')).read_text())
    complete_inventory = labels.get('complete_movement_inventory', True)
    report = json.loads(results_path.read_text())
    video_path = Path(report['video']['path'])
    if video_path.name != labels['source_file']:
        raise ValueError('Manual labels belong to a different recording')
    output = results_path.parent / 'validation'
    output.mkdir(exist_ok=True)
    tracks = report['tracks']
    frames = observation_index(tracks)
    # Explicit fresh timestamps preserve empty frames too. Held video frames use
    # the last actual observation, exactly as the output renderer does.
    frame_times = report.get('observation_frame_times')
    if frame_times is None:
        raise ValueError('Rerun analysis: this older report lacks observation_frame_times')
    capture = cv2.VideoCapture(str(video_path))
    samples = []
    x1, y1, x2, y2 = labels['detection_region_xyxy']

    def in_region(box):
        x, y = (box[0] + box[2]) / 2, box[3]
        return x1 + 15 <= x <= x2 - 15 and y1 + 15 <= y <= y2

    try:
        for sample in labels['detection_frames']:
            index = bisect_right(frame_times, sample['seconds'] + .001) - 1
            observed_at = frame_times[index] if index >= 0 else None
            predicted = [box for _, box in frames.get(observed_at, []) if in_region(box)]
            expected = [box for box in sample['boxes'] if in_region(box)]
            matched, used = box_matches(expected, predicted)
            samples.append(dict(seconds=sample['seconds'], observations_at_seconds=observed_at,
                                true_positive=len(matched), false_positive=len(predicted)-len(used),
                                false_negative=len(expected)-len(matched), expected_boxes=expected,
                                predicted_boxes=predicted,
                                missed_boxes=[b for i, b in enumerate(expected) if i not in matched],
                                unmatched_predictions=[b for j, b in enumerate(predicted) if j not in used]))
            capture.set(cv2.CAP_PROP_POS_FRAMES, round(sample['seconds'] * report['video']['nominal_fps']))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f'Cannot read labelled frame at {sample["seconds"]}s')
            for boxes, color in [(expected, (80,240,80)), (predicted, (0,220,255))]:
                for box in boxes:
                    a,b,c,d = map(round, box)
                    cv2.rectangle(frame, (a,b), (c,d), color, 2)
            cv2.putText(frame, 'Green: reviewed raw boxes | Yellow: saved pipeline boxes | scoped region',
                        (20,35), 0, .7, (0,0,255), 2)
            cv2.imwrite(str(output / f'detections_{sample["seconds"]:03}.jpg'), frame)
    finally:
        capture.release()
    physical = labels['movements'] + labels.get('excluded_vehicles', [])
    audit = identity_audit(physical, tracks)
    rows, correct = [], set()
    for label, j in zip(labels['movements'], audit['assignments']):
        track = tracks[j] if j >= 0 else None
        passed = bool(track and track['counted'] and track['entry_arm'] == label['entry_arm']
                      and track['exit_arm'] == label['exit_arm'])
        if passed:
            correct.add(track['track_id'])
        rows.append(dict(vehicle_id=label['vehicle_id'], description=label['description'],
                         expected_entry=label['entry_arm'], expected_exit=label['exit_arm'],
                         matched_track_id=track['track_id'] if track else None,
                         predicted_entry=track['entry_arm'] if track else None,
                         predicted_exit=track['exit_arm'] if track else None, passed=passed))
    counted = [t for t in tracks if t['counted']]
    by_vehicle = {l['vehicle_id']: tracks[j] if j >= 0 else None
                  for l,j in zip(physical, audit['assignments'])}
    checks = []
    for check in labels['wait_checks']:
        track = by_vehicle.get(check['vehicle_id'])
        passed = False
        if track:
            if check.get('expected_censored'):
                passed = track['wait_seconds'] is None and track['incomplete_wait_reason'] == 'already_queued_when_first_observed'
            else:
                a,b = check['first_stop_window_seconds']; c,d = check['crossing_window_seconds']
                passed = (track['first_stop_seconds'] is not None and track['wait_seconds'] is not None
                          and a <= track['first_stop_seconds'] <= b and c <= track['stop_line_crossing_seconds'] <= d)
        checks.append(dict(label=check, passed=passed, track_id=track['track_id'] if track else None,
                           first_stop_seconds=track['first_stop_seconds'] if track else None,
                           crossing_seconds=track['stop_line_crossing_seconds'] if track else None,
                           wait_seconds=track['wait_seconds'] if track else None))
    queues = []
    eligible = [t for t in tracks if queue_eligible(t, report)]
    for q in labels['queue_samples']:
        actual = sum(t['entry_arm'] == q['arm'] and any(a <= q['seconds'] < b for a,b in t['queue_intervals_seconds']) for t in eligible)
        queues.append(dict(**q, pipeline_queue_at_sample=actual,
                           lower_bound_satisfied=actual >= q['minimum_visible_stopped'],
                           reported_maximum=report['arms'][q['arm']]['maximum_queue_length']))
    tp = sum(s['true_positive'] for s in samples); fp = sum(s['false_positive'] for s in samples); fn = sum(s['false_negative'] for s in samples)
    result = dict(basis=labels['basis'], independent_holdout=False,
                  complete_movement_inventory=complete_inventory,
                  detection=dict(scope='Saved tracked boxes in the labelled frames/region; class-agnostic IoU >= 0.5. No labelled frames means detection accuracy is unmeasured.',
                                 true_positive=tp, false_positive=fp, false_negative=fn,
                                 precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None, frames=samples),
                  identity=dict(vehicles=audit['vehicles'], shared_ids=audit['shared_ids'],
                                scope='Sparse reviewed anchors only; continuous between-anchor ID accuracy is unmeasured'),
                  turning=dict(manual_count=len(rows), predicted=len(counted), matched=len(correct),
                               precision=len(correct)/len(counted) if complete_inventory and counted else None,
                               recall=len(correct)/len(rows) if rows else None,
                               manual_entry_counts={a:sum(m['entry_arm']==a for m in labels['movements']) for a in ARMS},
                               predicted_entry_counts=report['entry_counts'], movements=rows,
                               unmatched_predictions=[t['track_id'] for t in counted if t['track_id'] not in correct]),
                  queue_checks=queues, wait_checks=checks,
                  boundary_checks=[dict(vehicle_id=l['vehicle_id'],
                                        matched_track_id=by_vehicle[l['vehicle_id']]['track_id'] if by_vehicle[l['vehicle_id']] else None,
                                        passed=bool(by_vehicle[l['vehicle_id']] and not by_vehicle[l['vehicle_id']]['counted']))
                                   for l in labels.get('excluded_vehicles', [])],
                  full_queue_wait_accuracy_measured=False, limits=labels['limits'])
    result['review_checks_passed'] = review_checks_passed(result)
    path = output / 'validation.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    if samples:
        precision, recall = result['detection']['precision'], result['detection']['recall']
        print(f'Saved boxes: TP={tp}, FP={fp}, FN={fn}; precision={precision}, recall={recall}')
    else:
        print('Detection precision/recall: unmeasured (no frame-level labels supplied).')
    print(f'Reviewed physical turns: {len(correct)}/{len(rows)}; complete inventory: {complete_inventory}')
    if complete_inventory:
        print(f'Unmatched counted IDs: {len(result["turning"]["unmatched_predictions"])}')
    print(f'Anchor ID changes: {sum(r["observed_id_changes"] for r in audit["vehicles"])}; IDs shared by physical vehicles: {len(audit["shared_ids"])}')
    print(f'Queue lower-bound checks: {sum(q["lower_bound_satisfied"] for q in queues)}/{len(queues)}; wait checks: {sum(c["passed"] for c in checks)}/{len(checks)}')
    print(f'Development labels only; no independent accuracy certification. Validation: {path}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--labels', type=Path, help='Reviewed labels belonging to this exact recording')
    args = parser.parse_args(argv)
    try:
        result = validate(args.results, args.labels) if args.labels else validate(args.results)
        return 0 if result['review_checks_passed'] else 1
    except (OSError, ValueError) as error:
        print(f'Validation error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

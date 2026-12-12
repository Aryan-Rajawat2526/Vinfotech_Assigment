"""Report measurements against the hand-reviewed short-clip development sample."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze_traffic as app
import numpy as np
from traffic import Analytics
from video import Video, sample_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'outputs/short/results.json')
    args = parser.parse_args()
    labels = json.loads(Path(__file__).with_name('short_review.json').read_text())
    report = json.loads(args.results.read_text())
    source_path = Path(report['video']['path'])
    if source_path.name != labels['source_file']:
        parser.error('These manual labels belong to the specified short recording only')
    config = report['configuration']
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(config['torch_threads'])
    model = YOLO(str(ROOT / config['model']))
    source = Video(source_path)
    analytics = Analytics(config, source.width, source.height)
    region = labels['detection_region_xyxy']
    expected = {row['seconds']: row['boxes'] for row in labels['detection_frames']}
    samples = []
    try:
        for timestamp, frame, _ in sample_frames(source.decoded_frames(), config['analysis_fps']):
            second = round(timestamp)
            if abs(timestamp - second) > 1e-7 or second not in expected:
                continue
            result = model.predict(frame, imgsz=config['image_size'], conf=config['confidence'],
                                   iou=config['iou'], classes=config['vehicle_classes'],
                                   agnostic_nms=True, device='cpu', verbose=False)[0]
            rows = app.suppress_duplicate_boxes(result.boxes.data.cpu().numpy())
            boxes, confidences = [], []
            for row in rows:
                point = ((row[0] + row[2]) / 2, row[3])
                if (region[0] <= point[0] <= region[2] and region[1] <= point[1] <= region[3]
                        and analytics.on_road(point)):
                    boxes.append(row[:4])
                    confidences.append(float(row[4]))
            pairs = []
            for i, a in enumerate(np.asarray(expected[second])):
                for j, b in enumerate(boxes):
                    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
                    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
                    pairs.append((float(intersection / max(union, 1)), i, j))
            matched, used, missed = set(), set(), []
            for iou, i, j in sorted(pairs, reverse=True):
                if iou >= .5 and i not in matched and j not in used:
                    matched.add(i)
                    used.add(j)
            missed = [box for i, box in enumerate(expected[second]) if i not in matched]
            samples.append(dict(seconds=second, true_positive=len(matched),
                                false_positive=len(boxes) - len(used), false_negative=len(missed),
                                missed_boxes=missed,
                                unmatched_predictions=[list(map(float, box)) for j, box in enumerate(boxes) if j not in used],
                                unmatched_confidences=[score for j, score in enumerate(confidences) if j not in used]))
            if len(samples) == len(expected):
                break
    finally:
        source.close()
    counted = [t for t in report['tracks'] if t['counted']]
    matched_ids, movements = set(), []
    for movement in labels['turning_movements']:
        candidates = [t for t in counted if t['track_id'] not in matched_ids
                      and t['entry_arm'] == movement['entry'] and t['exit_arm'] == movement['exit']
                      and movement['entry_window'][0] <= t['entered_at_seconds'] <= movement['entry_window'][1]
                      and movement['exit_window'][0] <= t['completed_at_seconds'] <= movement['exit_window'][1]]
        selected = min(candidates, key=lambda t: abs(t['completed_at_seconds'] - np.mean(movement['exit_window'])), default=None)
        if selected:
            matched_ids.add(selected['track_id'])
        movements.append(dict(description=movement['description'], matched_track_id=selected['track_id'] if selected else None))
    tp = sum(s['true_positive'] for s in samples)
    fp = sum(s['false_positive'] for s in samples)
    fn = sum(s['false_negative'] for s in samples)
    # Scope matches the manually reviewed North cohort, not the other arms.
    scoped = [t for t in counted if t['entry_arm'] == 'North'
              and 0 <= t['entered_at_seconds'] <= 115 and t['completed_at_seconds'] <= 116]
    result = dict(basis=labels['basis'], detection_scope=labels['detection_scope'],
                  detection=dict(true_positive=tp, false_positive=fp, false_negative=fn,
                                 precision=tp / (tp + fp) if tp + fp else None,
                                 recall=tp / (tp + fn) if tp + fn else None, frames=samples),
                  turning_scope=labels['turning_scope'],
                  turning=dict(manually_reviewed=len(movements), matched=len(matched_ids),
                               recall=len(matched_ids) / len(movements),
                               predicted_in_scope=len(scoped),
                               precision=len(matched_ids) / len(scoped) if scoped else None,
                               unmatched_counted_track_ids=[t['track_id'] for t in scoped if t['track_id'] not in matched_ids],
                               movements=movements),
                  all_arms_accuracy_measured=False, queue_wait_accuracy_measured=False,
                  processing_seconds=report['processing_seconds'], limits=labels['limits'])
    output = args.results.with_name('validation.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('detection', 'turning')}, indent=2))
    print(f'Detection sample: TP={tp}, FP={fp}, FN={fn}')
    print(f'North turning sample: {len(matched_ids)}/{len(movements)} matched')
    print(f'Validation report: {output}')


if __name__ == '__main__':
    main()

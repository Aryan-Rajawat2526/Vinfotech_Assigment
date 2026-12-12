"""Small pretrained-detector check on the actual source, plus persistent-ID checks."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/videos/screencast-from-2026-12-10-20-26-27_short.mp4'
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


class TrackingTests(unittest.TestCase):
    def test_ids_survive_stopping_low_confidence_and_brief_occlusion(self):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        config = json.loads((ROOT / 'intersection.json').read_text())['tracker']
        config['track_buffer'] = round(config.pop('track_buffer_seconds') * 10)
        tracker = BYTETracker(SimpleNamespace(**config))
        identifiers = []
        rows = [[100, 100, 200, 200, .9, 2], [105, 100, 205, 200, .9, 2],
                [125, 105, 200, 195, .26, 2], [105, 100, 205, 200, .9, 2], None,
                [105, 100, 205, 200, .9, 2]]
        for row in rows:
            detections = np.array([row], np.float32) if row else np.empty((0, 6), np.float32)
            tracked = tracker.update(Boxes(detections, (400, 400)).numpy())
            if row:
                self.assertEqual(len(tracked), 1)
                identifiers.append(int(tracked[0][4]))
        self.assertEqual(len(set(identifiers)), 1)


@unittest.skipUnless(SOURCE.is_file() and (ROOT / 'yolo11n.pt').is_file(),
                     'Requires the supplied development recording and locally downloaded weights')
class RealFrameDetectionTests(unittest.TestCase):
    def test_two_manually_identified_nearby_cars_are_detected(self):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(4)
        capture = cv2.VideoCapture(str(SOURCE))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        self.assertTrue(ok)
        result = YOLO(str(ROOT / 'yolo11n.pt')).predict(frame, imgsz=960, conf=.1,
                     iou=.5, agnostic_nms=True,
                     classes=[1, 2, 3, 5, 7], device='cpu', verbose=False)[0]
        # Only these two obvious first-frame vehicles are hand-reviewed labels.
        # This does not establish whole-clip or unseen-image accuracy.
        for expected in [(795, 635, 980, 730), (995, 575, 1130, 670)]:
            overlaps = []
            a = np.asarray(expected)
            for b in result.boxes.xyxy.cpu().numpy():
                intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
                union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
                overlaps.append(intersection / union)
            self.assertGreater(max(overlaps, default=0), .5)


if __name__ == '__main__':
    unittest.main()

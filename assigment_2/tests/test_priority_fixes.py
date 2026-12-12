"""Elapsed-time tests and regressions from the supplied daylight short clip."""

import json
from pathlib import Path
import unittest

import cv2
import numpy as np
from ultralytics.engine.results import Boxes

from traffic import Analytics, Track, Observation
from tracking import VehicleTracker
from test_traffic import configuration

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/videos/screencast-from-2026-12-10-20-26-27_short.mp4'


class PriorityFixTests(unittest.TestCase):
    def test_native_buffer_expires_in_video_seconds_with_sparse_updates(self):
        config = configuration()
        tracker = VehicleTracker(config['tracker'], 15, 8)
        frame = np.zeros((300, 400, 3), np.uint8)
        one = Boxes(np.array([[100, 100, 150, 150, .95, 2]], np.float32), frame.shape[:2]).numpy()
        empty = Boxes(np.empty((0, 6), np.float32), frame.shape[:2]).numpy()
        tracker.update(one, frame, 0, {2: 'car'})
        raw_id = tracker.tracker.tracked_stracks[0].track_id
        for seconds in (1, 2, 3, 3.1):
            tracker.update(empty, frame, seconds, {2: 'car'})
        retained = tracker.tracker.tracked_stracks + tracker.tracker.lost_stracks
        self.assertNotIn(raw_id, [track.track_id for track in retained])

    def test_same_arm_tracks_are_not_grouped_before_motion_confirmation(self):
        config = configuration()
        analytics = Analytics(config, 1000, 1000)
        tracker = VehicleTracker(config['tracker'], 15, 8, analytics)
        for key, box in [(1, (0, 0, 260, 100)), (2, (260, 20, 360, 100))]:
            tracker.identities[key] = dict(point=np.array([box[0] + 50, 100]),
                velocity=np.array([30, 0]), box=box,
                previous_box=(0, 0, 400, 100) if key == 1 else None,
                label='truck', first_time=0)
            analytics.tracks[key] = Track(key, 0, 0, (0, 0), (0, 0),
                                         origin='South')
        observations = [Observation(1, (0, 0, 260, 100), 'truck'),
                        Observation(2, (260, 20, 360, 100), 'truck')]
        self.assertEqual(len(tracker._group_towing_units(observations, 1)), 2)

    @unittest.skipUnless(SOURCE.is_file(), 'Requires the supplied short MP4')
    def test_stopped_truck_does_not_absorb_reviewed_adjacent_suv(self):
        config = json.loads((ROOT / 'intersection.json').read_text())
        analytics = Analytics(config, 1920, 1080)
        tracker = VehicleTracker(config['tracker'], 15, 8, analytics)
        capture = cv2.VideoCapture(str(SOURCE))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 2068)  # 68.933s
            ok, previous = capture.read()
            self.assertTrue(ok)
            capture.set(cv2.CAP_PROP_POS_FRAMES, 2070)  # 69.000s
            ok, frame = capture.read()
            self.assertTrue(ok)
        finally:
            capture.release()
        origin = (1188, 784, 1765, 1080)
        crop = previous[784:1080, 1188:1765]
        ratio = 160 / max(crop.shape[:2])
        image = cv2.resize(crop, (round(crop.shape[1] * ratio), round(crop.shape[0] * ratio)))
        analytics.tracks[1] = Track(1, 47.8, 68.933, (0, 0), (0, 0),
                                   origin='South', first_stop=49.267)
        analytics.tracks[2] = Track(2, 67.2, 68.933, (0, 0), (0, 0),
                                   origin='South', approach_motion_seen=True)
        suv = (1499.056, 897.494, 1722.364, 1037.147)
        tracker.identities[1] = dict(time=68.933, template=(origin, image), labels=[('truck', .6)])
        tracker.identities[2] = dict(time=68.933, box=suv)
        # Actual detector boxes at 69s. This tests post-processing, not YOLO accuracy.
        rows = np.array([[*suv, .733, 2],
                         [1188.326, 783.641, 1382.219, 930.265, .251, 7],
                         [1188.491, 783.155, 1622.706, 1079.658, .186, 7]], np.float32)
        result = tracker._stopped_parts(Boxes(rows, frame.shape[:2]).numpy(), frame, 69)
        self.assertTrue(any(np.allclose(box, suv, atol=.01) for box in result.xyxy))
        self.assertEqual(len(result), 2)


if __name__ == '__main__':
    unittest.main()

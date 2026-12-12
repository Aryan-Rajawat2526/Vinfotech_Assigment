"""Compressed duplicates must not become independent motion observations."""

import unittest

import cv2
import numpy as np

from traffic import Analytics
from video import PictureChanges
from test_traffic import configuration, observation


class PictureChangeTests(unittest.TestCase):
    def test_codec_noise_in_repeated_picture_is_ignored(self):
        rng = np.random.default_rng(31)
        frame = rng.integers(20, 230, (180, 320, 3), dtype=np.uint8)
        noise = rng.integers(-1, 2, frame.shape)
        compressed = (frame.astype(int) + noise).astype(np.uint8)
        changes = PictureChanges()
        self.assertTrue(changes.update(frame, 0))
        self.assertFalse(np.array_equal(frame, compressed))
        self.assertFalse(changes.update(compressed, .1))

    def test_visible_vehicle_movement_is_preserved(self):
        first = np.full((1080, 1920, 3), 90, np.uint8)
        second = first.copy()
        cv2.rectangle(first, (700, 600), (820, 660), (220, 220, 220), -1)
        cv2.rectangle(second, (706, 600), (826, 660), (220, 220, 220), -1)
        changes = PictureChanges()
        self.assertTrue(changes.update(first, 0))
        self.assertTrue(changes.update(second, .1))

    def test_small_changes_accumulate_against_last_accepted_picture(self):
        changes = PictureChanges()
        self.assertTrue(changes.update(np.full((180, 320, 3), 100, np.uint8), 0))
        for i in [1, 2, 3]:
            self.assertFalse(changes.update(np.full((180, 320, 3), 100 + i, np.uint8), i / 10))
        self.assertTrue(changes.update(np.full((180, 320, 3), 104, np.uint8), .4))

    def test_periodic_refresh_preserves_stopped_vehicle_history(self):
        config = configuration()
        analytics = Analytics(config, 1000, 1000)
        changes = PictureChanges(max_interval_seconds=2)
        frame = np.full((180, 320, 3), 100, np.uint8)
        refreshes = []
        for tick in range(81):
            timestamp = tick / 10
            fresh = changes.update(frame, timestamp)
            if fresh:
                refreshes.append(timestamp)
            analytics.update(timestamp, [observation(1, (500, 330))] if fresh else [])
        self.assertEqual(refreshes, [0, 2, 4, 6, 8])
        self.assertIsNone(analytics.tracks[1].invalid_reason)
        self.assertEqual(analytics.tracks[1].first_stop, 0)


if __name__ == '__main__':
    unittest.main()

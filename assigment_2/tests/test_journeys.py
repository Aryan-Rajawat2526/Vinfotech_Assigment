"""Journey regressions; synthetic cases do not measure unseen-video accuracy."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from traffic import ARMS, Analytics, Observation
from test_traffic import configuration, observation
import test_identity_recovery as recovery_fixtures


ROOT = Path(__file__).resolve().parents[1]


def rotate_box(box, turns):
    points = np.array([[box[0], box[1]], [box[2], box[1]],
                       [box[2], box[3]], [box[0], box[3]]], float)
    for _ in range(turns):
        points = np.column_stack((1000 - points[:, 1], points[:, 0]))
    return (*points.min(axis=0), *points.max(axis=0))


class ShortRecoveryTests(unittest.TestCase):
    def fixture(self):
        f = recovery_fixtures.IdentityRecoveryTests('runTest')
        f.setUp()
        return f

    def test_moving_turn_recovers_despite_changed_appearance_in_four_orientations(self):
        before = np.array([1., 0.], np.float32).reshape(-1, 1)
        after = np.array([.2, .8], np.float32).reshape(-1, 1)
        for turns, arm in enumerate(('North', 'East', 'South', 'West')):
            with self.subTest(arm=arm):
                f = self.fixture()
                boxes = [rotate_box(b, turns) for b in
                         [(400, 450, 500, 550), (420, 450, 520, 550), (460, 465, 560, 565)]]
                with patch('tracking.appearance', side_effect=[before, before, after]):
                    first = f.observe(0, [boxes[0]], [10])[0]
                    history = f.history(first, origin=arm, entered_at=-1)
                    f.observe(.2, [boxes[1]], [10])
                    recovered = f.observe(1, [boxes[2]], [20])[0]
                self.assertEqual(recovered.track_id, first.track_id)
                self.assertIs(f.analytics.tracks[recovered.track_id], history)

    def test_equal_moving_neighbours_do_not_force_recovery(self):
        f = self.fixture()
        before = np.array([1., 0.], np.float32).reshape(-1, 1)
        after = np.array([.2, .8], np.float32).reshape(-1, 1)
        with patch('tracking.appearance', side_effect=[before] * 4 + [after]):
            old = f.observe(0, [(400, 430, 500, 530), (400, 470, 500, 570)], [10, 20])
            for o in old:
                f.history(o, origin='North', entered_at=-1)
            f.observe(.2, [(420, 430, 520, 530), (420, 470, 520, 570)], [10, 20])
            ambiguous = f.observe(1, [(460, 450, 560, 550)], [30])[0]
        self.assertNotIn(ambiguous.track_id, [o.track_id for o in old])
        self.assertTrue(all(t.entered_at == -1 for t in f.analytics.tracks.values()))

    def test_two_supported_recoveries_keep_distinct_owners(self):
        f = self.fixture()
        before = np.array([1., 0.], np.float32).reshape(-1, 1)
        after = np.array([.2, .8], np.float32).reshape(-1, 1)
        with patch('tracking.appearance', side_effect=[before] * 4 + [after] * 2):
            old = f.observe(0, [(400, 400, 500, 500), (400, 600, 500, 700)], [10, 20])
            for o in old:
                f.history(o, origin='North', entered_at=-1)
            f.observe(.2, [(420, 400, 520, 500), (420, 600, 520, 700)], [10, 20])
            recovered = f.observe(1, [(460, 415, 560, 515), (460, 615, 560, 715)], [30, 40])
        self.assertEqual([o.track_id for o in recovered], [o.track_id for o in old])

    def test_long_gap_or_bad_prediction_does_not_receive_turn_exception(self):
        for bad_prediction in (False, True):
            with self.subTest(bad_prediction=bad_prediction):
                f = self.fixture()
                before = np.array([1., 0.], np.float32).reshape(-1, 1)
                after = np.array([.2, .8], np.float32).reshape(-1, 1)
                with patch('tracking.appearance', side_effect=[before, before, after]):
                    old = f.observe(0, [(400, 450, 500, 550)], [10])[0]
                    f.history(old, origin='North', entered_at=-1)
                    f.observe(.2, [(420, 450, 520, 550)], [10])
                    if bad_prediction:
                        f.tracker.identities[old.track_id]['velocity'] = np.array([800., 0.])
                    new = f.observe(1 if bad_prediction else 2,
                                    [(460, 465, 560, 565)], [20])[0]
                self.assertNotEqual(old.track_id, new.track_id)


class EntryConfirmationTests(unittest.TestCase):
    def analytics(self, scale=1):
        config = configuration()
        # Contiguous approach polygons, as in the real scene; do not drop
        # just-outside observations into the older fixture's ten-pixel gap.
        for item in config['arms'].values():
            for name in ('zone', 'queue_zone'):
                item[name] = [[.4 if x == .39 else .6 if x == .61 else x,
                               .4 if y == .39 else .6 if y == .61 else y]
                              for x, y in item[name]]
        return Analytics(config, 1000 * scale, 1000 * scale)

    def point(self, arm, depth):
        return {'North': (500, 400 + depth), 'South': (500, 600 - depth),
                'East': (600 - depth, 500), 'West': (400 + depth, 500)}[arm]

    def test_stationary_gate_jitter_is_not_an_entry_in_all_arms_and_resolutions(self):
        for arm in ARMS:
            for scale in (1, 2):
                with self.subTest(arm=arm, scale=scale):
                    a = self.analytics(scale)
                    for ts, depth in enumerate((-10, -5, 1, 6, 3, 8, 0, -2, 2, 5)):
                        a.update(ts, [observation(37, self.point(arm, depth), scale)])
                    a.finish()
                    self.assertIsNone(a.tracks[37].entered_at)
                    self.assertEqual(a.results()['counted_vehicles'], 0)

    def test_confirmed_entry_keeps_crossing_time_without_fixed_time_delay(self):
        for interval in (.05, 1.):
            with self.subTest(interval=interval):
                a = self.analytics()
                for i, depth in enumerate((-40, -1, 2, 5)):
                    a.update(i * interval, [observation(1, self.point('North', depth))])
                self.assertIsNone(a.tracks[1].entered_at)
                a.update(4 * interval, [observation(1, self.point('North', 30))])
                self.assertAlmostEqual(a.tracks[1].entered_at, interval * (1 + 1 / 3))

    def test_return_outside_discards_pending_crossing(self):
        a = self.analytics()
        for ts, depth in enumerate((-10, 2, -30, 50)):
            a.update(ts, [observation(1, self.point('North', depth))])
        self.assertAlmostEqual(a.tracks[1].entered_at, 2 + 30 / 80)

    def test_small_outside_jitter_does_not_erase_the_original_crossing(self):
        a = self.analytics()
        for ts, depth in enumerate((-40, -1, 2, -3, 30)):
            a.update(ts, [observation(1, self.point('North', depth))])
        self.assertAlmostEqual(a.tracks[1].entered_at, 1 + 1 / 3)

    def test_partial_box_does_not_shrink_entry_uncertainty(self):
        a = self.analytics()
        a.update(0, [observation(1, (500, 390))])
        a.update(.1, [observation(1, (500, 405))])
        a.update(.2, [Observation(1, (480, 395, 520, 405))])
        self.assertIsNone(a.tracks[1].entered_at)

    def test_time_alone_does_not_confirm_boundary_contact(self):
        a = self.analytics()
        a.update(0, [observation(1, (500, 390))])
        for ts in range(1, 31):
            a.update(ts, [observation(1, (500, 405))])
        a.finish()
        self.assertIsNone(a.tracks[1].entered_at)

    def test_shallow_corner_turns_have_corroborated_exit_in_all_orientations(self):
        for turns, pair in enumerate((('West', 'South'), ('North', 'West'),
                                      ('East', 'North'), ('South', 'East'))):
            with self.subTest(pair=pair):
                a = self.analytics()
                for ts, point in [(0, (350, 599)), (.1, (405, 599)),
                                  (.2, (405, 605)), (.3, (405, 650)), (.6, (405, 700))]:
                    o = observation(1, point)
                    # Rotate contact points, preserving an upright image box.
                    x, y = o.point
                    for _ in range(turns):
                        x, y = 1000 - y, x
                    a.update(ts, [observation(1, (x, y))])
                r = a.results()
                self.assertEqual(r['turning_matrix'][ARMS.index(pair[0])][ARMS.index(pair[1])], 1)
                self.assertEqual(r['counted_vehicles'], 1)

    def test_jitter_at_two_adjacent_gates_is_not_a_corner_turn(self):
        a = self.analytics()
        for ts, point in enumerate(((395, 595), (405, 595), (405, 605), (395, 605))):
            a.update(ts, [observation(1, point)])
        self.assertIsNone(a.tracks[1].entered_at)
        self.assertEqual(a.results()['counted_vehicles'], 0)

    def test_reviewed_stationary_north_boxes_do_not_create_an_entry(self):
        # Reviewed raw-frame anchors are fixtures, not a generated-output dependency.
        labels = json.loads((ROOT / 'tests/journey_prefix_cases.json').read_text())
        vehicle = labels['excluded_vehicles'][0]
        config = json.loads((ROOT / 'intersection.json').read_text())
        a = Analytics(config, 1920, 1080)
        for anchor in vehicle['anchors']:
            a.update(anchor['seconds'], [Observation(83, tuple(anchor['box']))])
        self.assertIsNone(a.tracks[83].entered_at)
        self.assertEqual(a.results()['counted_vehicles'], 0)

    def test_reviewed_bus_retains_exit_crossing_while_entry_is_pending(self):
        labels = json.loads((ROOT / 'tests/journey_prefix_cases.json').read_text())
        vehicle = next(t for t in labels['movements'] if t['vehicle_id'] == 'south_school_bus')
        config = json.loads((ROOT / 'intersection.json').read_text())
        a = Analytics(config, 1920, 1080)
        for anchor in vehicle['anchors']:
            a.update(anchor['seconds'], [Observation(1, tuple(anchor['box']))])
        self.assertEqual(a.results()['turning_matrix'][1][2], 1)


EVIDENCE = Path(os.environ.get('TRAFFIC_REGRESSION_ROOT', ROOT / 'tests/fixtures/saved_video'))
PREFIX = EVIDENCE / 'after_prefix/results.json'
SHORT = EVIDENCE / 'after_short/results.json'


from saved_video_fixtures import current


class ReviewedJourneyTests(unittest.TestCase):
    @unittest.skipUnless(current(PREFIX), 'Replay the current 80-second prefix first')
    def test_jeep_and_stationary_car_with_real_video_anchors(self):
        from validate_mp4 import identity_audit
        report = json.loads(PREFIX.read_text())
        labels = json.loads((ROOT / 'tests/journey_prefix_cases.json').read_text())
        physical = labels['movements'] + labels['excluded_vehicles']
        self.assertEqual(Path(report['video']['path']).name, labels['source_file'])
        audit = identity_audit(physical, report['tracks'])
        self.assertEqual(audit['shared_ids'], [])
        by_vehicle = {}
        for label, row, index in zip(physical, audit['vehicles'], audit['assignments']):
            with self.subTest(vehicle=label['vehicle_id']):
                self.assertGreaterEqual(index, 0)
                self.assertEqual(row['matched_anchors'], row['anchors'])
                self.assertEqual(len(row['predicted_ids']), 1)
                by_vehicle[label['vehicle_id']] = report['tracks'][index]
        jeep = by_vehicle['west_jeep']
        self.assertTrue(jeep['counted'])
        self.assertEqual((jeep['entry_arm'], jeep['exit_arm']), ('West', 'North'))
        self.assertAlmostEqual(jeep['entered_at_seconds'], 1.5371187671761568)
        stationary = by_vehicle['stationary_north']
        self.assertFalse(stationary['counted'])
        self.assertIsNone(stationary['entered_at_seconds'])

    @unittest.skipUnless(current(SHORT), 'Replay the current 99-second short clip first')
    def test_all_33_reviewed_journeys_and_matrix_ownership(self):
        from validate_mp4 import identity_audit
        report = json.loads(SHORT.read_text())
        labels = json.loads((ROOT / 'tests/journey_short_cases.json').read_text())
        self.assertEqual(Path(report['video']['path']).name, labels['source_file'])
        audit = identity_audit(labels['movements'], report['tracks'])
        self.assertEqual(audit['shared_ids'], [])
        counted_ids = set()
        by_id = {t['track_id']: t for t in report['tracks']}
        for label, row, index in zip(labels['movements'], audit['vehicles'], audit['assignments']):
            with self.subTest(vehicle=label['vehicle_id']):
                self.assertGreaterEqual(index, 0)
                track = report['tracks'][index]
                self.assertTrue(track['counted'])
                self.assertEqual((track['entry_arm'], track['exit_arm']),
                                 (label['entry_arm'], label['exit_arm']))
                self.assertEqual(sum(by_id[i]['counted'] for i in row['predicted_ids']), 1)
                counted_ids.add(track['track_id'])
        self.assertEqual(len(counted_ids), 33)
        self.assertEqual(sum(map(sum, report['turning_matrix'])),
                         sum(t['counted'] for t in report['tracks']))


if __name__ == '__main__':
    unittest.main()

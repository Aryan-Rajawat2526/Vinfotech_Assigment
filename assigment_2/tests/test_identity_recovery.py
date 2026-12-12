"""Ownership/history regressions; synthetic associations are not video accuracy."""

from types import SimpleNamespace
from pathlib import Path
import sys
import json
import os
import unittest

import numpy as np
from ultralytics.engine.results import Boxes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_traffic import configuration
from tracking import VehicleTracker
from traffic import Analytics, Track
from saved_video_fixtures import current

ROOT = Path(__file__).resolve().parents[1]
REVIEWED_RESULTS = ROOT / 'tests/fixtures/saved_video/after_prefix/results.json'
if not REVIEWED_RESULTS.is_file():
    REVIEWED_RESULTS = ROOT / 'outputs/issue2/after_prefix/results.json'
if not REVIEWED_RESULTS.is_file():
    REVIEWED_RESULTS = ROOT / 'outputs/issue3/after_prefix/results.json'
if not REVIEWED_RESULTS.is_file():
    REVIEWED_RESULTS = ROOT / 'outputs/identity_recovery/after_prefix/results.json'
if os.environ.get('TRAFFIC_REGRESSION_ROOT'):
    REVIEWED_RESULTS = Path(os.environ['TRAFFIC_REGRESSION_ROOT']) / 'after_prefix/results.json'


class IdentityRecoveryTests(unittest.TestCase):
    def setUp(self):
        config = configuration()
        self.analytics = Analytics(config, 1000, 1000)
        self.tracker = VehicleTracker(config['tracker'], 15, 8, self.analytics)
        self.tracker._expire_native = lambda timestamp: None
        self.frame = np.full((1000, 1000, 3), 120, np.uint8)

    def observe(self, timestamp, boxes, native_ids, activated=True):
        rows = np.array([[*box, .95, 2] for box in boxes], np.float32).reshape(-1, 6)

        def native_update(selected, frame):
            # Honour pre-association filtering, just as real ByteTrack does.
            tracks = []
            for index, row in enumerate(selected.data):
                original = next(i for i, r in enumerate(rows) if np.array_equal(row, r))
                tracks.append(SimpleNamespace(result=[*row[:4], native_ids[original],
                                                       row[4], row[5], index],
                                              is_activated=activated))
            self.tracker.tracker.tracked_stracks = tracks

        self.tracker.tracker.update = native_update
        return self.tracker.update(Boxes(rows, self.frame.shape[:2]).numpy(),
                                   self.frame, timestamp, {2: 'car'})

    def history(self, observation, **fields):
        track = Track(observation.track_id, 0, 0, observation.point, observation.point,
                      **fields)
        self.analytics.tracks[track.track_id] = track
        return track

    def test_entered_journey_cannot_recover_onto_upstream_neighbour(self):
        van = self.observe(0, [(500, 450, 600, 550)], [10])[0]
        history = self.history(van, origin='East', entered_at=-1,
                               first_stop=-3, crossed_at=-1.5,
                               exit_candidate='East', entry_depth=.1)
        suv = self.observe(2, [(760, 450, 860, 550)], [10])[0]
        self.assertNotEqual(suv.track_id, van.track_id)
        self.assertEqual(history.entered_at, -1)
        self.assertEqual(history.first_stop, -3)

    def test_verified_new_native_id_preserves_entire_history_before_analytics(self):
        van = self.observe(0, [(500, 450, 600, 550)], [10])[0]
        history = self.history(van, origin='East', entered_at=-1, first_stop=-3,
                               crossed_at=-1.5, left_censored=True)
        history.queue_intervals = [[-3, -1.5]]
        recovered = self.observe(1, [(460, 450, 560, 550)], [20])
        self.assertEqual(recovered[0].track_id, van.track_id)
        self.analytics.update(1, recovered)
        self.assertIs(self.analytics.tracks[van.track_id], history)
        self.assertEqual(len(self.analytics.tracks), 1)
        self.assertEqual(history.entered_at, -1)
        self.assertEqual(history.first_stop, -3)
        self.assertTrue(history.left_censored)
        self.assertIsNone(history.wait_seconds)
        self.assertEqual(history.queue_intervals, [[-3, -1.5]])

    def test_merged_white_vehicles_do_not_contaminate_clean_identities(self):
        originals = self.observe(0, [(200, 350, 400, 450), (420, 300, 620, 420)], [10, 20])
        for o in originals:
            self.history(o, origin='East')
        old_aliases = dict(self.tracker.aliases)
        mixed = self.observe(.1, [(190, 290, 630, 460)], [30])
        self.assertEqual(mixed, [])
        self.assertEqual(self.tracker.aliases, old_aliases)
        self.assertTrue(all(s['time'] == 0 for s in self.tracker.identities.values()))
        recovered = self.observe(.2, [(202, 350, 402, 450), (422, 300, 622, 420)], [40, 50])
        self.assertEqual([o.track_id for o in recovered], [o.track_id for o in originals])

    def test_existing_large_box_can_overlap_a_separate_vehicle(self):
        boxes = [(200, 300, 700, 550), (400, 400, 500, 500)]
        originals = self.observe(0, boxes, [10, 20])
        for o in originals:
            self.history(o, origin='East')
        continued = self.observe(.1, boxes, [10, 20])
        self.assertEqual([o.track_id for o in continued], [o.track_id for o in originals])

    def test_overlapping_duplicate_histories_do_not_prove_two_vehicles(self):
        first = self.observe(0, [(200, 350, 300, 450)], [10])[0]
        self.history(first, origin='East')
        duplicate = dict(self.tracker.identities[first.track_id], box=(205, 350, 305, 450))
        self.tracker.identities[99] = duplicate
        self.analytics.tracks[99] = Track(99, 0, 0, first.point, first.point, origin='East')
        data = np.array([[190, 340, 400, 460, .95, 2]], np.float32)
        filtered = self.tracker._without_merged_boxes(Boxes(data, self.frame.shape[:2]).numpy(), .1)
        self.assertEqual(len(filtered), 1)

    def test_tentative_native_rows_cannot_claim_a_journey(self):
        first = self.observe(0, [(500, 450, 600, 550)], [10])[0]
        history = self.history(first, origin='East', entered_at=-1)
        tentative = self.observe(1, [(510, 450, 610, 550)], [20], activated=False)
        self.assertEqual(tentative, [])
        self.assertNotIn(20, self.tracker.aliases)
        self.assertEqual(self.tracker.identities[first.track_id]['time'], 0)
        self.assertEqual(history.entered_at, -1)

    def test_equal_recovery_candidates_do_not_force_history_transfer(self):
        originals = self.observe(0, [(200, 100, 300, 200), (320, 100, 420, 200)], [10, 20])
        for o in originals:
            self.history(o, origin='North', first_stop=0)
        ambiguous = self.observe(1, [(260, 100, 360, 200)], [30])[0]
        self.assertNotIn(ambiguous.track_id, [o.track_id for o in originals])
        self.assertEqual([t.first_stop for t in self.analytics.tracks.values()], [0, 0])

    def test_entry_boundary_jitter_during_recovery_keeps_identity(self):
        first = self.observe(0, [(550, 450, 650, 550)], [10])[0]
        self.history(first, origin='East', entered_at=-1)
        recovered = self.observe(1, [(555, 450, 655, 550)], [20])[0]
        self.assertEqual(first.track_id, recovered.track_id)

    def test_observed_outward_uturn_remains_recoverable(self):
        paths = {'North': [(500, 500), (500, 450), (500, 330)],
                 'South': [(500, 500), (500, 550), (500, 670)],
                 'East': [(500, 500), (550, 500), (670, 500)],
                 'West': [(500, 500), (450, 500), (330, 500)]}
        for arm, points in paths.items():
            with self.subTest(arm=arm):
                self.setUp()
                boxes = [(x-50, y-100, x+50, y) for x,y in points]
                first = self.observe(0, [boxes[0]], [10])[0]
                self.history(first, origin=arm, entered_at=-1, entry_depth=1)
                self.observe(.5, [boxes[1]], [10])
                # Continue the observed 100 px/s outward motion through a
                # 1.2-second occlusion, rather than inventing a teleport.
                returned = self.observe(1.7, [boxes[2]], [20])[0]
                self.assertEqual(first.track_id, returned.track_id)

    def test_reverse_box_jitter_is_a_penalty_not_an_identity_veto(self):
        first = self.observe(0, [(100, 100, 200, 200)], [10])[0]
        self.history(first, origin='North')
        self.observe(.1, [(160, 100, 260, 200)], [10])
        recovered = self.observe(.2, [(120, 100, 220, 200)], [10])[0]
        self.assertEqual(first.track_id, recovered.track_id)

    def test_short_inbound_recovery_tolerates_occlusion_colour_change(self):
        first = self.observe(0, [(700, 450, 800, 550)], [10])[0]
        self.history(first, origin='East', first_stop=0)
        self.observe(.5, [(740, 450, 840, 550)], [10])
        self.frame[470:530, 670:694] = (0, 255, 255)
        recovered = self.observe(1.5, [(650, 450, 750, 550)], [20])[0]
        self.assertEqual(first.track_id, recovered.track_id)

    def test_long_gap_weak_appearance_cannot_recover_an_unrelated_object(self):
        first = self.observe(0, [(200, 500, 300, 600)], [10])[0]
        self.history(first, origin='South', entered_at=0)
        self.observe(.5, [(250, 450, 350, 550)], [10])
        self.frame[220:280, 230:254] = (0, 255, 255)
        unrelated = self.observe(2.5, [(210, 200, 310, 300)], [20])[0]
        self.assertNotEqual(first.track_id, unrelated.track_id)

    def test_observed_cab_birth_inside_known_unit_keeps_one_journey(self):
        observations = self.observe(0, [(100, 100, 500, 250), (110, 150, 210, 250)], [10, 20])
        for o in observations:
            self.history(o, origin='West')
            state = self.tracker.identities[o.track_id]
            state.update(velocity=np.array([40., 0.]), previous_box=state['box'], label='truck')
        grouped = self.tracker._group_towing_units(observations, .1)
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0].track_id, observations[0].track_id)
        self.assertEqual(self.analytics.tracks[observations[1].track_id].invalid_reason,
                         'duplicate_vehicle_part')

    def test_neighbour_born_outside_unit_is_not_grouped_after_overlap(self):
        observations = self.observe(0, [(100, 100, 500, 250), (600, 100, 700, 200)], [10, 20])
        for o in observations:
            self.history(o, origin='West')
            state = self.tracker.identities[o.track_id]
            state.update(velocity=np.array([40., 0.]), previous_box=state['box'], label='truck')
        observations[1].box = (350, 130, 450, 230)
        grouped = self.tracker._group_towing_units(observations, .1)
        self.assertEqual(len(grouped), 2)
        self.assertEqual(self.tracker.groups, {})


@unittest.skipUnless(current(REVIEWED_RESULTS),
                     'Generate current reviewed 80-second prefix outputs first')
class ReviewedHandoverTests(unittest.TestCase):
    def test_saved_real_video_separates_three_journeys_and_preserves_own_histories(self):
        from validate_mp4 import identity_audit
        labels = json.loads((ROOT / 'tests/identity_handover_cases.json').read_text())
        report = json.loads(REVIEWED_RESULTS.read_text())
        self.assertEqual(Path(report['video']['path']).name, labels['source_file'])
        audit = identity_audit(labels['movements'], report['tracks'])
        self.assertEqual(audit['shared_ids'], [])
        ids = set()
        histories = {}
        for label, row, index in zip(labels['movements'], audit['vehicles'], audit['assignments']):
            with self.subTest(vehicle=label['vehicle_id']):
                self.assertGreaterEqual(index, 0)
                self.assertEqual(row['matched_anchors'], row['anchors'])
                self.assertEqual(row['observed_id_changes'], 0)
                self.assertEqual(len(row['predicted_ids']), 1)
                track = report['tracks'][index]
                self.assertTrue(track['counted'])
                self.assertEqual((track['entry_arm'], track['exit_arm']),
                                 (label['entry_arm'], label['exit_arm']))
                ids.add(track['track_id'])
                histories[label['vehicle_id']] = track
                if track['stop_line_crossing_seconds'] is None:
                    self.assertIsNone(track['wait_seconds'])
        self.assertEqual(len(ids), 3)
        van, suv, truck = (histories[k] for k in ('delivery_van', 'grey_suv', 'white_box_truck'))
        # Broad source-reviewed phases, not claimed precise timing ground truth.
        self.assertLess(van['first_stop_seconds'], 20)
        self.assertGreater(suv['first_stop_seconds'], 30)
        self.assertIsNone(truck['first_stop_seconds'])
        self.assertLess(van['entered_at_seconds'], 70)
        self.assertGreater(suv['entered_at_seconds'], 70)


SHORT_RESULTS = ROOT / 'tests/fixtures/saved_video/after_short/results.json'
if not SHORT_RESULTS.is_file():
    SHORT_RESULTS = ROOT / 'outputs/issue2/after_short/results.json'
if not SHORT_RESULTS.is_file():
    SHORT_RESULTS = ROOT / 'outputs/issue3/after_short/results.json'
if not SHORT_RESULTS.is_file():
    SHORT_RESULTS = ROOT / 'outputs/identity_recovery/after_short/results.json'
if os.environ.get('TRAFFIC_REGRESSION_ROOT'):
    SHORT_RESULTS = Path(os.environ['TRAFFIC_REGRESSION_ROOT']) / 'after_short/results.json'


@unittest.skipUnless(current(SHORT_RESULTS),
                     'Generate current 99-second regression outputs first')
class ReviewedShortRegressionTests(unittest.TestCase):
    def test_no_duplicate_towing_count_or_trailer_to_north_car_recovery(self):
        report = json.loads(SHORT_RESULTS.read_text())
        # The sole South->West departure in this reviewed time window is the
        # physical tow truck. Cab and bed must not contribute two counts.
        departures = [t for t in report['tracks'] if t['counted']
                      and t['entry_arm'] == 'South' and t['exit_arm'] == 'West'
                      and 75 <= t['completed_at_seconds'] <= 77]
        self.assertEqual(len(departures), 1)
        # Source-reviewed North car partly occluded by the traffic lights.
        # It must not inherit the moving West trailer's earlier journey.
        arrivals = []
        for track in report['tracks']:
            on_car = any(40.4 <= sec <= 41 and 480 <= (b[0]+b[2])/2 <= 550
                           and 470 <= (b[1]+b[3])/2 <= 540
                           for sec, b, *_ in track['observations'])
            if on_car:
                arrivals.append(track)
                self.assertTrue(track['counted'])
                self.assertEqual((track['entry_arm'], track['exit_arm']), ('North', 'South'))
                self.assertGreater(track['first_seen_seconds'], 39)
        self.assertEqual(len(arrivals), 1)


if __name__ == '__main__':
    unittest.main()

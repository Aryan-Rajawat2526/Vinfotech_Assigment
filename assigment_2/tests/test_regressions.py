"""Regression checks for observed counting, queue and association failures."""

from types import SimpleNamespace
import unittest

import numpy as np

from analyze_traffic import suppress_duplicate_boxes
from traffic import Analytics, Observation, Track
from tracking import VehicleTracker
from test_traffic import configuration, observation, trip
import test_traffic as fixtures


class CountingRegressions(unittest.TestCase):
    def test_directed_crossing_corrects_initial_arm_label(self):
        analytics = Analytics(configuration(), 1000, 1000)
        for time, point in [(0, (500, 100)), (.1, (300, 500)), (.2, (500, 500)),
                            (.3, (500, 700)), (.7, (500, 900))]:
            analytics.update(time, [observation(1, point)])
        self.assertEqual(analytics.results()['entry_counts']['West'], 1)

    def test_long_approach_then_boundary_jitter_is_not_a_uturn(self):
        analytics = Analytics(configuration(), 1000, 1000)
        for time, y in [(0, 100), (.2, 300), (.4, 390), (.6, 405), (.8, 390), (1.2, 380)]:
            analytics.update(time, [observation(1, (500, y))])
        self.assertEqual(analytics.results()['counted_vehicles'], 0)

    def test_deep_exit_on_last_visible_frame_is_counted(self):
        analytics = Analytics(configuration(), 1000, 1000)
        for time, point in [(0, (500, 100)), (.1, (500, 300)), (.2, (500, 500)),
                            (.3, (500, 800))]:
            analytics.update(time, [observation(1, point)])
        self.assertEqual(analytics.results()['turning_matrix'][0][1], 1)

    def test_brief_source_gap_does_not_erase_known_wait(self):
        analytics = fixtures.QueueWaitTests().waiting_trip()
        self.assertEqual(analytics.tracks[1].wait_seconds, 8)
        self.assertIsNone(analytics.tracks[1].invalid_reason)

    def test_stopped_box_jitter_does_not_end_wait_at_stop_line(self):
        config = configuration()
        config['arms']['North']['queue_zone'] = [[.4, 0], [.6, 0], [.6, .42], [.4, .42]]
        analytics = Analytics(config, 1000, 1000)
        for time, y in [(0, 100), (1, 250), (2, 399), (3, 401),
                        (4, 399), (5, 401), (6, 399), (7, 401)]:
            analytics.update(time, [observation(1, (500, y))])
        self.assertIsNotNone(analytics.tracks[1].first_stop)
        self.assertIsNone(analytics.tracks[1].crossed_at)

    def test_exit_loss_does_not_erase_observed_queue_and_wait(self):
        analytics = fixtures.QueueWaitTests().waiting_trip()
        track = analytics.tracks[1]
        analytics.entry_counts['North'] -= 1
        analytics.turning_counts['North']['South'] -= 1
        track.completed_at = track.exit_arm = None
        result = analytics.results()
        self.assertEqual(result['counted_vehicles'], 0)
        self.assertEqual(result['arms']['North']['maximum_queue_length'], 1)
        self.assertEqual(result['arms']['North']['maximum_wait_seconds'], 8)

    def test_backdated_overlapping_stops_never_count_one_id_twice(self):
        track = Track(1, 0, 10, (0, 0), (0, 0))
        track.queue_start = 0
        track.close_queue(5)
        track.queue_start = 4
        track.close_queue(10)
        self.assertEqual(track.queue_intervals, [[0, 10]])
        self.assertEqual(Analytics.maximum_queue([track]), 1)

    def test_duplicate_part_removes_its_count_and_wait_sample(self):
        analytics = Analytics(configuration(), 1000, 1000)
        trip(analytics, track_id=1)
        trip(analytics, track_id=2, offset=1)
        analytics.merge_duplicate(1, 2)
        self.assertEqual(analytics.results()['counted_vehicles'], 1)
        self.assertEqual(analytics.tracks[2].invalid_reason, 'duplicate_vehicle_part')

    def test_box_expansion_cannot_invent_a_return_to_entry_arm(self):
        a=Analytics(configuration(),1000,1000)
        for time,point in [(0,(500,900)),(.1,(500,700)),(.2,(500,500))]:
            a.update(time,[observation(1,point)])
        a.update(.3,[Observation(1,(200,350,800,800),'truck')])
        a.update(.7,[Observation(1,(200,400,800,850),'truck')])
        self.assertEqual(a.results()['counted_vehicles'],0)

    def test_crossing_without_observed_arrival_does_not_invent_zero_wait(self):
        a=Analytics(configuration(),1000,1000)
        a.tracks[1]=Track(1,0,0,(500,390),(500,440),origin='North',entered_at=0)
        a.update(.1,[observation(1,(500,430))])
        a.update(.3,[observation(1,(500,800))])
        self.assertIsNone(a.results()['tracks'][0]['wait_seconds'])
        self.assertEqual(a.results()['tracks'][0]['incomplete_wait_reason'],
                         'arrival_or_stop_history_not_observed')


class DetectionAndAssociationRegressions(unittest.TestCase):
    def test_class_duplicates_removed_and_contained_car_preserved(self):
        rows = [[0, 0, 300, 150, .8, 7], [1, 1, 299, 149, .7, 2],
                [10, 10, 100, 130, .5, 2], [400, 0, 500, 100, .8, 2]]
        self.assertEqual(len(suppress_duplicate_boxes(rows)), 3)

    def test_distinct_adjacent_vehicles_are_preserved(self):
        rows = [[0, 0, 100, 100, .9, 2], [100, 0, 200, 100, .8, 7]]
        self.assertEqual(len(suppress_duplicate_boxes(rows)), 2)

    def test_full_pickup_and_its_nested_grille_are_one_detection(self):
        rows=[[575,439,643,507,.8,2],[601,474,642,507,.4,2]]
        self.assertEqual(len(suppress_duplicate_boxes(rows)),1)

    def test_contained_vehicle_with_distinct_ground_position_is_preserved(self):
        rows=[[0,0,300,150,.8,2],[10,10,100,130,.6,2]]
        self.assertEqual(len(suppress_duplicate_boxes(rows)),2)

    def test_cross_class_containment_needs_temporal_evidence(self):
        rows=[[100,100,500,250,.8,7],[100,170,210,245,.6,2]]
        self.assertEqual(len(suppress_duplicate_boxes(rows)),2)

    def test_car_in_front_of_truck_with_different_base_is_preserved(self):
        rows=[[100,100,500,250,.8,7],[150,210,310,280,.6,2]]
        self.assertEqual(len(suppress_duplicate_boxes(rows)),2)

    def tracker(self):
        config = configuration()
        return VehicleTracker(config['tracker'], 10, config['max_track_gap_seconds'])

    def test_crossing_positions_use_detection_box_not_lagging_kalman_box(self):
        from ultralytics.engine.results import Boxes
        tracker = self.tracker()
        tracker.tracker.update = lambda *args: None
        tracker.tracker.tracked_stracks = [SimpleNamespace(result=[0, 0, 5, 5, 1, .9, 2, 0])]
        rows = Boxes(np.array([[100, 100, 200, 200, .9, 2]], np.float32), (400, 400)).numpy()
        result = tracker.update(rows, np.zeros((400, 400, 3), np.uint8), 0, {2: 'car'})
        self.assertEqual(result[0].box, (100, 100, 200, 200))

    def test_timing_follows_actual_source_gap(self):
        from ultralytics.engine.results import Boxes
        tracker = self.tracker()
        empty = Boxes(np.empty((0, 6), np.float32), (400, 400)).numpy()
        frame = np.zeros((400, 400, 3), np.uint8)
        tracker.update(empty, frame, 0, {2: 'car'})
        tracker.update(empty, frame, 1.5, {2: 'car'})
        self.assertEqual(tracker.tracker.kalman_filter._motion_mat[0, 4], 15)

    def test_separate_tailgating_cars_are_not_a_towing_unit(self):
        tracker = self.tracker()
        for key in (1, 2):
            tracker.identities[key] = dict(point=np.array([100 * key, 100]), velocity=np.array([30, 0]))
        cars = [Observation(1, (0, 0, 100, 100), 'truck'),
                Observation(2, (100, 25, 175, 100), 'car')]
        for time in (0, 1, 2, 3):
            self.assertEqual(len(tracker._group_towing_units(cars, time)), 2)
        self.assertEqual(tracker.grouped_parts, 0)

    def test_sustained_touching_flat_trailer_and_cab_share_one_id(self):
        tracker = self.tracker()
        for key, x in [(1, 130), (2, 310)]:
            tracker.identities[key] = dict(point=np.array([x, 100]), velocity=np.array([30, 0]))
        unit = [Observation(1, (0, 0, 260, 100), 'truck'),
                Observation(2, (260, 0, 360, 100), 'truck')]
        self.assertEqual(len(tracker._group_towing_units(unit, 0)), 2)
        self.assertEqual(len(tracker._group_towing_units(unit, 1)), 2)
        self.assertEqual(len(tracker._group_towing_units(unit, 2)), 1)

    def test_cab_exposed_from_existing_truck_remains_one_unit_during_turn(self):
        tracker = self.tracker()
        tracker.identities[1] = dict(point=np.array([130, 100]), velocity=np.array([30, 0]),
                                    box=(0, 0, 260, 100), previous_box=(0, 0, 400, 100),
                                    label='truck', first_time=-5)
        tracker.identities[2] = dict(point=np.array([310, 100]), velocity=np.array([20, 20]),
                                    box=(260, 20, 360, 100), previous_box=None,
                                    label='truck', first_time=0)
        unit = [Observation(1, (0, 0, 260, 100), 'truck'),
                Observation(2, (260, 20, 360, 100), 'truck')]
        self.assertEqual(len(tracker._group_towing_units(unit, .5)), 1)


if __name__ == '__main__':
    unittest.main()

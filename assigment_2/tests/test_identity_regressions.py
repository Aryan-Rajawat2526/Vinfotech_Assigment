"""Synthetic reproductions of audited ID, class, occlusion and queue failures."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_traffic import configuration, observation
from tracking import VehicleTracker
from traffic import Analytics, Track
from ultralytics.engine.results import Boxes


class IdentityRegressions(unittest.TestCase):
    def make_tracker(self, analytics=None):
        config = configuration()
        tracker = VehicleTracker(config['tracker'], 15, 5, analytics)
        tracker.tracker.update = lambda *args: None
        # These tests supply already-updated native rows directly.
        tracker._expire_native = lambda timestamp: None
        return tracker

    def update(self, tracker, timestamp, boxes, raw_ids, labels=None, confidence=.9):
        rows = np.array([[*box, confidence, kind] for box, kind in zip(boxes, labels or [2]*len(boxes))], np.float32).reshape(-1, 6)
        tracker.tracker.tracked_stracks = [SimpleNamespace(result=[*box, raw, confidence, int(row[5]), i])
                                         for i, (box, raw, row) in enumerate(zip(boxes, raw_ids, rows))]
        return tracker.update(Boxes(rows, (1000,1000)).numpy(), np.full((1000,1000,3), 120, np.uint8), timestamp, {2:'car',7:'truck'})

    def test_turn_and_raw_id_change_keep_identity(self):
        tracker = self.make_tracker()
        boxes = [(100,100,200,200),(130,110,230,210),(150,140,250,240),(155,180,255,280)]
        ids = [self.update(tracker, i*.5, [box], [10 if i<2 else 20])[0].track_id for i,box in enumerate(boxes)]
        self.assertEqual(len(set(ids)), 1)

    def test_single_class_error_does_not_change_track_or_stable_label(self):
        tracker=self.make_tracker()
        observed=[self.update(tracker, i*.1, [(100,100,200,200)], [10], [7 if i==5 else 2])[0] for i in range(7)]
        self.assertEqual(len({o.track_id for o in observed}),1)
        self.assertEqual(observed[5].label,'car')

    def test_consistent_weak_type_is_displayed_as_generic_vehicle(self):
        tracker=self.make_tracker()
        for i in range(6):
            result=self.update(tracker,i*.1,[(100,100,200,200)],[10],[7],confidence=.3)
        self.assertEqual(result[0].label,'vehicle')

    def test_completed_vehicle_cannot_donate_id_to_opposite_approach(self):
        a=Analytics(configuration(),1000,1000); tracker=self.make_tracker(a)
        first=self.update(tracker,0,[(450,700,550,800)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,origin='North',exit_arm='South',completed_at=0,entered_at=-1)
        second=self.update(tracker,.5,[(450,650,550,750)],[10])[0]
        self.assertNotEqual(first.track_id,second.track_id)

    def test_completed_vehicle_cannot_drift_inward_in_small_steps(self):
        a=Analytics(configuration(),1000,1000); tracker=self.make_tracker(a)
        first=self.update(tracker,0,[(450,700,550,800)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,
            origin='North',exit_arm='South',completed_at=0,entered_at=-1)
        ids=[self.update(tracker,i*.1,[(450,700-2*i,550,800-2*i)],[10])[0].track_id for i in range(1,9)]
        self.assertEqual(ids[0],first.track_id)  # small box jitter remains tolerated
        self.assertNotEqual(ids[-1],first.track_id)

    def test_completed_bus_cannot_be_replaced_by_smaller_car(self):
        a=Analytics(configuration(),1000,1000); tracker=self.make_tracker(a)
        first=self.update(tracker,0,[(350,600,650,900)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,
            origin='North',exit_arm='South',completed_at=0,entered_at=-1)
        second=self.update(tracker,.5,[(440,690,560,810)],[10])[0]
        self.assertNotEqual(first.track_id,second.track_id)

    def test_moving_traversal_recovers_after_occlusion_and_turn(self):
        a=Analytics(configuration(),1000,1000); tracker=self.make_tracker(a)
        identity=None
        for t,box in [(0,(800,600,900,700)),(.5,(730,550,830,650)),(1,(660,500,760,600))]:
            o=self.update(tracker,t,[box],[10])[0]
            identity=o.track_id
            a.tracks[identity]=Track(identity,0,t,o.point,o.point,origin='South',entered_at=0)
        recovered=self.update(tracker,3.7,[(380,350,440,410)],[20])[0]
        self.assertEqual(recovered.track_id,identity)

    def test_stationary_short_occlusion_preserves_identity(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        first=self.update(tracker,0,[(450,100,550,200)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,origin='North',first_stop=0)
        second=self.update(tracker,4,[(450,101,550,201)],[20])[0]
        self.assertEqual(first.track_id,second.track_id)

    def test_stopped_part_reappearing_as_full_vehicle_keeps_history(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        tracker.max_gap=8
        first=self.update(tracker,0,[(450,100,550,200)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,origin='North',first_stop=0)
        second=self.update(tracker,6,[(420,70,580,230)],[20])[0]
        self.assertEqual(first.track_id,second.track_id)

    def test_long_gap_without_observed_stop_does_not_reuse_id(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        tracker.max_gap=8
        first=self.update(tracker,0,[(450,100,550,200)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,origin='North')
        second=self.update(tracker,6,[(450,100,550,200)],[20])[0]
        self.assertNotEqual(first.track_id,second.track_id)

    def test_grouped_child_keeps_association_after_analytics_exclusion(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        first=self.update(tracker,0,[(100,100,200,200)],[10])[0]
        a.tracks[99]=Track(99,0,0,(150,200),(150,200),origin='North')
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,invalid_reason='duplicate_vehicle_part')
        tracker.groups[first.track_id]=99
        second=self.update(tracker,.1,[(102,102,202,202)],[10])[0]
        self.assertEqual(second.track_id,99)
        self.assertEqual(tracker.next_id,2)

    def test_stopped_box_expands_upward_without_false_reverse_motion(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        first=self.update(tracker,0,[(450,250,550,350)],[10])[0]
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,
                                      origin='North',first_stop=0)
        recovered=self.update(tracker,4,[(450,70,550,350)],[20])[0]
        self.assertEqual(recovered.track_id,first.track_id)

    def test_same_raw_id_cannot_teleport_between_adjacent_vehicles(self):
        tracker=self.make_tracker()
        first=self.update(tracker,0,[(100,100,200,200)],[10])[0]
        second=self.update(tracker,.01,[(300,100,400,200)],[10])[0]
        self.assertNotEqual(first.track_id,second.track_id)

    def test_vehicles_from_opposite_arms_are_never_grouped(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        for key,origin,box in [(1,'North',(0,0,260,100)),(2,'South',(260,20,360,100))]:
            tracker.identities[key]=dict(point=np.array([130 if key==1 else 310,100]),
                velocity=np.array([30,0]),box=box,previous_box=(0,0,400,100) if key==1 else None,
                label='truck',first_time=0)
            a.tracks[key]=Track(key,0,0,(0,0),(0,0),origin=origin,entered_at=0)
        from traffic import Observation
        parts=[Observation(1,(0,0,260,100),'truck'),Observation(2,(260,20,360,100),'truck')]
        for t in (.5,1,2,3):
            self.assertEqual(len(tracker._group_towing_units(parts,t)),2)

    def test_existing_group_breaks_when_members_move_apart(self):
        tracker=self.make_tracker();tracker.next_id=3
        tracker.groups[2]=1
        tracker.aliases={10:1,20:2}
        for key,x,velocity in [(1,100,[30,0]),(2,500,[-30,0])]:
            tracker.identities[key]=dict(point=np.array([x,100]),velocity=np.array(velocity))
        from traffic import Observation
        result=tracker._group_towing_units([Observation(2,(450,50,550,150),'car'),
                                          Observation(1,(50,50,150,150),'truck')],1)
        self.assertEqual(len(result),2)
        self.assertEqual({o.track_id for o in result},{1,3})
        self.assertEqual(tracker.aliases[20],3)
        self.assertNotIn(2,tracker.groups)

    def test_expired_association_states_are_discarded(self):
        tracker=self.make_tracker()
        first=self.update(tracker,0,[(100,100,200,200)],[10])[0]
        self.update(tracker,6,[],[])
        self.assertNotIn(first.track_id,tracker.identities)
        self.assertNotIn(10,tracker.aliases)

    def test_stopped_white_body_red_cab_and_full_body_keep_one_identity(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        frame=np.full((1000,1000,3),120,np.uint8)
        frame[100:250,100:500]=(235,235,235)
        frame[170:245,100:210]=(0,0,220)
        def detect(t,box):
            data=np.array([[*box,.9,7]],np.float32)
            tracker.tracker.tracked_stracks=[SimpleNamespace(result=[*box,10,.9,7,0])]
            return tracker.update(Boxes(data,frame.shape[:2]).numpy(),frame,t,{7:'truck'})[0]
        first=detect(0,(100,100,500,250))
        a.tracks[first.track_id]=Track(first.track_id,0,0,first.point,first.point,
                                      origin='West',first_stop=0)
        cab=detect(.1,(100,170,210,245))
        full=detect(.2,(100,100,500,250))
        self.assertEqual(first.track_id,cab.track_id)
        self.assertEqual(first.track_id,full.track_id)

    def test_stationary_cab_body_reunion_requires_observed_parts(self):
        a=Analytics(configuration(),1000,1000);tracker=self.make_tracker(a)
        frame=np.full((1000,1000,3),120,np.uint8)
        frame[100:250,100:500]=235
        frame[170:245,100:210]=(0,0,220)
        whole=(100,100,500,250)
        tracker.identities[1]=dict(time=0,template=(whole,frame[100:250,100:500].copy()),
                                  labels=[('truck',.9)])
        a.tracks[1]=Track(1,0,0,(300,250),(300,250),origin='West',first_stop=0)
        rows=np.array([[210,100,500,250,.8,7],[100,170,210,245,.7,2]],np.float32)
        combined=tracker._stopped_parts(Boxes(rows,frame.shape[:2]).numpy(),frame,.1)
        self.assertEqual(len(combined),1)
        np.testing.assert_equal(combined.xyxy[0],whole)
        cab_only=tracker._stopped_parts(Boxes(rows[1:],frame.shape[:2]).numpy(),frame,.1)
        np.testing.assert_equal(cab_only.xyxy[0],rows[1,:4])


class MeasurementRegressions(unittest.TestCase):
    def test_completed_edge_turn_queue_not_discarded_for_shallow_depth(self):
        a=Analytics(configuration(),1000,1000)
        t=Track(1,0,10,(500,500),(500,100),origin='North',entered_at=5,completed_at=10,exit_arm='West',entry_depth=.3,first_stop=1)
        t.queue_intervals=[[1,4]];a.tracks[1]=t
        self.assertEqual(a.results()['arms']['North']['maximum_queue_length'],1)

    def test_small_queue_jitter_does_not_prove_arrival(self):
        a=Analytics(configuration(),1000,1000)
        for time,y in enumerate([200,207,198,205,200,204,201,202]):
            a.update(time,[observation(1,(500,y))])
        self.assertTrue(a.tracks[1].left_censored)
        self.assertIsNone(a.tracks[1].wait_seconds)

    def test_old_boundary_jitter_crossing_is_not_used_as_departure_time(self):
        config=configuration();config['arms']['North']['queue_zone']=[[.4,0],[.6,0],[.6,.42],[.4,.42]]
        config['max_track_gap_seconds']=8  # recovery tolerance must not extend a crossing candidate
        a=Analytics(config,1000,1000)
        for time,y in [(0,100),(1,250),(2,399),(3,401),(4,399),(5,401),(6,399),(7,401),(8,440),(9,700),(10,800)]:
            a.update(time,[observation(1,(500,y))])
        t=a.tracks[1]
        self.assertEqual(t.crossed_at,8)
        self.assertTrue(t.crossing_deferred)
        self.assertIsNotNone(t.wait_seconds)


if __name__=='__main__':
    unittest.main()

"""Measurement contracts, independent from tracker/journey-facing state."""

import unittest
from unittest.mock import patch

from traffic import ARMS, Analytics, Observation
from test_traffic import configuration, observation


def point(arm, distance):
    return {"North": (500, distance), "South": (500, 1000-distance),
            "East": (1000-distance, 500), "West": (distance, 500)}[arm]


class MeasurementFixture(unittest.TestCase):
    def make(self, arm="North", scale=1, config=None):
        a = Analytics(config or configuration(), 1000*scale, 1000*scale)
        def feed(rows):
            for timestamp, distance in rows:
                a.update(timestamp, [] if distance is None else
                         [observation(1, point(arm, distance), scale)])
        return a, feed

    def stopped(self, arm="North", scale=1):
        a, feed = self.make(arm, scale)
        feed([(0,100), (1,250)] + [(t,330) for t in range(2,8)])
        return a, feed


class QueueMeasurementTests(MeasurementFixture):
    def test_all_arms_and_sizes_require_observed_stop_support(self):
        for arm in ARMS:
            for scale in (.5,1,2):
                with self.subTest(arm=arm,scale=scale):
                    a, _ = self.stopped(arm,scale)
                    self.assertEqual(a.measurements.tracks[1].state,"STOPPED")
                    self.assertEqual(a.measurements.tracks[1].start,2)

    def test_boundary_jitter_does_not_split_queue(self):
        for arm in ARMS:
            config=configuration()
            zone={"North":[[.4,0],[.6,0],[.6,.35],[.4,.35]],
                  "South":[[.4,.65],[.6,.65],[.6,1],[.4,1]],
                  "East":[[.65,.4],[1,.4],[1,.6],[.65,.6]],
                  "West":[[0,.4],[.35,.4],[.35,.6],[0,.6]]}[arm]
            config['arms'][arm]['queue_zone']=zone
            a,feed=self.make(arm,config=config)
            feed([(0,100),(1,250)]+[(t,349) for t in range(2,8)]
                 +[(8,351)]+[(t,349) for t in range(9,14)])
            a.finish()
            self.assertEqual(a.measurements.tracks[1].intervals,[[2,13]])

    def test_two_positions_across_long_gap_cannot_confirm_stop(self):
        a,feed=self.make();feed([(0,100),(1,250),(6,250)])
        m=a.measurements.tracks[1]
        self.assertIsNone(m.start)
        self.assertEqual(m.unknown_intervals,[[1,6]])
        self.assertIsNotNone(a.tracks[1].first_stop)  # legacy semantics protected

    def test_long_gap_is_unknown_and_never_filled_as_stopped(self):
        a,feed=self.stopped();feed([(8,None),(9,None),(10,None),(11,None),(12,330),(13,330),(14,330)])
        a.finish();m=a.measurements.tracks[1]
        self.assertEqual(m.intervals,[[2,7],[12,14]])
        self.assertEqual(m.unknown_intervals,[[7,12]])

    def test_supported_short_gap_keeps_history(self):
        a,feed=self.stopped();feed([(7.5,330),(8,330)])
        a.finish();self.assertEqual(a.measurements.tracks[1].intervals,[[2,8]])

    def test_partial_box_does_not_establish_new_stop_or_motion(self):
        a,_=self.stopped()
        a.update(8,[Observation(1,(480,230,520,280))])
        self.assertEqual(a.measurements.tracks[1].state,'UNKNOWN')
        self.assertEqual(a.measurements.tracks[1].intervals,[[2,7]])

    def test_repeated_jitter_does_not_remove_supported_stop(self):
        for arm in ARMS:
            a,feed=self.stopped(arm)
            feed([(7+i/10,330+(-1 if i%2 else 1)*3)for i in range(1,51)])
            a.finish();m=a.measurements.tracks[1]
            self.assertTrue(any(start<=10<end for start,end in m.intervals))
            self.assertEqual(m.state,'STOPPED')

    def test_beyond_boundary_margin_is_a_real_queue_departure(self):
        c=configuration();c['arms']['North']['queue_zone']=[[.4,0],[.6,0],[.6,.35],[.4,.35]]
        a,feed=self.make(config=c)
        feed([(0,100),(1,250)]+[(t,330)for t in range(2,8)]+[(8,380)])
        self.assertEqual(a.measurements.tracks[1].state,'DEPARTED')
        self.assertFalse(a.measurements.tracks[1].member)

    def test_creeping_then_second_stop_has_distinct_stopped_intervals(self):
        for arm in ARMS:
            a,feed=self.stopped(arm)
            feed([(8,345),(9,360),(10,375)]+[(t,375)for t in range(11,16)])
            a.finish();m=a.measurements.tracks[1]
            self.assertGreaterEqual(len(m.intervals),2)
            self.assertFalse(any(start<=9<end for start,end in m.intervals))
            self.assertTrue(any(start<=14<end for start,end in m.intervals))

    def test_first_seen_queued_does_not_invent_earlier_presence(self):
        a,feed=self.make();feed([(t,330)for t in range(20,26)])
        a.finish();m=a.measurements.tracks[1]
        self.assertEqual(m.intervals,[[20,25]])
        self.assertFalse(m.arrival_seen)

    def test_new_canonical_id_never_inherits_measurement_history(self):
        a,_=self.stopped();a.update(8,[observation(2,(500,330))])
        self.assertIsNone(a.measurements.tracks[2].start)
        self.assertEqual(a.measurements.tracks[2].intervals,[])

    def test_clear_departure_and_parked_exclusion(self):
        a,feed=self.stopped();feed([(8,500),(9,700),(10,900)])
        a.finish();self.assertEqual(a.measurements.tracks[1].state,'DEPARTED')
        b,other=self.make();other([(t,330)for t in range(8)]);b.finish()
        result=b.results()['queue_wait_measurements']
        self.assertEqual(result['arms']['North']['maximum_queue_length'],0)
        self.assertEqual(result['arms']['North']['visible_candidate_maximum'],1)

    def test_measurement_layer_cannot_change_legacy_results(self):
        def run(disabled):
            a,feed=self.make()
            rows=[(0,100),(1,250)]+[(t,330)for t in range(2,8)]+[(8,None),(9,330),(10,450),(11,700)]
            if disabled:
                with patch.object(a.measurements,'update'):
                    feed(rows)
            else:
                feed(rows)
            a.finish();result=a.results();result.pop('queue_wait_measurements')
            return result
        self.assertEqual(run(False),run(True))

    def test_gradual_extent_change_does_not_qualify_old_stops_as_new_vehicle(self):
        a,_=self.stopped()
        for ts,height in enumerate([120,144,172,206,247,296,355],8):
            a.update(ts,[Observation(1,(480,330-height,520,330))])
        a.tracks[1].entered_at=15;a.tracks[1].entry_depth=1
        r=a.measurements.results()
        self.assertEqual(r['tracks'][0]['eligibility'],'unresolved_history')
        self.assertEqual(r['arms']['North']['maximum_queue_length'],0)

    def test_exit_perspective_change_does_not_invalidate_prior_queue(self):
        a,feed=self.stopped()
        feed([(8,450),(9,700),(10,900)])
        before=a.measurements.results()['arms']['North']['maximum_queue_length']
        a.update(11,[Observation(1,(495,890,505,900))])
        r=a.measurements.results()
        self.assertEqual(r['arms']['North']['maximum_queue_length'],before)
        self.assertEqual(r['tracks'][0]['eligibility'],'confirmed_through')


class WaitMeasurementTests(MeasurementFixture):
    def completed_wait(self, arm='North', initial=False):
        a,feed=self.make(arm)
        feed(([(0,330),(1,330)]if initial else[(0,100),(1,250)])
             +[(t,330)for t in range(2,10)]
             +[(10,380),(11,450),(12,700),(13,900)])
        a.finish()
        return a

    def test_valid_wait_and_brackets_all_arms(self):
        for arm in ARMS:
            a=self.completed_wait(arm)
            w=a.measurements.results()['tracks'][0]['wait']
            self.assertEqual(w['status'],'valid')
            self.assertEqual(w['first_stop_seconds'],2)
            self.assertAlmostEqual(w['stop_line_crossing_seconds'],10+20/70)
            self.assertAlmostEqual(w['wait_seconds'],8.286)
            self.assertEqual(w['crossing_interval_seconds'],(10,11))
            self.assertEqual(a.measurements.results()['arms'][arm]['wait_sample_count'],1)

    def test_creeping_keeps_original_start(self):
        a,feed=self.stopped()
        feed([(8,345),(9,360),(10,375)]+[(t,375)for t in range(11,16)]
             +[(16,450),(17,700),(18,900)])
        w=a.measurements.results()['tracks'][0]['wait']
        self.assertEqual(w['first_stop_seconds'],2)
        self.assertEqual(w['status'],'valid')
        self.assertGreater(w['wait_seconds'],13)

    def test_unsupported_gap_never_invents_valid_wait(self):
        a,feed=self.make();feed([(0,100),(1,250),(6,250),(7,250),(8,250),(9,450),(10,700)])
        w=a.measurements.results()['tracks'][0]['wait']
        self.assertEqual(w['first_stop_seconds'],6)
        self.assertEqual(w['status'],'left_censored')
        self.assertIsNone(w['wait_seconds'])

    def test_temporary_upstream_loss_keeps_elapsed_wait_but_not_queue_presence(self):
        a,feed=self.stopped();feed([(8,None),(9,None),(10,330),(11,450),(12,700)])
        w=a.measurements.results()['tracks'][0]['wait']
        self.assertEqual(w['first_stop_seconds'],2)
        self.assertEqual(w['status'],'valid')
        self.assertIsNotNone(w['estimated_wait_seconds'])
        self.assertIsNotNone(w['wait_seconds'])
        self.assertFalse(any(start<=9<end for start,end in a.measurements.tracks[1].intervals))

    def test_stop_line_endpoint_margin_is_bounded(self):
        for x,expected in [(610,'valid'),(630,'incomplete')]:
            c=configuration();c['arms']['North'].update(
                zone=[[.4,0],[.65,0],[.65,.39],[.4,.39]],
                queue_zone=[[.4,0],[.65,0],[.65,.39],[.4,.39]],
                stop_line=[[.4,.3],[.6,.3]])
            a=Analytics(c,1000,1000)
            for t,y in [(0,100),(1,200)]+[(t,250)for t in range(2,7)]+[(7,350)]:
                a.update(t,[observation(1,(x,y))])
            w=a.measurements.results()['tracks'][0]['wait']
            self.assertEqual(w['status'],expected)
            if x==610:self.assertEqual(w['crossing_basis'],'bounded_endpoint_crossing')

    def test_crossing_gap_is_not_reported_as_exact(self):
        a,feed=self.stopped();feed([(10,450),(11,700)])
        w=a.measurements.results()['tracks'][0]['wait']
        self.assertEqual(w['crossing_interval_seconds'],(7,10))
        self.assertIn('crossing_observation_gap',w['exclusion_reasons'])
        self.assertIsNone(w['wait_seconds'])

    def test_old_boundary_contact_has_wide_departure_bracket(self):
        c=configuration();c['arms']['North']['stop_line']=[[.4,.32],[.6,.32]]
        a,feed=self.make(config=c)
        feed([(0,100),(1,250)]+[(t,319)for t in range(2,7)]
             +[(7,321),(8,321),(9,321),(10,321),(11,350)])
        w=a.measurements.results()['tracks'][0]['wait']
        self.assertEqual(w['crossing_basis'],'uncertain_boundary_band_departure')
        self.assertEqual(w['crossing_interval_seconds'],(6,11))
        self.assertIsNone(w['wait_seconds'])

    def test_initial_queue_is_left_censored(self):
        w=self.completed_wait(initial=True).measurements.results()['tracks'][0]['wait']
        self.assertEqual(w['status'],'left_censored')
        self.assertIsNone(w['wait_seconds'])

    def test_valid_wait_with_pending_entry_is_preserved_but_not_averaged(self):
        c=configuration();c['arms']['North']['stop_line']=[[.4,.3],[.6,.3]]
        a,feed=self.make(config=c)
        feed([(0,100),(1,200)]+[(t,250)for t in range(2,7)]+[(7,350)])
        r=a.measurements.results();w=r['tracks'][0]['wait']
        self.assertEqual(w['status'],'valid')
        self.assertEqual(r['tracks'][0]['eligibility'],'unresolved')
        self.assertEqual(r['arms']['North']['wait_sample_count'],0)
        self.assertEqual(r['arms']['North']['valid_waits_pending_eligibility'],1)

    def test_exit_loss_does_not_erase_valid_qualified_wait(self):
        a=self.completed_wait();t=a.tracks[1];t.completed_at=t.exit_arm=None
        r=a.measurements.results()
        self.assertEqual(r['arms']['North']['wait_sample_count'],1)

    def test_averages_and_maximum_use_valid_stopped_vehicles_only(self):
        a=self.completed_wait();m=a.measurements.tracks[1]
        from copy import deepcopy
        for key,duration,eligible in [(2,4,True),(3,20,False)]:
            a.tracks[key]=deepcopy(a.tracks[1]);a.tracks[key].track_id=key
            if not eligible:a.tracks[key].entered_at=a.tracks[key].completed_at=None
            clone=deepcopy(m);clone.crossed_at=clone.stop_at+duration
            clone.crossing_interval=(clone.crossed_at,clone.crossed_at)
            a.measurements.tracks[key]=clone
        r=a.measurements.results()['arms']['North']
        self.assertEqual(r['wait_sample_count'],2)
        self.assertEqual(r['average_wait_seconds'],6.143)
        self.assertEqual(r['maximum_wait_seconds'],8.286)
        self.assertEqual(r['valid_waits_pending_eligibility'],1)

    def test_missing_stop_and_missing_line_are_explicit(self):
        a,feed=self.make();feed([(0,100),(1,250),(2,450),(3,700)])
        self.assertIn('stop_not_observed',a.measurements.results()['tracks'][0]['wait']['exclusion_reasons'])
        c=configuration();c['arms']['North']['stop_line']=None
        a,feed=self.make(config=c);feed([(0,100),(1,250)]+[(t,330)for t in range(2,7)])
        self.assertIn('stop_line_not_observable',a.measurements.results()['tracks'][0]['wait']['exclusion_reasons'])

    def test_post_line_only_stop_is_queue_presence_without_wait_sample(self):
        c=configuration();c['arms']['North']['stop_line']=[[.4,.3],[.6,.3]]
        a,feed=self.make(config=c)
        feed([(0,100),(1,250)]+[(t,330)for t in range(2,8)]+[(8,450),(9,700)])
        r=a.measurements.results()
        self.assertTrue(r['tracks'][0]['queue_intervals_seconds'])
        self.assertIsNone(r['tracks'][0]['wait']['first_stop_seconds'])
        self.assertEqual(r['arms']['North']['wait_sample_count'],0)


if __name__ == '__main__':
    unittest.main()

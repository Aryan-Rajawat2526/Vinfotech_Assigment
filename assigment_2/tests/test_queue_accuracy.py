"""Issue 3 regressions. Synthetic checks do not establish video accuracy."""

import unittest
from unittest.mock import patch
import numpy as np

from test_traffic import configuration, observation
from traffic import ARMS, Analytics, Track, inward_crossing
import test_identity_recovery as recovery_fixtures


class QueueAccuracyTests(unittest.TestCase):
    def test_stationary_occlusion_and_box_jitter_preserve_all_four_queues(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                a = Analytics(configuration(), 1000, 1000)
                def point(distance):
                    return {'North': (500, distance), 'South': (500, 1000-distance),
                            'East': (1000-distance, 500), 'West': (distance, 500)}[arm]
                rows = [(0, 100), (1, 250)] + [(t, 330) for t in range(2, 8)]
                rows += [(8, 313), (9, 330)] + [(t, 330) for t in range(10, 15)]
                rows += [(15, 365), (16, 390), (17, 500)]
                for ts, distance in rows:
                    a.update(ts, [observation(1, point(distance))])
                a.finish()
                t = a.tracks[1]
                self.assertTrue(any(start <= 8 < end for start, end in t.queue_intervals))
                self.assertTrue(any(start <= 10 < end for start, end in t.queue_intervals))
                self.assertLessEqual(max(end for _, end in t.queue_intervals), 17)
                self.assertIsNotNone(t.crossed_at)
                # Known geometry: first stop at 2s; line crossing is 1/11 of
                # the 16-17s segment, giving a 14.0909s fully observed wait.
                self.assertEqual(t.first_stop,2)
                self.assertAlmostEqual(t.wait_seconds,14+1/11)
                self.assertEqual(a.results()['arms'][arm]['average_wait_seconds'],14.091)
                self.assertEqual(a.results()['arms'][arm]['maximum_wait_seconds'],14.091)

    def test_partial_box_cannot_prove_departure(self):
        a = Analytics(configuration(), 1000, 1000)
        for ts, y in [(0,100), (1,250)] + [(t,330) for t in range(2,8)]:
            a.update(ts, [observation(1, (500,y))])
        partial = observation(1, (500,280))
        partial.box = (480,230,520,280)
        a.update(8, [partial])
        a.update(9, [observation(1,(500,330))])
        self.assertIsNotNone(a.tracks[1].queue_start)

    def test_edge_clipping_growth_does_not_hide_genuine_departure(self):
        a=Analytics(configuration(),1000,1000)
        for ts,left in [(t,960)for t in range(5)]+[(5,900),(6,840),(7,780),(8,720)]+[(t,720)for t in range(9,14)]:
            box=observation(1,(500,500));box.box=(left,400,1000,500)
            a.update(ts,[box])
        a.finish()
        self.assertFalse(any(x<=6<y for x,y in a.tracks[1].queue_intervals))
        self.assertTrue(any(x<=12<y for x,y in a.tracks[1].queue_intervals))

    def test_brief_quiet_clipped_window_does_not_erase_departure_bracket(self):
        a=Analytics(configuration(),1000,1000)
        for ts,left in [(t,960)for t in range(5)]+[(5,940),(6,925),(7,900),(8,880)]:
            box=observation(1,(500,500));box.box=(left,400,1000,500)
            a.update(ts,[box])
        a.finish()
        self.assertEqual(a.tracks[1].queue_intervals,[[0,5]])

    def after_line(self, stopped_before):
        config = configuration()
        config['arms']['North']['stop_line'] = [[.4,.3],[.6,.3]]
        a = Analytics(config,1000,1000)
        rows = [(0,100),(1,200)]
        rows += [(t,250) for t in range(2,7)] if stopped_before else [(2,250)]
        crossed = rows[-1][0] + 1
        rows += [(t,330) for t in range(crossed,crossed+7)]
        rows += [(crossed+7,500),(crossed+8,700)]
        for ts,y in rows:
            a.update(ts,[observation(1,(500,y))])
        a.finish()
        return a,crossed

    def test_post_line_stop_keeps_queue_presence_without_extending_wait(self):
        a,crossed = self.after_line(True)
        t=a.tracks[1]
        self.assertTrue(any(x<=crossed+4<y for x,y in t.queue_intervals))
        self.assertAlmostEqual(t.wait_seconds,t.crossed_at-t.first_stop)
        self.assertLess(t.crossed_at,crossed+4)
        self.assertFalse(any(x<=crossed+7<y for x,y in t.queue_intervals))

    def test_post_line_only_stop_does_not_create_zero_wait_sample(self):
        a,crossed = self.after_line(False)
        t=a.tracks[1]
        self.assertTrue(t.queue_intervals)
        self.assertIsNone(t.first_stop)
        self.assertIsNone(a.results()['arms']['North']['average_wait_seconds'])

    def test_finite_stop_line_margin_is_bounded(self):
        line=((400,300),(600,300));inside=(500,500)
        self.assertIsNone(inward_crossing((610,250),(610,350),line,inside))
        self.assertIsNotNone(inward_crossing((610,250),(610,350),line,inside,20))
        self.assertIsNone(inward_crossing((630,250),(630,350),line,inside,20))

    def test_stop_line_margin_requires_same_queue_approach(self):
        for in_queue in (False,True):
            config=configuration()
            config['arms']['North']['zone']=[[.4,0],[.65,0],[.65,.39],[.4,.39]]
            if in_queue:
                config['arms']['North']['queue_zone']=config['arms']['North']['zone']
            config['arms']['North']['stop_line']=[[.4,.3],[.6,.3]]
            a=Analytics(config,1000,1000)
            a.update(0,[observation(1,(610,250))])
            a.update(.2,[observation(1,(610,350))])
            self.assertEqual(a.tracks[1].crossed_at is not None,in_queue)

    def crossing_gap(self,seconds):
        a=Analytics(configuration(),1000,1000)
        a.tracks[1]=Track(1,0,63.4,(500,390),(500,100),origin='North',
                          first_stop=50,approach_motion_seen=True)
        a.update(63.4+seconds,[observation(1,(500,450))])
        return a

    def test_one_second_float_boundary_preserves_valid_wait(self):
        a=self.crossing_gap(1)
        self.assertFalse(a.tracks[1].crossing_uncertain)
        self.assertIsNotNone(a.tracks[1].wait_seconds)
        self.assertEqual(a.results()['arms']['North']['wait_sample_count'],1)

    def test_genuinely_uncertain_crossing_has_no_wait_sample(self):
        a=self.crossing_gap(1.2)
        self.assertTrue(a.tracks[1].crossing_uncertain)
        self.assertIsNone(a.tracks[1].wait_seconds)
        self.assertEqual(a.results()['arms']['North']['wait_sample_count'],0)
        self.assertEqual(a.results()['tracks'][0]['incomplete_wait_reason'],
                         'crossing_during_source_gap')

    def test_uncertain_legacy_numeric_wait_is_excluded_defensively(self):
        a=self.crossing_gap(1.2)
        a.tracks[1].wait_seconds=12
        self.assertIsNone(a.results()['arms']['North']['average_wait_seconds'])
        self.assertIsNone(a.results()['arms']['North']['maximum_wait_seconds'])


class QueueOwnershipTests(unittest.TestCase):
    def test_completed_alias_over_queue_is_held_then_clean_owner_recovers(self):
        fixture=recovery_fixtures.IdentityRecoveryTests('runTest');fixture.setUp()
        owners=fixture.observe(0,[(400,600,600,700),(410,650,610,750)],[10,20])
        queued=fixture.history(owners[0],origin='South',first_stop=0)
        fixture.history(owners[1],origin='West',exit_arm='South',completed_at=0)
        held=fixture.observe(.1,[(400,600,600,700),(390,590,610,760)],[10,20])
        self.assertEqual([o.track_id for o in held],[queued.track_id])
        recovered=fixture.observe(.2,[(400,600,600,700)],[20])
        self.assertEqual(recovered[0].track_id,queued.track_id)
        self.assertIs(fixture.analytics.tracks[recovered[0].track_id],queued)

    def test_weak_native_alias_cannot_beat_clean_queued_owner(self):
        fixture=recovery_fixtures.IdentityRecoveryTests('runTest');fixture.setUp()
        histograms=[np.array(x,np.float32).reshape(-1,1)
                    for x in ([1,0],[.38,.62],[.5,.5])]
        with patch('tracking.appearance',side_effect=histograms):
            old=fixture.observe(0,[(700,450,900,550)],[10])[0]
            history=fixture.history(old,origin='North',first_stop=0)
            returned=fixture.observe(.1,[(650,410,850,510),(750,450,950,550)],[10,20])
        self.assertEqual(returned[1].track_id,old.track_id)
        self.assertNotEqual(returned[0].track_id,old.track_id)
        self.assertIs(fixture.analytics.tracks[returned[1].track_id],history)



if __name__=='__main__':
    unittest.main()

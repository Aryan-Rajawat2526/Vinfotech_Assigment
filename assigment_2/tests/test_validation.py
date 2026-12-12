"""The scorer must not award duplicate or wrong-direction manual-label matches."""
import unittest
from validate_mp4 import box_matches, movement_matches, identity_audit, review_checks_passed, main
from unittest.mock import patch

class ValidationTests(unittest.TestCase):
    def test_review_failure_is_not_hidden_by_correct_turns(self):
        result = dict(turning=dict(movements=[dict(passed=True)], unmatched_predictions=[]),
                      identity=dict(shared_ids=[], vehicles=[dict(anchors=3, matched_anchors=3, observed_id_changes=1)]),
                      queue_checks=[dict(lower_bound_satisfied=True)],
                      wait_checks=[dict(passed=True)], boundary_checks=[])
        self.assertFalse(review_checks_passed(result))
        result['identity']['vehicles'][0]['observed_id_changes'] = 0
        self.assertTrue(review_checks_passed(result))
        result['wait_checks'][0]['passed'] = False
        self.assertFalse(review_checks_passed(result))

    def test_cli_returns_failure_for_failed_review_checks(self):
        with patch('validate_mp4.validate', return_value=dict(review_checks_passed=False)):
            self.assertEqual(main(['--results', 'results.json']), 1)
        with patch('validate_mp4.validate', return_value=dict(review_checks_passed=True)):
            self.assertEqual(main(['--results', 'results.json']), 0)

    def test_partial_inventory_does_not_score_unreviewed_vehicles(self):
        result = dict(complete_movement_inventory=False,
                      turning=dict(movements=[dict(passed=True)], unmatched_predictions=[99]),
                      identity=dict(shared_ids=[], vehicles=[dict(anchors=2, matched_anchors=2, observed_id_changes=0)]),
                      queue_checks=[], wait_checks=[], boundary_checks=[])
        self.assertTrue(review_checks_passed(result))
        result['complete_movement_inventory'] = True
        self.assertFalse(review_checks_passed(result))
        result['complete_movement_inventory'] = False
        result['turning']['movements'] = []
        self.assertFalse(review_checks_passed(result))

    def test_one_prediction_cannot_match_two_manual_vehicles(self):
        label=dict(vehicle_id='one', description='car', anchors=[dict(seconds=t, box=[0,0,100,100]) for t in [0,1]])
        track=dict(track_id=1, observations=[[t,[0,0,100,100],'car'] for t in [0,1]])
        self.assertEqual(sum(j>=0 for j in movement_matches([label,label],[track])),1)

    def test_same_direction_and_time_do_not_prove_physical_identity(self):
        label=dict(vehicle_id='one', description='car', anchors=[dict(seconds=t,box=[0,0,100,100]) for t in [0,1]])
        wrong=dict(track_id=1, observations=[[t,[200,200,300,300],'car'] for t in [0,1]])
        late=dict(track_id=2, observations=[[t,[0,0,100,100],'car'] for t in [20,21]])
        self.assertEqual(movement_matches([label],[wrong,late]),[-1])

    def test_identity_is_matched_before_checking_direction_or_type(self):
        label=dict(vehicle_id='one', description='car', entry_arm='North',exit_arm='South',
                   anchors=[dict(seconds=t,box=[0,0,100,100]) for t in [0,1]])
        track=dict(track_id=1,entry_arm='West',exit_arm='East',
                   observations=[[t,[0,0,100,100],'truck'] for t in [0,1]])
        self.assertEqual(movement_matches([label],[track]),[0])

    def test_finished_id_donation_is_exposed(self):
        labels=[dict(vehicle_id=str(i),description='car',anchors=[dict(seconds=t,box=[0,0,100,100]) for t in times])
                for i,times in enumerate([[0,1],[2,3]])]
        track=dict(track_id=8,observations=[[t,[0,0,100,100],'car'] for t in range(4)])
        self.assertEqual(identity_audit(labels,[track])['shared_ids'],
                         [dict(track_id=8,physical_vehicles=['0','1'])])

    def test_duplicate_reference_box_at_same_time_is_rejected(self):
        label=dict(vehicle_id='one',description='car',anchors=[dict(seconds=0,box=[0,0,100,100])]*2)
        with self.assertRaises(ValueError):
            identity_audit([label],[])

    def test_box_matches_are_one_to_one_and_respect_iou(self):
        matched,used=box_matches([[0,0,100,100]],[[0,0,100,100],[1,1,101,101],[200,200,300,300]])
        self.assertEqual(matched,{0})
        self.assertEqual(len(used),1)
        self.assertEqual(box_matches([[0,0,100,100]],[[60,0,160,100]]),(set(),set()))

    def test_empty_predictions_do_not_receive_credit(self):
        self.assertEqual(box_matches([[0,0,100,100]],[]),(set(),set()))
        self.assertEqual(movement_matches([dict(vehicle_id='one',description='car',
                         anchors=[dict(seconds=0,box=[0,0,100,100])])],[]),[-1])

if __name__=='__main__':
    unittest.main()

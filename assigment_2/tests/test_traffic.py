"""Known trajectories test analytics; these are not detector-accuracy measurements."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from analyze_traffic import input_qualification, validate_recording_source
from traffic import ARMS, Analytics, Observation, inward_crossing, load_config
from video import annotate, sample_frames, frame_events, VideoEncoder

ROOT = Path(__file__).resolve().parents[1]


def configuration():
    config = json.loads((ROOT / "intersection.json").read_text())
    config["intersection"] = [[.4, .4], [.6, .4], [.6, .6], [.4, .6]]
    geometry = {
        "North": ([[.4, 0], [.6, 0], [.6, .39], [.4, .39]], [[.4, .4], [.6, .4]]),
        "South": ([[.4, .61], [.6, .61], [.6, 1], [.4, 1]], [[.4, .6], [.6, .6]]),
        "East": ([[.61, .4], [1, .4], [1, .6], [.61, .6]], [[.6, .4], [.6, .6]]),
        "West": ([[0, .4], [.39, .4], [.39, .6], [0, .6]], [[.4, .4], [.4, .6]]),
    }
    for arm, (zone, line) in geometry.items():
        config["arms"][arm].update(zone=zone, queue_zone=zone, stop_line=line, gate=line, queue_view_complete=True)
    return config


def observation(track_id, point, scale=1):
    x, y = (v * scale for v in point)
    return Observation(track_id, (x - 20 * scale, y - 100 * scale, x + 20 * scale, y), "car")


def trip(analytics, entry="North", exit_arm="South", track_id=1, offset=0, scale=1):
    outside = {"North": (500, 100), "South": (500, 900), "East": (900, 500), "West": (100, 500)}
    near = {"North": (500, 300), "South": (500, 700), "East": (700, 500), "West": (300, 500)}
    for time, point in [(0, outside[entry]), (.1, near[entry]), (.2, (500, 500)),
                        (.3, near[exit_arm]), (.6, outside[exit_arm]), (.8, outside[exit_arm])]:
        analytics.update(offset + time, [observation(track_id, point, scale)])


class TrajectoryTests(unittest.TestCase):
    def test_all_sixteen_entry_exit_pairs_including_uturns(self):
        for entry in ARMS:
            for exit_arm in ARMS:
                with self.subTest(entry=entry, exit=exit_arm):
                    analytics = Analytics(configuration(), 1000, 1000)
                    trip(analytics, entry, exit_arm)
                    result = analytics.results()
                    self.assertEqual(result["entry_counts"][entry], 1)
                    self.assertEqual(result["turning_matrix"][ARMS.index(entry)][ARMS.index(exit_arm)], 1)
                    self.assertEqual(sum(map(sum, result["turning_matrix"])), 1)

    def test_repeated_exit_observations_do_not_duplicate_counts(self):
        analytics = Analytics(configuration(), 1000, 1000)
        trip(analytics)
        for time in [1, 1.1, 1.2]:
            analytics.update(time, [observation(1, (500, 950))])
        self.assertEqual(analytics.results()["counted_vehicles"], 1)

    def test_parked_and_nontraversing_vehicles_are_excluded(self):
        analytics = Analytics(configuration(), 1000, 1000)
        for time in range(8):
            analytics.update(time, [observation(1, (500, 200))])
        analytics.finish()
        result = analytics.results()
        self.assertEqual(result["counted_vehicles"], 0)
        self.assertEqual(result["arms"]["North"]["maximum_queue_length"], 0)
        self.assertEqual(result["arms"]["North"]["unresolved_queued_tracks"], 1)

    def test_stationary_box_jitter_at_zone_boundary_is_not_a_uturn(self):
        analytics = Analytics(configuration(), 1000, 1000)
        for timestamp, y in [(0, 390), (.1, 405), (.2, 390), (.5, 390)]:
            analytics.update(timestamp, [observation(1, (500, y))])
        self.assertEqual(analytics.results()["counted_vehicles"], 0)

    def test_real_turn_can_follow_the_edge_of_the_intersection(self):
        analytics = Analytics(configuration(), 1000, 1000)
        points = [(0, (100, 580)), (.1, (300, 580)), (.2, (450, 595)),
                  (.3, (550, 650)), (.6, (550, 750))]
        for timestamp, point in points:
            analytics.update(timestamp, [observation(1, point)])
        self.assertEqual(analytics.results()["turning_matrix"][3][1], 1)

    def test_first_seen_inside_intersection_has_unknown_entry(self):
        analytics = Analytics(configuration(), 1000, 1000)
        for time, point in [(0, (500, 500)), (.1, (500, 700)), (.5, (500, 900))]:
            analytics.update(time, [observation(1, point)])
        self.assertEqual(analytics.results()["counted_vehicles"], 0)
        self.assertIsNone(analytics.tracks[1].origin)

    def test_intersection_takes_priority_over_accidental_zone_overlap(self):
        config = configuration()
        config["arms"]["North"]["zone"] = [[.4, 0], [.6, 0], [.6, .55], [.4, .55]]
        analytics = Analytics(config, 1000, 1000)
        analytics.update(0, [observation(1, (500, 500))])
        self.assertIsNone(analytics.tracks[1].origin)

    def test_long_tracking_gap_does_not_join_unobserved_journeys(self):
        analytics = Analytics(configuration(), 1000, 1000)
        analytics.update(0, [observation(1, (500, 100))])
        gap = analytics.config["max_track_gap_seconds"] + 1
        analytics.update(gap, [observation(1, (500, 500))])
        analytics.update(gap + .1, [observation(1, (500, 700))])
        analytics.update(gap + .5, [observation(1, (500, 900))])
        self.assertEqual(analytics.results()["counted_vehicles"], 0)
        self.assertEqual(analytics.tracks[1].invalid_reason, "tracking_gap")

    def test_duplicate_ids_and_backwards_timestamps_are_rejected(self):
        analytics = Analytics(configuration(), 1000, 1000)
        with self.assertRaises(ValueError):
            analytics.update(0, [observation(1, (500, 100))] * 2)
        with self.assertRaises(ValueError):
            analytics.update(0, [])

    def test_resolution_scaling_preserves_counts_and_waits(self):
        results = []
        for scale in [1, 2]:
            analytics = Analytics(configuration(), 1000 * scale, 1000 * scale)
            trip(analytics, scale=scale)
            result = analytics.results()
            for track in result["tracks"]:
                for sample in track["observations"]:
                    sample[1] = [value / scale for value in sample[1]]
            results.append(result)
        self.assertEqual(results[0], results[1])


class QueueWaitTests(unittest.TestCase):
    def waiting_trip(self, initial_stop=False, tracks=1):
        analytics = Analytics(configuration(), 1000, 1000)
        positions = [(0, 330 if initial_stop else 100), (1, 330 if initial_stop else 250), (2, 330)]
        positions += [(t, 330) for t in range(3, 10)]
        positions += [(10, 400), (11, 500), (12, 650), (13, 700)]
        for time, y in positions:
            analytics.update(time, [observation(i + 1, (470 + i * 60, y)) for i in range(tracks)])
        analytics.finish()
        return analytics

    def test_wait_runs_from_first_stop_to_stop_line_not_just_stationary_time(self):
        analytics = self.waiting_trip()
        result = analytics.results()
        self.assertEqual(analytics.tracks[1].first_stop, 2)
        self.assertEqual(analytics.tracks[1].crossed_at, 10)
        self.assertEqual(result["arms"]["North"]["average_wait_seconds"], 8)
        self.assertEqual(result["arms"]["North"]["maximum_wait_seconds"], 8)
        self.assertEqual(result["arms"]["North"]["maximum_queue_length"], 1)

    def test_two_simultaneously_queued_vehicles_count_as_two(self):
        analytics = self.waiting_trip(tracks=2)
        self.assertEqual(analytics.results()["arms"]["North"]["maximum_queue_length"], 2)

    def test_already_stopped_at_first_observation_is_censored_not_zero(self):
        analytics = self.waiting_trip(initial_stop=True)
        result = analytics.results()
        self.assertEqual(result["counted_vehicles"], 1)
        self.assertIsNone(result["arms"]["North"]["average_wait_seconds"])
        self.assertEqual(result["arms"]["North"]["incomplete_wait_count"], 1)
        self.assertEqual(result["arms"]["North"]["maximum_queue_length"], 1)

    def test_missing_stop_line_produces_unavailable_wait(self):
        config = configuration()
        config["arms"]["East"]["stop_line"] = None
        analytics = Analytics(config, 1000, 1000)
        trip(analytics, "East", "West")
        result = analytics.results()
        self.assertEqual(result["counted_vehicles"], 1)
        self.assertIsNone(result["arms"]["East"]["maximum_wait_seconds"])
        self.assertEqual(result["tracks"][0]["incomplete_wait_reason"], "stop_line_not_observable")

    def test_never_stopped_vehicles_are_excluded_from_queue_wait_average(self):
        analytics = Analytics(configuration(), 1000, 1000)
        trip(analytics)
        self.assertEqual(analytics.tracks[1].wait_seconds, 0)
        self.assertIsNone(analytics.results()["arms"]["North"]["average_wait_seconds"])
        self.assertEqual(analytics.results()["arms"]["North"]["wait_sample_count"], 0)

    def test_adjacent_queue_intervals_do_not_overlap(self):
        from types import SimpleNamespace
        tracks = [SimpleNamespace(queue_intervals=[[0, 2]]), SimpleNamespace(queue_intervals=[[2, 4]])]
        self.assertEqual(Analytics.maximum_queue(tracks), 1)


class VideoAndConfigTests(unittest.TestCase):
    def test_encoder_preserves_frame_order_and_drains_before_release(self):
        from types import SimpleNamespace
        frames=[];released=[]
        sink=SimpleNamespace(write=frames.append,release=lambda:released.append(True))
        encoder=VideoEncoder(sink)
        for i in range(20):encoder.write(i)
        encoder.release()
        self.assertEqual(frames,list(range(20)))
        self.assertEqual(released,[True])
        encoder.release()
        self.assertEqual(released,[True])

    def test_encoder_failure_is_reported_and_writer_is_released(self):
        from types import SimpleNamespace
        released=[]
        def fail(frame):raise OSError('encoder failure')
        encoder=VideoEncoder(SimpleNamespace(write=fail,release=lambda:released.append(True)))
        encoder.write(0)
        with self.assertRaisesRegex(OSError,'encoder failure'):encoder.release()
        self.assertEqual(released,[True])

    def test_native_render_clock_keeps_every_source_picture(self):
        frames=[(i/30,i) for i in range(12)]
        events=list(frame_events(frames,15,30))
        self.assertEqual([f for t,f,a,fresh,r in events if r],list(range(12)))
        self.assertEqual([f for t,f,a,fresh,r in events if a],list(range(0,12,2)))
        self.assertTrue(all(fresh for t,f,a,fresh,r in events if a))

    def test_output_fps_does_not_change_analysis_observations(self):
        frames=[(0,0),(.1,1),(.5,2),(.6,3)]
        expected=[(t,f,fresh) for t,f,a,fresh,r in frame_events(frames,10,10) if a]
        for fps in (15,29.583,30,7):
            actual=[(t,f,fresh) for t,f,a,fresh,r in frame_events(frames,10,fps) if a]
            self.assertEqual(actual,expected)

    def test_recording_specific_configuration_rejects_another_video(self):
        config = configuration()
        # Explicitly bound legacy/custom metadata must still reject a mismatch.
        config["recording"]["source_file"] = 'bound-recording.mp4'
        validate_recording_source(config, Path(config["recording"]["source_file"]))
        with self.assertRaisesRegex(ValueError, "Select this recording's configuration"):
            validate_recording_source(config, Path('Screencast from 2026-12-10 20-26-27.webm'))

    def test_full_recording_configuration_does_not_apply_old_cutoff(self):
        config = configuration()
        config["recording"]["fixed_view_until_seconds"] = None
        result = input_qualification(config, 800)
        self.assertEqual(result["reviewed_fixed_view_duration_seconds"], 800)
        self.assertTrue(result["duration_10_to_15_minutes"])

    def test_daylight_configuration_uses_its_own_reviewed_window(self):
        config = load_config(ROOT / 'intersection.json',
                             video_path=Path('screencast-from-2026-12-10-20-26-27.mp4'))
        validate_recording_source(config, Path('screencast-from-2026-12-10-20-26-27.mp4'))
        result = input_qualification(config, 698.333)
        self.assertEqual(result['reviewed_fixed_view_duration_seconds'], 698.333)
        self.assertTrue(result['daylight_confirmed'])
        self.assertEqual(result['verified_full_signal_cycles'], 3)
        self.assertTrue(result['meets_recording_requirements'])

    def test_cli_rejects_wrong_recording_config_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / 'different.webm'
            video.write_bytes(b'')
            output = Path(directory) / 'output'
            config = configuration()
            config['recording']['source_file'] = 'bound-recording.mp4'
            config_path = Path(directory) / 'bound.json'
            config_path.write_text(json.dumps(config))
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'analyze_traffic.py'),
                                     '--video', str(video), '--config', str(config_path), '--output', str(output)],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Select this recording's configuration", result.stderr)
            self.assertFalse(output.exists())

    def test_variable_timestamps_preserve_duration_and_do_not_repeat_inferences(self):
        samples = list(sample_frames([(0, 0), (.1, 1), (.5, 2), (.6, 3)], 10))
        self.assertEqual(len(samples), 7)
        self.assertEqual([s[1] for s in samples], [0, 1, 1, 1, 1, 2, 3])
        self.assertEqual(sum(not s[2] for s in samples), 3)
        self.assertEqual(samples[-1][0], .6)

    def test_empty_and_non_increasing_video_timestamps_are_rejected(self):
        for frames in [[], [(0, 0), (0, 1)], [(1, 0), (.5, 1)], [(float('nan'), 0)]]:
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                list(sample_frames(frames, 10))

    def test_annotations_have_even_dimensions_and_preserve_source_area(self):
        for size in [(1000, 1000), (1001, 1001)]:
            frame = np.zeros((*size, 3), np.uint8)
            analytics = Analytics(configuration(), size[1], size[0])
            marked = annotate(frame, 0, [], analytics, True)
            self.assertEqual(marked.shape[0] % 2, 0)
            self.assertEqual(marked.shape[1] % 2, 0)
            self.assertGreater(marked.shape[0], frame.shape[0])

    def test_changed_view_is_not_marked_with_stale_zones(self):
        frame = np.zeros((1000, 1000, 3), np.uint8)
        analytics = Analytics(configuration(), 1000, 1000)
        marked = annotate(frame, 106, [], analytics, True, usable=False)
        self.assertTrue(np.array_equal(marked[:1000], frame))

    def test_configuration_rejects_out_of_frame_geometry(self):
        config = configuration()
        config["arms"]["North"]["zone"][0][0] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_recording_requirements_are_checked_separately_from_processing(self):
        config = configuration()
        self.assertFalse(input_qualification(config, 108)["meets_recording_requirements"])
        config["recording"] = {"daylight": True, "verified_cycle_boundaries_seconds": [0, 100, 200, 300]}
        self.assertTrue(input_qualification(config, 600)["meets_recording_requirements"])
        with self.assertRaises(ValueError):
            input_qualification(config, 200)

    def test_missing_video_returns_clear_error_without_generating_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'output'
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'analyze_traffic.py'),
                                     '--video', str(Path(directory) / 'missing.webm'), '--output', str(output)],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIn('Video does not exist', result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

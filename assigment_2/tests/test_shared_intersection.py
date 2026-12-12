"""Shared camera geometry with recording-specific compliance metadata."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_traffic
from analyze_traffic import input_qualification, validate_recording_source
from settings import ROOT, read_environment
from traffic import load_config


CONFIG = ROOT / 'intersection.json'
SHORT = Path('screencast-from-2026-12-10-20-26-27_short.mp4')
FULL = Path('screencast-from-2026-12-10-20-26-27.mp4')


class SharedIntersectionTests(unittest.TestCase):
    def test_only_one_intersection_configuration_exists(self):
        self.assertEqual(sorted(ROOT.glob('intersection*.json')), [CONFIG])

    def test_recordings_share_all_geometry_and_processing_settings(self):
        configs = [load_config(CONFIG, video_path=p) for p in
                   [SHORT, FULL, Path('new-recording.webm')]]
        common = [{k:v for k,v in c.items() if k != 'recording'} for c in configs]
        self.assertEqual(common[0], common[1])
        self.assertEqual(common[0], common[2])

    def test_known_full_recording_keeps_its_three_verified_cycles(self):
        config = load_config(CONFIG, video_path=FULL)
        validate_recording_source(config, FULL)
        result = input_qualification(config, 698.333)
        self.assertTrue(result['meets_recording_requirements'])
        self.assertEqual(result['verified_full_signal_cycles'], 3)

    def test_short_recording_does_not_inherit_full_recording_cycles(self):
        config = load_config(CONFIG, video_path=SHORT)
        self.assertEqual(config['recording']['verified_cycle_boundaries_seconds'], [])
        self.assertFalse(input_qualification(config, 99.733)['meets_recording_requirements'])

    def test_new_filename_is_accepted_without_invented_review_metadata(self):
        load_config(CONFIG, video_path=FULL)
        path = Path('different-folder/new-clip.mp4')
        config = load_config(CONFIG, video_path=path)
        validate_recording_source(config, path)
        self.assertIsNone(config['recording']['daylight'])
        self.assertEqual(config['recording']['verified_cycle_boundaries_seconds'], [])
        self.assertFalse(input_qualification(config, 698.333)['meets_recording_requirements'])

    def test_profile_selection_does_not_modify_shared_file(self):
        before = CONFIG.read_bytes()
        load_config(CONFIG, video_path=FULL)
        load_config(CONFIG, video_path=SHORT)
        self.assertEqual(CONFIG.read_bytes(), before)
        self.assertEqual(read_environment(ROOT / '.env.example')['TRAFFIC_CONFIG'], 'intersection.json')

    def test_new_filename_reaches_decoder_without_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / 'new-clip.mp4'
            video.write_bytes(b'')
            output = Path(directory) / 'output'
            with patch('analyze_traffic.Video', side_effect=ValueError('decoder reached')) as decoder:
                with self.assertRaisesRegex(ValueError, 'decoder reached'):
                    analyze_traffic.run(video, CONFIG, output)
            decoder.assert_called_once_with(video)
            self.assertFalse(output.exists())

    def test_malformed_recording_profiles_are_rejected(self):
        config = json.loads(CONFIG.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            for bad in [[], {'clip.mp4': []}]:
                config['recordings'] = bad
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, 'recordings must map'):
                    load_config(path, video_path=SHORT)


if __name__ == '__main__':
    unittest.main()

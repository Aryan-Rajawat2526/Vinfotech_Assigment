"""Runtime environment settings are typed, validated and independent of CWD."""

from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import analyze_traffic
from settings import ROOT, environment_path, read_environment
from traffic import load_config


class EnvironmentTests(unittest.TestCase):
    def test_shell_environment_overrides_env_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '.env'
            path.write_text('TRAFFIC_ANALYSIS_FPS=15\nTRAFFIC_MODEL="a model.pt"\n')
            with patch.dict(os.environ, {'TRAFFIC_ANALYSIS_FPS': '20'}, clear=True):
                values = read_environment(path)
            self.assertEqual(values['TRAFFIC_ANALYSIS_FPS'], '20')
            self.assertEqual(values['TRAFFIC_MODEL'], 'a model.pt')

    def test_missing_env_uses_scene_values(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            env = read_environment(Path(directory) / 'absent.env')
        self.assertEqual(load_config(ROOT / 'intersection.json', environment=env)['analysis_fps'], 10)

    def test_example_sets_fifteen_fps(self):
        with patch.dict(os.environ, {}, clear=True):
            env = read_environment(ROOT / '.env.example')
            config = load_config(ROOT / 'intersection.json', environment=env)
            self.assertEqual(config['analysis_fps'], 15)
            self.assertIs(config['tracker']['fuse_score'], False)
            self.assertEqual(config['vehicle_classes'], [1, 2, 3, 5, 7])

    def test_environment_paths_are_project_relative(self):
        with tempfile.TemporaryDirectory() as directory, patch('os.getcwd', return_value=directory):
            self.assertEqual(environment_path({'TRAFFIC_OUTPUT': 'outputs/test'}, 'TRAFFIC_OUTPUT'), ROOT / 'outputs/test')

    def test_invalid_runtime_values_fail_before_inspection(self):
        for key, value in [('ANALYSIS_FPS', 'abc'), ('ANALYSIS_FPS', 'nan'),
                           ('ANALYSIS_FPS', '0'), ('OUTPUT_FPS', '0'), ('OUTPUT_FPS','nan'), ('OUTPUT_WIDTH', '-2'),
                           ('CONFIDENCE', '.9'), ('TRACKER_FUSE_SCORE', 'yes'),
                           ('VEHICLE_CLASSES', '["car"]'), ('TRACKER_TRACK_BUFFER_SECONDS', '-1')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                load_config(ROOT / 'intersection.json', environment={'TRAFFIC_' + key: value})

    def test_main_uses_environment_defaults_and_explicit_cli_overrides(self):
        env = {'TRAFFIC_VIDEO': '../video.mp4', 'TRAFFIC_CONFIG': 'scene.json', 'TRAFFIC_OUTPUT': 'outputs/check'}
        with patch('analyze_traffic.read_environment', return_value=env), patch('analyze_traffic.run') as run:
            self.assertEqual(analyze_traffic.main([]), 0)
            run.assert_called_once_with(ROOT / '../video.mp4', ROOT / 'scene.json', ROOT / 'outputs/check')
        with patch('analyze_traffic.read_environment', return_value=env), patch('analyze_traffic.run') as run:
            self.assertEqual(analyze_traffic.main(['--video', 'explicit.mp4', '--config', 'explicit.json', '--output', 'explicit-output']), 0)
            run.assert_called_once_with(Path('explicit.mp4'), Path('explicit.json'), Path('explicit-output'))


if __name__ == '__main__':
    unittest.main()

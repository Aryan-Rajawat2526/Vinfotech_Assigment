"""Configuration precedence, validation, isolation, and actual CLI behaviour."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from assembly.config import ROOT, Settings, load_settings
from test_inspection import DATA, FIXTURE_DATA


class ConfigurationTests(unittest.TestCase):
    def test_example_preserves_defaults(self):
        settings = load_settings(ROOT / ".env.example", environ={})
        expected = Settings()
        self.assertEqual(settings.reference_dir.resolve(), expected.reference_dir.resolve())
        self.assertEqual(settings.output_dir, expected.output_dir)
        for name in Settings.__dataclass_fields__:
            if not name.endswith("_dir"):
                self.assertEqual(getattr(settings, name), getattr(expected, name))

    def test_environment_overrides_file_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            content = 'ASSEMBLY_FASTENER_TOLERANCE_PX=11\nASSEMBLY_OUTPUT_DIR="outputs/a folder" # comment\n'
            path.write_text(content)
            settings = load_settings(path, environ={"ASSEMBLY_FASTENER_TOLERANCE_PX": "12"})
            self.assertEqual(settings.fastener_tolerance_px, 12)
            self.assertEqual(settings.output_dir, ROOT / "outputs/a folder")
            self.assertEqual(path.read_text(), content)

    def test_invalid_values_fail_before_inspection(self):
        invalid = ["ASSEMBLY_SEARCH_RADIUS_PX=0", "ASSEMBLY_SEARCH_RADIUS_PX=129",
                   "ASSEMBLY_WASHER_SEARCH_RADIUS_PX=31", "ASSEMBLY_POSITION_TOLERANCE_PX=33",
                   "ASSEMBLY_OPENCV_THREADS=-1", "ASSEMBLY_OPENCV_THREADS=1.5",
                   "ASSEMBLY_MIN_SHARPNESS=nan", "ASSEMBLY_MIN_CONTRAST=inf",
                   "ASSEMBLY_MIN_CONTRAST=0", 'ASSEMBLY_REFERENCE_DIR=""',
                   "UNKNOWN_SETTING=10", "ASSEMBLY_OUTPUT_DIR=unquoted path",
                   "ASSEMBLY_SEARCH_RADIUS_PX=32\nASSEMBLY_SEARCH_RADIUS_PX=40"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            for content in invalid:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        load_settings(path, environ={})

    def test_explicit_missing_env_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "does not exist"):
                load_settings(Path(directory) / "missing.env", environ={})

    def run_cli(self, *args, cwd=None):
        return subprocess.run([sys.executable, str(ROOT / "inspect_assembly.py"), *map(str, args)],
                              cwd=cwd, capture_output=True, text=True, timeout=30)

    def test_cli_paths_override_env_and_tolerance_is_applied(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            env = path / ".env"
            env.write_text('ASSEMBLY_REFERENCE_DIR="missing references"\n'
                           'ASSEMBLY_OUTPUT_DIR=unused\nASSEMBLY_FASTENER_TOLERANCE_PX=28\n')
            output = path / "reports"
            result = self.run_cli("--image", FIXTURE_DATA / "test_images/test_29.png", "--env-file", env,
                                  "--references", DATA / "reference_good", "--output", output)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            with (output / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            # Only this temporary test profile accepts the displaced bolt;
            # the washer still fails its unchanged 8px position tolerance.
            self.assertEqual(rows[0]["faults"], "Corner washer: top_left: misplaced")
            self.assertTrue((output / rows[0]["annotation"]).is_file())
            self.assertFalse(list(output.glob("*.json")))

    def test_quality_threshold_applies_during_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            env = path / ".env"
            env.write_text("ASSEMBLY_MIN_CONTRAST=100000\n")
            result = self.run_cli("--image", DATA / "test_images/test_02.png", "--env-file", env,
                                  "--output", path / "reports")
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("Invalid reference", result.stderr)
            self.assertIn("lacks contrast", result.stderr)
            self.assertFalse((path / "reports").exists())

    def test_unrelated_cwd_env_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / ".env").write_text("THIS_IS_AN_UNRELATED_PROJECT=1\n")
            result = self.run_cli("--image", DATA / "test_images/test_02.png",
                                  "--output", path / "reports", cwd=path)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cli_configuration_error_is_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            env = path / ".env"
            env.write_text("ASSEMBLY_MIN_CONTRAST=nan\n")
            result = self.run_cli("--image", DATA / "test_images/test_02.png", "--env-file", env,
                                  "--output", path / "reports")
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse((path / "reports").exists())


if __name__ == "__main__":
    unittest.main()

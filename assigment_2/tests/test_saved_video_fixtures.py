"""Freshness metadata tests; temporary files contain no traffic ground truth."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import saved_video_fixtures


class SavedVideoFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        names = ("analyze_traffic.py", "tracking.py", "traffic.py",
                 "measurements.py", "settings.py", "video.py")
        for name in names:
            (self.root / name).write_text("original application source")
        self.result = self.root / "tests/fixtures/saved_video/after_prefix/results.json"
        self.result.parent.mkdir(parents=True)
        self.result.write_text("{}")
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = dict(algorithm_sha256={name: digest(self.root/name) for name in names},
                        reports={"after_prefix": dict(results_sha256=digest(self.result))})
        (self.result.parent.parent / "manifest.json").write_text(json.dumps(manifest))
        self.patch = patch.object(saved_video_fixtures, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_matching_content_is_current_despite_checkout_timestamps(self):
        os.utime(self.result, (1, 1))
        self.assertTrue(saved_video_fixtures.current(self.result))

    def test_changed_application_source_invalidates_saved_evidence(self):
        (self.root / "traffic.py").write_text("changed application source")
        self.assertFalse(saved_video_fixtures.current(self.result))

    def test_changed_report_invalidates_saved_evidence(self):
        self.result.write_text('{"changed":true}')
        self.assertFalse(saved_video_fixtures.current(self.result))

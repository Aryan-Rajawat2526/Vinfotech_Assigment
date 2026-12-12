"""Check saved evidence by content; Git checkouts do not preserve file mtimes."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def current(path):
    if not path.is_file():
        return False
    manifest = path.parent.parent / "manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text())
            expected = data["reports"][path.parent.name]["results_sha256"]
            return (hashlib.sha256(path.read_bytes()).hexdigest() == expected
                    and all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value
                            for name, value in data["algorithm_sha256"].items())
                    and set(data["algorithm_sha256"]) == {
                        "analyze_traffic.py", "tracking.py", "traffic.py",
                        "measurements.py", "settings.py", "video.py"})
        except (OSError, ValueError, KeyError, TypeError):
            return False
    if path.is_relative_to(ROOT / "tests/fixtures"):
        return False
    # Preserve the existing freshness policy for older external replay reports.
    return path.stat().st_mtime >= max((ROOT / name).stat().st_mtime
                                      for name in ("tracking.py", "traffic.py"))

"""Station settings; fixed assembly geometry and detection features stay in code."""

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import shlex
from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCES = ROOT / "data" / "reference_good"


@dataclass(frozen=True)
class Settings:
    reference_dir: Path = DEFAULT_REFERENCES
    output_dir: Path = ROOT / "outputs/test"
    opencv_threads: int = 1
    search_radius_px: int = 32
    washer_search_radius_px: int = 40
    position_tolerance_px: int = 8
    fastener_tolerance_px: int = 10
    occluded_screw_tolerance_px: int = 18
    min_sharpness: float = 2.0
    min_contrast: float = 35.0

    def __post_init__(self):
        for name, upper in [("opencv_threads", 64), ("search_radius_px", 128),
                            ("washer_search_radius_px", 128),
                            ("position_tolerance_px", self.search_radius_px),
                            ("fastener_tolerance_px", self.search_radius_px),
                            ("occluded_screw_tolerance_px", self.search_radius_px)]:
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"ASSEMBLY_{name.upper()} must be an integer from 1 to {upper}")
        if self.washer_search_radius_px < self.search_radius_px:
            raise ValueError("ASSEMBLY_WASHER_SEARCH_RADIUS_PX must be at least ASSEMBLY_SEARCH_RADIUS_PX")
        for name in ("min_sharpness", "min_contrast"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"ASSEMBLY_{name.upper()} must be a finite positive number")

    def to_dict(self) -> dict:
        return {name: str(value) if isinstance(value, Path) else value
                for name, value in asdict(self).items()}


ENV_NAMES = {"ASSEMBLY_" + name.upper(): name for name in Settings.__dataclass_fields__}
PATH_FIELDS = {"reference_dir", "output_dir"}
FLOAT_FIELDS = {"min_sharpness", "min_contrast"}


def load_settings(env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> Settings:
    """Load defaults < dedicated .env < process environment, without shell execution.

    CLI path arguments override these settings in inspect_assembly.py. Paths in
    .env/process variables are relative to the code folder, independent of cwd.
    The supported .env format is one KEY=value per line, with optional quotes
    and # comments. Expansion, multiline values and shell commands are not used.
    """
    path = ROOT / ".env" if env_file is None else env_file
    values = {}
    if path.exists():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, raw = line.partition("=")
            name = name.strip()
            if not separator or name not in ENV_NAMES:
                raise ValueError(f"Invalid or unknown configuration key at {path.name}:{number}")
            if name in values:
                raise ValueError(f"Duplicate configuration key {name}")
            try:
                tokens = shlex.split(raw, comments=True)
            except ValueError as error:
                raise ValueError(f"Invalid quoting for {name}") from error
            if len(tokens) != 1:
                raise ValueError(f"{name} requires one value; quote paths containing spaces")
            values[name] = tokens[0]
    elif env_file is not None:
        raise ValueError(f"Configuration file does not exist: {path}")
    environment = os.environ if environ is None else environ
    values.update({name: environment[name] for name in ENV_NAMES if name in environment})
    parsed = {}
    for name, value in values.items():
        field = ENV_NAMES[name]
        try:
            if field in PATH_FIELDS:
                if not value.strip():
                    raise ValueError("empty path")
                candidate = Path(value).expanduser()
                parsed[field] = candidate if candidate.is_absolute() else ROOT / candidate
            else:
                parsed[field] = float(value) if field in FLOAT_FIELDS else int(value)
        except ValueError as error:
            raise ValueError(f"Invalid value for {name}") from error
    return Settings(**parsed)

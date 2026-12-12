"""Project-local .env settings; shell variables take precedence."""

import json
import math
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent


def read_environment(path=None):
    return {**dotenv_values(path or ROOT / '.env', interpolate=False), **os.environ}


def environment_path(environment, name, default=None):
    value = environment.get(name)
    if value is None:
        return default
    if not value.strip():
        raise ValueError(f'{name} must not be empty')
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def apply_runtime_settings(config, environment):
    # Geometry and recording metadata remain in the selected scene JSON.
    groups = [
        (config, 'TRAFFIC_', {
            'model': str, 'analysis_fps': float, 'output_fps': float, 'image_size': int,
            'confidence': float, 'iou': float, 'torch_threads': int,
            'output_width': int, 'vehicle_classes': json.loads,
            'motion_window_seconds': float, 'stationary_height_per_second': float,
            'stop_confirm_seconds': float, 'exit_confirm_seconds': float,
            'max_track_gap_seconds': float,
        }),
        (config['tracker'], 'TRAFFIC_TRACKER_', {
            'track_high_thresh': float, 'track_low_thresh': float,
            'new_track_thresh': float, 'track_buffer_seconds': float,
            'match_thresh': float, 'fuse_score': json.loads,
        }),
    ]
    for target, prefix, fields in groups:
        for key, convert in fields.items():
            name = prefix + key.upper()
            if name not in environment:
                continue
            try:
                value = convert(environment[name])
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError('must be finite')
                if key == 'model' and not value.strip():
                    raise ValueError('must not be empty')
                if key == 'fuse_score' and type(value) is not bool:
                    raise ValueError('use true or false')
                if key == 'vehicle_classes' and (not isinstance(value, list) or not value
                        or any(type(item) is not int or item < 0 for item in value)):
                    raise ValueError('use a nonempty JSON list of nonnegative class IDs')
            except (TypeError, ValueError) as error:
                raise ValueError(f'Invalid {name}: {error}') from None
            target[key] = value

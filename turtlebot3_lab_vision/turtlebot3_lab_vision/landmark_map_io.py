"""Read and validate saved Lab-Vision landmark files."""
import json
import math
from pathlib import Path

import yaml


def load_landmarks(path, map_frame, map_file=''):
    """Load and validate a landmark document saved by Lab-Vision."""
    path = Path(path).expanduser()
    try:
        contents = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise OSError(f'cannot read landmark file {path}: {exc}') from exc

    try:
        document = (yaml.safe_load(contents) if path.suffix.lower() in ('.yaml', '.yml')
                    else json.loads(contents))
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ValueError(f'invalid landmark file {path}: {exc}') from exc

    if not isinstance(document, dict):
        raise ValueError('landmark file must contain a mapping')
    if document.get('frame') != map_frame:
        raise ValueError(
            f'landmark frame {document.get("frame")!r} does not match map frame '
            f'{map_frame!r}')
    if document.get('landmarks_available') is False:
        raise ValueError('the map was saved without a running Lab-Vision node')
    landmarks = document.get('landmarks')
    if not isinstance(landmarks, list):
        raise ValueError('landmark file must contain a landmarks list')

    for index, landmark in enumerate(landmarks):
        if not isinstance(landmark, dict):
            raise ValueError(f'landmark {index} must be a mapping')
        if not isinstance(landmark.get('id'), int) or isinstance(landmark.get('id'), bool):
            raise ValueError(f'landmark {index} has an invalid id')
        if landmark.get('kind') not in ('color', 'text'):
            raise ValueError(f'landmark {index} has an invalid kind')
        if not isinstance(landmark.get('label'), str):
            raise ValueError(f'landmark {index} has an invalid label')
        for coordinate in ('x', 'y'):
            value = landmark.get(coordinate)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value)):
                raise ValueError(f'landmark {index} has an invalid {coordinate} coordinate')

    if map_file:
        map_name = Path(map_file).expanduser().stem
        expected_landmark_stem = f'{map_name}_landmarks'
        if path.stem != expected_landmark_stem:
            raise ValueError(
                f'{path.name} does not match map file {Path(map_file).name}; '
                f'expected {expected_landmark_stem}{path.suffix}')
    return document

import json

import pytest

from turtlebot3_lab_vision.landmark_map_io import load_landmarks


def test_load_landmarks_and_validate_map_file(tmp_path):
    path = tmp_path / 'lab_landmarks.json'
    path.write_text(json.dumps({
        'frame': 'map',
        'landmarks': [{
            'id': 4, 'kind': 'color', 'label': 'green',
            'x': 1.25, 'y': -0.5, 'count': 8,
        }],
    }), encoding='utf-8')

    document = load_landmarks(path, 'map', str(tmp_path / 'lab.yaml'))

    assert document['frame'] == 'map'
    assert document['landmarks'][0]['x'] == 1.25
    assert document['landmarks'][0]['y'] == -0.5


def test_load_landmarks_rejects_mismatched_map_or_frame(tmp_path):
    path = tmp_path / 'lab_landmarks.yaml'
    path.write_text(
        'frame: odom\nlandmarks: []\n', encoding='utf-8')

    with pytest.raises(ValueError, match='does not match map frame'):
        load_landmarks(path, 'map', str(tmp_path / 'lab.yaml'))

    path.write_text('frame: map\nlandmarks: []\n', encoding='utf-8')
    with pytest.raises(ValueError, match='does not match map file'):
        load_landmarks(path, 'map', str(tmp_path / 'other.yaml'))

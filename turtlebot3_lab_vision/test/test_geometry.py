import math

import numpy as np
import yaml

from turtlebot3_lab_vision.geometry import pixel_to_bearing, scan_range
from turtlebot3_lab_vision.landmark_map import LandmarkMap


def test_bearing_center_and_edges():
    assert pixel_to_bearing(320, 640, 62.0) == 0.0
    assert math.isclose(pixel_to_bearing(640, 640, 62.0), -math.radians(31.0))
    assert pixel_to_bearing(0, 640, 62.0) > 0.0   # links = positiv


def test_scan_range_wraps_around_zero():
    inc = 2 * math.pi / 360
    ranges = [5.0] * 360
    for i in (358, 359, 0, 1, 2):
        ranges[i] = 1.0
    assert scan_range(ranges, 0.0, inc, -0.0, 0.05, 0.1, 3.5) == 1.0
    # negativer Winkel (rechts) muss auf das Ende des Arrays abgebildet werden
    assert scan_range(ranges, 0.0, inc, -inc, 0.0, 0.1, 3.5) == 1.0


def test_landmarks_merge_and_split():
    lm = LandmarkMap(0.3)
    lm.add('color', 'red', 1.0, 1.0)
    lm.add('color', 'red', 1.1, 1.0)    # gleiches Objekt
    lm.add('color', 'red', 3.0, 1.0)    # anderes Objekt
    assert len(lm.confirmed({'color': 1})) == 2
    assert len(lm.confirmed({'color': 2})) == 1


def test_numpy_landmark_coordinates_are_yaml_serializable():
    landmark = LandmarkMap().add('text', 'age', np.float64(0.088), np.float64(-0.189))

    saved = yaml.safe_dump({
        'x': round(landmark.x, 3),
        'y': round(landmark.y, 3),
    })

    assert yaml.safe_load(saved) == {'x': 0.088, 'y': -0.189}